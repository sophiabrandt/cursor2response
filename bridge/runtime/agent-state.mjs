import crypto from "node:crypto";
import { chmod, mkdir, open, readFile, readdir, rename, stat, unlink } from "node:fs/promises";
import path from "node:path";
import { Agent, agentStateDirectory, agentStateMaxAgeMs, agentStateMaxEntries, agentStatePruneInterval, defaultCwd, maxAgents } from "./bootstrap.mjs";
import { HttpError, isAuthenticationSDKError } from "./errors.mjs";
import { actorIsIdle, disposeAgentHandle, dropActor, pruneSessionActors, sessionActor } from "./session-actor.mjs";
import { forceNextRunAgentKeys, sessionActors } from "./state.mjs";
import { isRecord } from "./tool-schema.mjs";
import { logTrajectoryObservationError } from "./trajectory.mjs";

let agentStateDirectoryReady = null;
let agentStatePrunePromise = null;
let agentStateWritesSincePrune = 0;
const agentStateOperations = new Map();
function hasIndependentIncrementalPrompt(input) {
  if (typeof input.hasIncrementalPrompt === "boolean") return input.hasIncrementalPrompt;
  return typeof input.incrementalPrompt === "string" && Boolean(input.incrementalPrompt.trim());
}

function agentContextIncrementalPrompt(input, agentEntry) {
  if (!input.agentContext || !agentEntry.cached) return undefined;
  const checkpoint = transcriptSuffixCheckpoint(
    agentEntry,
    {
      bootstrapFingerprint: agentEntry.bootstrapFingerprint,
      transcriptItemHashes: agentEntry.provisionalTranscriptItemHashes
    },
    input.agentContext
  );
  if (!Array.isArray(checkpoint)) return undefined;
  return agentContextSuffixPrompt(input, checkpoint);
}

function transcriptSuffixCheckpoint(authoritative, provisional, current) {
  if (
    current
    && provisional?.bootstrapFingerprint === current.bootstrapFingerprint
    && Array.isArray(provisional.transcriptItemHashes)
    && isTranscriptPrefix(provisional.transcriptItemHashes, current.transcriptItemHashes)
  ) {
    return provisional.transcriptItemHashes;
  }
  return authoritative?.transcriptItemHashes;
}

function agentContextSuffixPrompt(input, checkpoint) {
  if (!input.agentContext || !Array.isArray(checkpoint)) return undefined;
  if (checkpoint.length >= input.agentContext.transcriptItemHashes.length) {
    throw new HttpError(
      "Responses transcript does not contain a new item for the cached Cursor Agent.",
      409,
      "cursor_sdk_transcript_not_extended"
    );
  }
  const start = input.agentContext.transcriptItemOffsets[checkpoint.length];
  const textPrompt = input.prompt.slice(0, input.agentContext.promptTextChars);
  const transcript = textPrompt.slice(start, input.agentContext.transcriptEndOffset);
  const trailing = textPrompt.slice(input.agentContext.transcriptEndOffset);
  const prompt = `INPUT:\n${transcript}${trailing}`;
  const acceptedImageCount = input.agentContext.transcriptItemImageCounts
    .slice(0, checkpoint.length)
    .reduce((total, count) => total + count, 0);
  return { prompt, images: (input.images ?? []).slice(acceptedImageCount) };
}

function persistedAgentStatePath(cacheKey) {
  if (!/^[a-f0-9]{32}$/.test(cacheKey)) {
    throw new Error("Invalid Cursor SDK Agent cache key.");
  }
  return path.join(agentStateDirectory, `${cacheKey}.json`);
}

async function ensureAgentStateDirectory() {
  if (!agentStateDirectoryReady) {
    agentStateDirectoryReady = (async () => {
      await mkdir(agentStateDirectory, { recursive: true, mode: 0o700 });
      await chmod(agentStateDirectory, 0o700);
      await prunePersistedAgentStates(true);
    })().catch((error) => {
      agentStateDirectoryReady = null;
      throw error;
    });
  }
  await agentStateDirectoryReady;
}

async function prunePersistedAgentStates(force = false) {
  if (!force && agentStateWritesSincePrune < agentStatePruneInterval) return;
  if (agentStatePrunePromise) return agentStatePrunePromise;
  agentStateWritesSincePrune = 0;
  agentStatePrunePromise = (async () => {
    let entries;
    try {
      entries = await readdir(agentStateDirectory, { withFileTypes: true });
    } catch (error) {
      if (error?.code !== "ENOENT") {
        console.warn(JSON.stringify({
          event: "sdk_agent_state_prune_failed",
          message: error instanceof Error ? error.message : String(error)
        }));
      }
      return;
    }
    const now = Date.now();
    const retained = [];
    for (const entry of entries) {
      const entryPath = path.join(agentStateDirectory, entry.name);
      if (entry.isFile() && entry.name.endsWith(".tmp")) {
        await unlink(entryPath).catch(() => undefined);
        continue;
      }
      if (!entry.isFile() || !/^[a-f0-9]{32}\.json$/.test(entry.name)) continue;
      try {
        const metadata = await stat(entryPath);
        if (now - metadata.mtimeMs > agentStateMaxAgeMs) {
          await unlink(entryPath);
        } else {
          retained.push({ entryPath, mtimeMs: metadata.mtimeMs });
        }
      } catch (error) {
        if (error?.code !== "ENOENT") {
          console.warn(JSON.stringify({
            event: "sdk_agent_state_prune_failed",
            file: entry.name,
            message: error instanceof Error ? error.message : String(error)
          }));
        }
      }
    }
    retained.sort((left, right) => right.mtimeMs - left.mtimeMs);
    for (const entry of retained.slice(agentStateMaxEntries)) {
      await unlink(entry.entryPath).catch((error) => {
        if (error?.code !== "ENOENT") {
          console.warn(JSON.stringify({
            event: "sdk_agent_state_prune_failed",
            file: path.basename(entry.entryPath),
            message: error instanceof Error ? error.message : String(error)
          }));
        }
      });
    }
  })().finally(() => {
    agentStatePrunePromise = null;
  });
  return agentStatePrunePromise;
}

function runAgentStateOperation(cacheKey, operation) {
  const previous = agentStateOperations.get(cacheKey) ?? Promise.resolve();
  const current = previous.catch(() => undefined).then(operation);
  agentStateOperations.set(cacheKey, current);
  void current.finally(() => {
    if (agentStateOperations.get(cacheKey) === current) agentStateOperations.delete(cacheKey);
  }).catch(() => undefined);
  return current;
}

function removePersistedAgentState(cacheKey, guard) {
  return runAgentStateOperation(cacheKey, async () => {
    await ensureAgentStateDirectory();
    if (guard && !guard()) return;
    await unlink(persistedAgentStatePath(cacheKey)).catch((error) => {
      if (error?.code !== "ENOENT") throw error;
    });
  });
}

function readPersistedAgentState(cacheKey) {
  return runAgentStateOperation(cacheKey, async () => {
    await ensureAgentStateDirectory();
    const filePath = persistedAgentStatePath(cacheKey);
    let text;
    try {
      text = await readFile(filePath, "utf8");
    } catch (error) {
      if (error?.code === "ENOENT") return null;
      throw error;
    }
    let value;
    try {
      value = JSON.parse(text);
    } catch {
      value = null;
    }
    const hashPattern = /^[a-f0-9]{64}$/;
    const validHashes = (hashes) => Array.isArray(hashes)
      && hashes.every((hash) => typeof hash === "string" && hashPattern.test(hash));
    const legacyContextValid = value?.version === 2
      && (
        (value.bootstrapFingerprint === null && value.transcriptItemHashes === null)
        || (
          typeof value.bootstrapFingerprint === "string"
          && hashPattern.test(value.bootstrapFingerprint)
          && validHashes(value.transcriptItemHashes)
        )
      );
    const dualContextValid = value?.version === 3
      && (
        (
          value.bootstrapFingerprint === null
          && value.transcriptItemHashes === null
          && value.provisionalTranscriptItemHashes === null
        )
        || (
          typeof value.bootstrapFingerprint === "string"
          && hashPattern.test(value.bootstrapFingerprint)
          && validHashes(value.transcriptItemHashes)
          && validHashes(value.provisionalTranscriptItemHashes)
          && isTranscriptPrefix(value.transcriptItemHashes, value.provisionalTranscriptItemHashes)
        )
      );
    const contextValid = isRecord(value)
      && (value.version === 1 || legacyContextValid || dualContextValid);
    const valid = contextValid
      && (value.systemPromptFingerprint == null || (
        typeof value.systemPromptFingerprint === "string"
        && hashPattern.test(value.systemPromptFingerprint)
      ))
      && value.cacheKey === cacheKey
      && typeof value.sdkAgentId === "string"
      && Boolean(value.sdkAgentId)
      && typeof value.model === "string"
      && Boolean(value.model)
      && typeof value.updatedAt === "number"
      && Number.isFinite(value.updatedAt)
      && typeof value.dirty === "boolean";
    if (!valid || Date.now() - value.updatedAt > agentStateMaxAgeMs) {
      console.warn(JSON.stringify({
        event: "sdk_agent_state_ignored",
        cacheKey,
        reason: valid ? "expired" : "invalid"
      }));
      await unlink(filePath).catch(() => undefined);
      return null;
    }
    return value;
  });
}

function writePersistedAgentState(cacheKey, state, options = {}) {
  return runAgentStateOperation(cacheKey, async () => {
    if (options.guard && !options.guard()) return false;
    await ensureAgentStateDirectory();
    const filePath = persistedAgentStatePath(cacheKey);
    const temporaryPath = `${filePath}.${process.pid}.${crypto.randomUUID()}.tmp`;
    const value = {
      version: 3,
      cacheKey,
      sdkAgentId: state.sdkAgentId,
      model: state.model,
      updatedAt: Date.now(),
      dirty: state.dirty,
      systemPromptFingerprint: state.systemPromptFingerprint ?? null,
      bootstrapFingerprint: state.bootstrapFingerprint ?? null,
      transcriptItemHashes: Array.isArray(state.transcriptItemHashes)
        ? [...state.transcriptItemHashes]
        : null,
      provisionalTranscriptItemHashes: Array.isArray(state.provisionalTranscriptItemHashes)
        ? [...state.provisionalTranscriptItemHashes]
        : null
    };
    let handle;
    try {
      handle = await open(temporaryPath, "wx", 0o600);
      await handle.writeFile(`${JSON.stringify(value)}\n`, "utf8");
      await handle.sync();
      await handle.close();
      handle = null;
      await rename(temporaryPath, filePath);
    } catch (error) {
      await handle?.close().catch(() => undefined);
      await unlink(temporaryPath).catch(() => undefined);
      throw error;
    }
    agentStateWritesSincePrune += 1;
    await prunePersistedAgentStates();
    return true;
  });
}

async function getAgent(input, signal, actorInput) {
  signal?.throwIfAborted();
  const cacheKey = agentCacheKey(input);
  const actor = actorInput ?? sessionActor(cacheKey);
  let cached = actor.agentEntry;
  const forceFreshAgent = input.fullReplayCause === "empty_turn_recovery";
  if (cached && forceFreshAgent) {
    await evictAgent(cacheKey, cached.agent, { keepActor: true });
    cached = null;
  }
  if (cached) {
    const replayCause = systemPromptReplayCause(cached, input)
      ?? agentReuseReplayCause(cached, input.agentContext);
    if (replayCause) {
      input.fullReplayCause = replayCause;
      input.fullReplayDetail = transcriptDivergenceDetail(replayCause, cached, input);
      await evictAgent(cacheKey, cached.agent, { keepActor: true });
      cached = null;
    } else {
      cached.touchedAt = Date.now();
      cached.contextSnapshot = agentContextSnapshot(input) ?? cached.contextSnapshot;
      actor.touchedAt = cached.touchedAt;
      return {
        agent: cached.agent,
        cacheKey,
        cached: true,
        cacheHit: true,
        resumed: false,
        model: input.model,
        systemPromptFingerprint: cached.systemPromptFingerprint,
        bootstrapFingerprint: cached.bootstrapFingerprint,
        transcriptItemHashes: cached.transcriptItemHashes,
        provisionalTranscriptItemHashes: cached.provisionalTranscriptItemHashes
      };
    }
  }

  const persisted = await readPersistedAgentState(cacheKey);
  let replayCause = input.fullReplayCause;
  let replayDetail = input.fullReplayDetail ?? null;
  let resumeFailed = false;
  const persistedContextCause = persisted?.dirty === false
    ? input.agentContext && persisted.version !== 3
      ? "agent_context_missing"
      : systemPromptReplayCause(persisted, input)
        ?? agentReuseReplayCause(persisted, input.agentContext)
    : null;
  if (!replayCause && persistedContextCause) {
    replayDetail = transcriptDivergenceDetail(persistedContextCause, persisted, input);
  }
  const persistedSuffixCheckpoint = persisted?.version === 3 && input.agentContext
    ? transcriptSuffixCheckpoint(
        persisted,
        {
          bootstrapFingerprint: persisted.bootstrapFingerprint,
          transcriptItemHashes: persisted.provisionalTranscriptItemHashes
        },
        input.agentContext
      )
    : persisted?.transcriptItemHashes;
  if (
    persisted
    && persisted.dirty === false
    && persisted.model === input.model
    && !forceFreshAgent
    && !persistedContextCause
    && input.agentContext
    && Array.isArray(persistedSuffixCheckpoint)
    && persistedSuffixCheckpoint.length === input.agentContext.transcriptItemHashes.length
  ) {
    throw new HttpError(
      "Responses transcript does not contain a new item for the persisted Cursor Agent.",
      409,
      "cursor_sdk_transcript_not_extended"
    );
  }
  if (
    persisted
    && persisted.dirty === false
    && persisted.model === input.model
    && !forceFreshAgent
    && !persistedContextCause
    && (
      hasIndependentIncrementalPrompt(input)
      || agentContextStrictlyExtends({
        bootstrapFingerprint: persisted.bootstrapFingerprint,
        transcriptItemHashes: persistedSuffixCheckpoint
      }, input.agentContext)
    )
  ) {
    try {
      const agent = await Agent.resume(persisted.sdkAgentId, localAgentCreateOptions(input));
      if (signal?.aborted) {
        await evictAgent(cacheKey, agent, { invalidatePersisted: false });
        signal.throwIfAborted();
      }
      actor.agentEntry = {
        agent,
        touchedAt: Date.now(),
        systemPromptFingerprint: persisted.systemPromptFingerprint,
        bootstrapFingerprint: persisted.bootstrapFingerprint,
        transcriptItemHashes: persisted.transcriptItemHashes,
        provisionalTranscriptItemHashes: persisted.provisionalTranscriptItemHashes,
        contextSnapshot: agentContextSnapshot(input)
      };
      actor.touchedAt = actor.agentEntry.touchedAt;
      evictAgents();
      return {
        agent,
        cacheKey,
        cached: true,
        cacheHit: false,
        resumed: true,
        model: input.model,
        systemPromptFingerprint: persisted.systemPromptFingerprint,
        bootstrapFingerprint: persisted.bootstrapFingerprint,
        transcriptItemHashes: persisted.transcriptItemHashes,
        provisionalTranscriptItemHashes: persisted.provisionalTranscriptItemHashes
      };
    } catch (error) {
      if (isAuthenticationSDKError(error)) throw error;
      resumeFailed = true;
      signal?.throwIfAborted();
      console.warn(JSON.stringify({
        event: "sdk_agent_resume_failed",
        requestId: input.requestId,
        cacheKey,
        sessionKey: input.sessionKey,
        agentId: persisted.sdkAgentId,
        model: sdkModelSelection(input.model),
        message: error instanceof Error ? error.message : String(error)
      }));
    }
  }

  replayCause ??= resumeFailed
    ? "agent_resume_failed"
    : persistedContextCause
      ? persistedContextCause
      : persisted?.dirty
        ? "agent_state_dirty"
        : !hasIndependentIncrementalPrompt(input)
          ? persisted
            ? "missing_incremental_prompt"
            : "first_turn"
          : !persisted
            ? "agent_state_missing"
            : persisted.model !== input.model
              ? "agent_model_mismatch"
              : "agent_unavailable";
  const agent = await Agent.create(localAgentCreateOptions(input));
  if (signal?.aborted) {
    await evictAgent(cacheKey, agent, { invalidatePersisted: false });
    signal.throwIfAborted();
  }
  actor.agentEntry = {
    agent,
    touchedAt: Date.now(),
    systemPromptFingerprint: systemPromptFingerprint(input),
    bootstrapFingerprint: input.agentContext?.bootstrapFingerprint,
    transcriptItemHashes: input.agentContext ? [...input.agentContext.transcriptItemHashes] : undefined,
    provisionalTranscriptItemHashes: input.agentContext ? [...input.agentContext.transcriptItemHashes] : undefined,
    contextSnapshot: agentContextSnapshot(input)
  };
  actor.touchedAt = actor.agentEntry.touchedAt;
  evictAgents();
  return {
    agent,
    cacheKey,
    cached: false,
    cacheHit: false,
    resumed: false,
    replayCause,
    replayDetail,
    model: input.model,
    systemPromptFingerprint: actor.agentEntry.systemPromptFingerprint,
    bootstrapFingerprint: actor.agentEntry.bootstrapFingerprint,
    transcriptItemHashes: actor.agentEntry.transcriptItemHashes,
    provisionalTranscriptItemHashes: actor.agentEntry.provisionalTranscriptItemHashes
  };
}

function optionalSystemPrompt(value) {
  if (value === undefined) return undefined;
  if (typeof value !== "string" || !value.trim()) {
    throw new HttpError("systemPrompt must be a non-empty string.", 400, "invalid_request");
  }
  return value;
}

function systemPromptFingerprint(input) {
  const prompt = optionalSystemPrompt(input.systemPrompt);
  return prompt === undefined ? null : crypto.createHash("sha256").update(prompt).digest("hex");
}

function systemPromptReplayCause(entry, input) {
  return (entry.systemPromptFingerprint ?? null) === systemPromptFingerprint(input)
    ? null
    : "agent_bootstrap_mismatch";
}

function agentContextReplayCause(entry, current) {
  if (!current) return null;
  if (
    typeof entry.bootstrapFingerprint !== "string"
    || !Array.isArray(entry.transcriptItemHashes)
  ) return "agent_context_missing";
  if (entry.bootstrapFingerprint !== current.bootstrapFingerprint) return "agent_bootstrap_mismatch";
  if (!isTranscriptPrefix(entry.transcriptItemHashes, current.transcriptItemHashes)) {
    return "agent_transcript_diverged";
  }
  return null;
}

function agentReuseReplayCause(entry, current) {
  return agentContextReplayCause(entry, current)
    ?? agentProvisionalReplayCause(
      entry,
      {
        bootstrapFingerprint: entry.bootstrapFingerprint,
        transcriptItemHashes: entry.provisionalTranscriptItemHashes
      },
      current
    );
}

function agentProvisionalReplayCause(authoritative, provisional, current) {
  if (!agentContextStrictlyExtends(authoritative, current)) return null;
  if (
    provisional?.bootstrapFingerprint !== current.bootstrapFingerprint
    || !Array.isArray(provisional.transcriptItemHashes)
  ) return "agent_context_missing";
  if (!isTranscriptPrefix(provisional.transcriptItemHashes, current.transcriptItemHashes)) {
    return "agent_provisional_transcript_diverged";
  }
  return null;
}

function isTranscriptPrefix(prefix, transcript) {
  return prefix.length <= transcript.length
    && prefix.every((hash, index) => hash === transcript[index]);
}

// Pinpoints where the client transcript stopped matching the known per-item
// hashes. Captured at detection time because the known hashes live only in
// memory / agent state and are unrecoverable once the agent rotates. Carries
// its cause so a later, different replay cause cannot pair with stale detail.
function transcriptDivergenceDetail(cause, entry, input) {
  try {
    return describeTranscriptDivergence(cause, entry, input);
  } catch {
    logTrajectoryObservationError("context_divergence", "trace_context_divergence_failed");
    return null;
  }
}

function describeTranscriptDivergence(cause, entry, input) {
  const current = input.agentContext;
  const known = cause === "agent_transcript_diverged"
    ? entry.transcriptItemHashes
    : cause === "agent_provisional_transcript_diverged"
      ? entry.provisionalTranscriptItemHashes
      : null;
  if (!current || !Array.isArray(known)) return null;
  const client = current.transcriptItemHashes;
  let index = 0;
  while (index < known.length && index < client.length && known[index] === client[index]) index += 1;
  const detail = {
    cause,
    divergedItemIndex: index,
    knownTranscriptItemCount: known.length,
    clientTranscriptItemCount: client.length,
    knownItemHash: known[index],
    clientItemHash: client[index],
    divergenceKind: index >= client.length ? "client_history_truncated" : "item_mismatch"
  };
  if (detail.divergenceKind === "item_mismatch") {
    const clientText = transcriptItemText(agentContextSnapshot(input), index);
    const knownSnapshot = entry.contextSnapshot;
    const knownText = knownSnapshot?.hashes?.[index] === known[index]
      ? transcriptItemText(knownSnapshot, index)
      : null;
    if (knownText !== null) detail.knownRequestId = knownSnapshot.requestId;
    if (clientText !== null) {
      let offset = 0;
      if (knownText !== null) {
        const limit = Math.min(knownText.length, clientText.length);
        while (offset < limit && knownText[offset] === clientText[offset]) offset += 1;
        detail.divergedCharOffset = offset;
        detail.knownItemPreview = divergencePreview(knownText, offset);
      }
      detail.divergedItemPreview = divergencePreview(clientText, offset);
    }
  }
  return detail;
}

// A snapshot keeps the raw prompt text of the request whose per-item hashes
// became the agent's known context, so a later divergence can show what the
// known version of the diverged item said. Validated by hash at lookup time,
// so a snapshot that fell behind the entry's hashes degrades to "no preview",
// never to a wrong one.
function agentContextSnapshot(input) {
  try {
    const context = input.agentContext;
    if (!context || typeof input.prompt !== "string"
      || context.promptTextChars !== input.prompt.length) return null;
    return {
      requestId: input.requestId,
      prompt: input.prompt,
      hashes: context.transcriptItemHashes,
      offsets: context.transcriptItemOffsets,
      endOffset: context.transcriptEndOffset
    };
  } catch {
    logTrajectoryObservationError("context_snapshot", "trace_context_snapshot_failed");
    return null;
  }
}

function transcriptItemText(snapshot, index) {
  if (!snapshot) return null;
  const start = snapshot.offsets?.[index];
  const end = snapshot.offsets?.[index + 1] ?? snapshot.endOffset;
  if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end)) return null;
  if (start >= end || end > snapshot.prompt.length) return null;
  return snapshot.prompt.slice(start, end);
}

function divergencePreview(text, offset) {
  const start = Math.max(0, offset - 60);
  const slice = text.slice(start, start + 180).trim();
  if (!slice) return undefined;
  return `${start > 0 ? "…" : ""}${slice}${start + 180 < text.length ? "…" : ""}`;
}

function agentContextStrictlyExtends(entry, current) {
  return Boolean(
    current
    && Array.isArray(entry.transcriptItemHashes)
    && entry.transcriptItemHashes.length < current.transcriptItemHashes.length
    && isTranscriptPrefix(entry.transcriptItemHashes, current.transcriptItemHashes)
  );
}

function pendingContextRetry(pending, current) {
  if (!current) return false;
  const equals = (hashes) => Array.isArray(hashes)
    && hashes.length === current.transcriptItemHashes.length
    && hashes.every((hash, index) => hash === current.transcriptItemHashes[index]);
  return (
    pending.acceptedBootstrapFingerprint === current.bootstrapFingerprint
    && equals(pending.acceptedTranscriptItemHashes)
  ) || pending.actor.inbox.some((turn) => (
    turn.agentContext?.bootstrapFingerprint === current.bootstrapFingerprint
    && equals(turn.agentContext.transcriptItemHashes)
  )) || (
    pending.nativeSteeringDelivered
    && pending.authoritativeBootstrapFingerprint === current.bootstrapFingerprint
    && equals(pending.authoritativeTranscriptItemHashes)
  ) || (
    pending.delivery
    && pending.bootstrapFingerprint === current.bootstrapFingerprint
    && equals(pending.transcriptItemHashes)
  );
}

async function evictAgent(cacheKey, agent, options = {}) {
  const actor = sessionActors.get(cacheKey);
  const cached = actor?.agentEntry;
  const generation = actor?.generation;
  if (cached?.agent === agent) {
    actor.agentEntry = null;
    actor.inbox = [];
    actor.steeringTurns.clear();
    if (!options.keepActor && actorIsIdle(actor)) dropActor(cacheKey);
  }
  forceNextRunAgentKeys.delete(cacheKey);
  if (options.awaitDispose) await disposeAgentHandle(agent);
  if (!options.awaitDispose) {
    try {
      agent.close();
    } catch {}
  }
  const invalidatePersisted = options.invalidatePersistedPromise
    ? !(await options.invalidatePersistedPromise)
    : options.invalidatePersisted !== false;
  if (!invalidatePersisted) return;
  await removePersistedAgentState(cacheKey, () => {
    const current = sessionActors.get(cacheKey);
    return !current || (current === actor && current.generation === generation && !current.agentEntry);
  }).catch((error) => {
    console.warn(JSON.stringify({
      event: "sdk_agent_state_invalidate_failed",
      cacheKey,
      message: error instanceof Error ? error.message : String(error)
    }));
  });
}

async function evictCachedAgent(input) {
  const cacheKey = agentCacheKey(input);
  const cached = sessionActors.get(cacheKey)?.agentEntry;
  if (cached) {
    await evictAgent(cacheKey, cached.agent);
  } else {
    await removePersistedAgentState(cacheKey).catch(() => undefined);
  }
}

function localAgentCreateOptions(input) {
  const systemPrompt = optionalSystemPrompt(input.systemPrompt);
  const teamId = Number.parseInt(process.env.CURSOR_TEAM_ID ?? "", 10);
  return {
    apiKey: input.apiKey,
    ...(Number.isSafeInteger(teamId) && teamId > 0 ? { teamId } : {}),
    ...(systemPrompt === undefined ? {} : { systemPrompt }),
    model: sdkModelSelection(input.model),
    mode: "agent",
    name: "cursor2response local bridge",
    // Restrict the model to the MCP tool family (which includes
    // local.customTools) so Composer cannot bypass forwarded client tools
    // with built-in shell/read/edit calls.
    tools: ["mcp"],
    local: {
      cwd: process.env.CURSOR_SDK_WORKING_DIRECTORY?.trim() || input.workingDirectory,
      settingSources: []
    }
  };
}

function agentCacheKey(input) {
  const digest = crypto
    .createHash("sha256")
    .update([input.apiKey, input.model, input.workingDirectory, input.sessionKey].join("\0"))
    .digest("hex")
    .slice(0, 32);
  return digest;
}


function activeAgentCount() {
  return [...sessionActors.values()].filter((actor) => actor.agentEntry).length;
}

function evictAgents() {
  pruneSessionActors();
  while (activeAgentCount() > maxAgents) {
    const oldest = [...sessionActors.entries()]
      .filter(([, actor]) => actor.agentEntry && !actor.activeRun)
      .sort((a, b) => a[1].touchedAt - b[1].touchedAt)[0];
    if (!oldest) return;
    dropActor(oldest[0]);
    try {
      oldest[1].agentEntry.agent.close();
    } catch {}
  }
}

function normalizeModel(model) {
  const raw = model.trim();
  const leaf = raw.split("/").filter(Boolean).at(-1) || "";
  const bracketStart = leaf.indexOf("[");
  const base = (bracketStart >= 0 ? leaf.slice(0, bracketStart) : leaf).trim();
  const suffix = bracketStart >= 0 ? leaf.slice(bracketStart) : "";
  const normalized = base.toLowerCase();
  if (!normalized || normalized === "default") return `auto${suffix}`;
  if (normalized === "composer-latest" || normalized === "composer" || normalized === "composer-2-5") {
    return `composer-2.5${suffix}`;
  }
  if (normalized === "composer-2.5-sdk" || normalized === "composer-2-5-sdk") return `composer-2.5${suffix}`;
  if (normalized === "composer-2-5-fast") return `composer-2.5-fast${suffix}`;
  return `${base || "auto"}${suffix}`;
}

function sdkModelSelection(model) {
  const normalized = normalizeModel(typeof model === "string" ? model : "");
  const match = /^([^\[]+?)(?:\[(.*)\])?$/.exec(normalized);
  let id = (match?.[1] || "auto").trim();
  const params = [];

  if (id === "composer-2.5-fast") {
    id = "composer-2.5";
    params.push({ id: "fast", value: "true" });
  } else if (id === "composer-2.5-slow") {
    id = "composer-2.5";
    params.push({ id: "fast", value: "false" });
  }

  const rawParams = match?.[2]?.trim();
  if (rawParams) {
    for (const entry of rawParams.split(",")) {
      const separator = entry.indexOf("=");
      const shorthand = entry.trim();
      const contextShorthand = separator <= 0 && /^\d+(?:\.\d+)?[km]$/i.test(shorthand);
      if (separator <= 0 && !contextShorthand) continue;
      let paramId = contextShorthand ? "context" : entry.slice(0, separator).trim();
      const value = separator <= 0
        ? shorthand.toLowerCase()
        : entry.slice(separator + 1).trim().replace(/^(['"])(.*)\1$/, "$2");
      if (!paramId || !value) continue;
      // Grok 4.7 registers reasoning_effort; older models use the effort alias.
      if (paramId === "reasoning_effort" && id !== "grok-4.7") paramId = "effort";
      if (id === "auto-smart" && paramId === "mode") paramId = "optimize_for";
      const existing = params.findIndex((item) => item.id === paramId);
      const param = { id: paramId, value };
      if (existing >= 0) params[existing] = param;
      else params.push(param);
    }
  }

  return params.length ? { id, params } : { id };
}

function sdkWorkingDirectory(value) {
  const trimmed = typeof value === "string" ? value.trim() : "";
  if (!trimmed || trimmed.toLowerCase() === "undefined" || trimmed.toLowerCase() === "null") return defaultCwd;
  return trimmed;
}

function stripFinalMarker(text) {
  return text.replace(/\s*<\/?(?:final_answer|answer)>\s*$/gi, "").trim();
}

function composerToolCallFromText(text) {
  if (typeof text !== "string") return null;
  const callsStart = text.indexOf("<|tool_calls_begin|>");
  const callsEnd = text.indexOf("<|tool_calls_end|>", callsStart + 1);
  if (callsStart < 0 || callsEnd < 0) return null;
  const callStart = text.indexOf("<|tool_call_begin|>", callsStart);
  const callEnd = text.indexOf("<|tool_call_end|>", callStart + 1);
  if (callStart < 0 || callEnd < 0 || callEnd > callsEnd) return null;

  const body = text.slice(callStart + "<|tool_call_begin|>".length, callEnd);
  const parts = body.split("<|tool_sep|>");
  const type = (parts.shift() || "").trim();
  if (!type) return null;

  const args = {};
  for (const part of parts) {
    const match = /^\s*([^\r\n]+)(?:\r?\n([\s\S]*))?$/.exec(part);
    if (!match?.[1]) continue;
    args[match[1].trim()] = parseComposerToolArgument((match[2] || "").trim());
  }
  return { type, args };
}

function parseComposerToolArgument(value) {
  if (!value) return "";
  if (value === "true") return true;
  if (value === "false") return false;
  if (value === "null") return null;
  if (/^-?\d+(?:\.\d+)?$/.test(value)) return Number(value);
  if ((value.startsWith("{") && value.endsWith("}")) || (value.startsWith("[") && value.endsWith("]"))) {
    try {
      return JSON.parse(value);
    } catch {}
  }
  return value;
}

export {
  activeAgentCount,
  agentCacheKey,
  agentContextIncrementalPrompt,
  agentContextReplayCause,
  agentContextSnapshot,
  agentContextStrictlyExtends,
  agentContextSuffixPrompt,
  agentProvisionalReplayCause,
  composerToolCallFromText,
  evictAgent,
  evictCachedAgent,
  getAgent,
  hasIndependentIncrementalPrompt,
  isTranscriptPrefix,
  localAgentCreateOptions,
  normalizeModel,
  optionalSystemPrompt,
  pendingContextRetry,
  sdkModelSelection,
  sdkWorkingDirectory,
  stripFinalMarker,
  systemPromptFingerprint,
  systemPromptReplayCause,
  transcriptDivergenceDetail,
  transcriptSuffixCheckpoint,
  writePersistedAgentState,
};
