import crypto from "node:crypto";
import { activeAgentCount, agentCacheKey, agentContextSnapshot, evictAgent, isTranscriptPrefix, sdkModelSelection, stripFinalMarker, systemPromptFingerprint, writePersistedAgentState } from "./agent-state.mjs";
import { ABORTED_TOOL_RESULT_MESSAGE, pendingLeaseMs, runCleanupTimeoutMs, runIdleTimeoutMs, runMaxTimeoutMs, serviceInvocationId, toolBatchDiscoveryMs, toolBatchGraceMs } from "./bootstrap.mjs";
import { normalizeJsonValue } from "./client-tools.mjs";
import { HttpError, cancelledAgentRequestError, codeFromError, isAuthenticationSDKError, isRetryableSDKRunError, sdkRunFailureError, statusFromError } from "./errors.mjs";
import { deferred, externalToolCallId, pendingDiagnosticClock, stringifyToolResult } from "./helpers.mjs";
import { actorOwnsAgentGeneration, actorOwnsPendingRun, sessionActor, withSessionActorTransition } from "./session-actor.mjs";
import { agentRequestLifecycles, maxAgentRequestLifecycles, pendingAgentOutputOwner, recentRunTerminations, retiredToolCalls, runtimeCounters, runtimeStartedAt, sessionActors } from "./state.mjs";
import { isRecord, stableJson } from "./tool-schema.mjs";
import { currentTrajectoryOutputId, finalizeTrajectoryOutput, logToolArgsTrace, logTrajectory, logTrajectoryExecutionTerminal, logTrajectoryInputsAccepted, logTrajectoryObservationError, logTrajectoryToolOutput, summarizeToolTraceValue, takePendingNarration } from "./trajectory.mjs";

function pendingToolState(pending) {
  return {
    expected: [...pending.expected],
    settledSdkCallIds: [...pending.settledSdkCallIds],
    parked: [...pending.parked.values()].map((entry) => entry.callId).filter(Boolean),
    emitted: [...pending.emitted].map((key) => pending.parked.get(key)?.callId).filter(Boolean),
    readyBatch: pending.readyBatch
      ? [...pending.readyBatch].map((key) => pending.parked.get(key)?.callId).filter(Boolean)
      : [],
    subscriberAttached: Boolean(activePendingAgentSubscriber(pending)),
    terminalError: pending.terminalError
      ? {
          name: pending.terminalError.name,
          code: pending.terminalError.code,
          message: pending.terminalError.message
        }
      : null,
    ageMs: Date.now() - pending.createdAt
  };
}

function markSteeringTurnsDelivered(actor, turns, state) {
  if (turns.length === 0) return;
  const identities = new Set(turns.map((turn) => turn.identity));
  for (const turn of turns) {
    if (!["queued", "native_pending"].includes(turn.state)) continue;
    turn.state = state;
    turn.deliveredAt = Date.now();
    if (["steered", "annotated"].includes(state)) {
      try {
        const pending = actor.activeRun;
        pending.steeringTrajectoryUserHashes ??= (pending.trajectoryInputs ?? [])
          .filter((entry) => entry.source === "user").map((entry) => entry.contentSha256);
        pending.steeringTrajectoryUserHashes.push(...turn.trajectoryInputs
          .filter((entry) => entry.source === "user").map((entry) => entry.contentSha256));
      } catch {
        logTrajectoryObservationError("steering_inputs", "trace_input_projection_failed");
      }
    }
    delete turn.agentContext;
    delete turn.provisionalCheckpoint;
    delete turn.systemPrompt;
    delete turn.images;
  }
  actor.inbox = actor.inbox.filter((turn) => !identities.has(turn.identity));
  const delivered = [...actor.steeringTurns.values()].filter((turn) => !["queued", "native_pending"].includes(turn.state));
  for (const turn of delivered.slice(0, Math.max(0, delivered.length - 256))) {
    actor.steeringTurns.delete(turn.identity);
  }
  actor.touchedAt = Date.now();
  if (actor.inbox.length === 0 && actor.subscriber?.deferredEventSink) {
    actor.subscriber.eventSink = actor.subscriber.deferredEventSink;
    actor.subscriber.deferredEventSink = undefined;
  }
}

function startNativeSteering(pending) {
  const turn = pending.actor.inbox[0];
  const run = pending.run;
  if (!actorOwnsPendingRun(pending) || pending.terminalError || pending.terminalOutput
    || pending.cancelledByRequest || typeof run?.steer !== "function"
    || pending.parked.size > 0 || pending.emitted.size > 0 || pending.expected.size > 0
    || !turn || turn.state !== "queued" || turn.nativeAttempted || turn.supersedingTurnAborted
    || turn.images?.length > 0) return;
  turn.state = "native_pending";
  turn.nativeAttempted = true;
  const checkpoint = pending.transcriptItemHashes ? [...pending.transcriptItemHashes] : undefined;
  // ACK waits outside actor admission so tool callbacks and cancellation can progress.
  Promise.resolve().then(() => run.steer(turn.prompt)).then(
    (outcome) => withSessionActorTransition(pending.actor, async () => {
      if (!actorOwnsPendingRun(pending) || pending.run !== run || pending.terminalError
        || pending.cancelledByRequest || turn.state !== "native_pending") return;
      if (outcome === "complete_delivered") {
        const lastTurn = pending.actor.inbox.length === 1;
        const current = (lastTurn ? pending.steeringInputContext : undefined) ?? turn.agentContext;
        const base = (lastTurn ? pending.steeringInputCheckpoint : undefined) ?? checkpoint;
        const tail = base && isTranscriptPrefix(base, pending.transcriptItemHashes)
          ? pending.transcriptItemHashes.slice(base.length) : [];
        if (current && (!pending.authoritativeTranscriptItemHashes
          || isTranscriptPrefix(pending.authoritativeTranscriptItemHashes, current.transcriptItemHashes))) {
          adoptPendingInputContext(pending, current);
          for (const hash of tail) pending.transcriptItemHashes?.push(hash);
          if (pending.transcriptItemHashes) {
            pending.actor.agentEntry.provisionalTranscriptItemHashes = [...pending.transcriptItemHashes];
          }
          for (const queued of pending.actor.inbox) {
            if (base && queued.provisionalCheckpoint && isTranscriptPrefix(base, queued.provisionalCheckpoint)) {
              queued.provisionalCheckpoint = [...current.transcriptItemHashes, ...queued.provisionalCheckpoint.slice(base.length)];
            }
          }
        }
        if (lastTurn) {
          pending.steeringInputContext = undefined;
          pending.steeringInputCheckpoint = undefined;
        } else if (base && pending.steeringInputCheckpoint
          && isTranscriptPrefix(base, pending.steeringInputCheckpoint) && current) {
          pending.steeringInputCheckpoint = [...current.transcriptItemHashes, ...pending.steeringInputCheckpoint.slice(base.length)];
        }
        pending.nativeSteeringDelivered = true;
        logTrajectoryInputsAccepted(pending, turn.trajectoryInputs, "run_steer");
        markSteeringTurnsDelivered(pending.actor, [turn], "steered");
      } else if (outcome === "revert_to_followup") {
        turn.state = "queued";
      } else {
        throw new HttpError("Cursor SDK returned an unknown steering outcome.", 502, "cursor_sdk_steer_failed");
      }
      console.info(JSON.stringify({
        event: "sdk_steering_ack", sessionKey: pending.sessionKey,
        runId: run.id, outcome, turnId: turn.identity
      }));
      startNativeSteering(pending);
      signalPendingAgentRun(pending);
    }),
    (error) => { throw new HttpError(`Cursor SDK steering failed: ${error?.message || "unknown error"}`, 502, "cursor_sdk_steer_failed"); }
  ).catch((error) => withSessionActorTransition(pending.actor, async () => {
    if (actorOwnsPendingRun(pending) && pending.run === run && !pending.terminalError) {
      await failPendingAgentRun(pending, error, { cancelRun: true });
    }
  })).catch(() => undefined);
}

function supersedingToolResults(pending, input) {
  const emitted = [...pending.emitted].map((key) => pending.parked.get(key)).filter(Boolean);
  const pendingCallIds = emitted.map((parked) => parked.externalCallId);
  const declaredCallIds = new Set(input.supersededToolCallIds);
  if (
    declaredCallIds.size === 0
    || declaredCallIds.size !== input.supersededToolCallIds.length
  ) {
    throw new HttpError(
      "The superseding user turn does not match the pending Cursor SDK tool batch.",
      409,
      "cursor_sdk_superseding_turn_mismatch"
    );
  }

  const supplied = new Map();
  for (const result of input.resumeToolResults) {
    const callId = typeof result.callId === "string" ? result.callId : "";
    if (!declaredCallIds.has(callId)) {
      throw new HttpError(
        `Unknown Cursor SDK tool result for ${callId || "missing call ID"}.`,
        409,
        "cursor_sdk_tool_result_batch_mismatch"
      );
    }
    if (supplied.has(callId)) {
      throw new HttpError(
        `Duplicate Cursor SDK tool result for ${callId}.`,
        409,
        "cursor_sdk_tool_result_batch_mismatch"
      );
    }
    supplied.set(callId, result);
  }

  if (emitted.length === 0) {
    return {
      mismatched: true,
      pendingCallIds: [],
      results: null
    };
  }

  const mismatched = declaredCallIds.size !== pendingCallIds.length
    || pendingCallIds.some((callId) => !callId || !declaredCallIds.has(callId));
  return {
    mismatched,
    pendingCallIds,
    results: pendingCallIds.map((callId) => {
      const suppliedResult = mismatched ? null : supplied.get(callId);
      return suppliedResult ?? {
        callId,
        output: ABORTED_TOOL_RESULT_MESSAGE,
        isError: true
      };
    })
  };
}

function pendingExternalCallIds(pending) {
  return [...pending.emitted]
    .map((key) => pending.parked.get(key)?.externalCallId)
    .filter(Boolean);
}

function syntheticPendingToolResults(pending) {
  if (pending.emitted.size === 0) return null;
  return [...pending.emitted].flatMap((key) => {
    const parked = pending.parked.get(key);
    if (!parked) return [];
    return [{
      ...(parked.externalCallId ? { callId: parked.externalCallId } : {}),
      output: ABORTED_TOOL_RESULT_MESSAGE,
      isError: true
    }];
  });
}

async function cancelActiveRunAndEvictAgent(pending, options = {}) {
  if (pending.cleanupPromise) return pending.cleanupPromise;
  if (!actorOwnsPendingRun(pending)) return pending.terminalOutput?.usage ?? null;
  const actor = pending.actor;
  pending.cancelledByRequest = options.error ?? cancelledAgentRequestError();
  pending.terminalError = pending.cancelledByRequest;
  pending.terminalOutput = null;
  recordRunTermination(pending, pending.terminalError, options.source ?? "cancelled");
  clearPendingLease(pending);
  const subscriber = actor.subscriber;
  if (subscriber?.pending === pending) {
    subscriber.unbindAbort?.();
    actor.subscriber = null;
  }
  abortPendingToolCallbacks(pending);
  actor.touchedAt = Date.now();
  signalPendingAgentRun(pending);
  pending.cleanupPromise = (async () => {
    const deadline = Date.now() + runCleanupTimeoutMs;
    const dirtyStatePersisted = await writePersistedAgentState(pending.cacheKey, {
      sdkAgentId: pending.agentId,
      model: pending.model,
      dirty: true,
      ...pendingAgentContextState(pending)
    }).then(() => true).catch((error) => {
      console.warn(JSON.stringify({
        event: "sdk_agent_state_dirty_failed",
        requestId: pending.requestId,
        cacheKey: pending.cacheKey,
        sessionKey: pending.sessionKey,
        agentId: pending.agentId,
        runId: pending.run?.id,
        model: sdkModelSelection(pending.model),
        message: error instanceof Error ? error.message : String(error)
      }));
      return false;
    });
    if (!pending.run) await awaitRunCleanup(pending, "attachment", () => pending.runAttachment.promise, deadline);
    await awaitRunCleanup(pending, "cancel", () => cancelPendingSdkRun(pending), deadline);
    await awaitRunCleanup(pending, "dispose", () => evictAgent(pending.cacheKey, pending.agent, {
      invalidatePersisted: !dirtyStatePersisted,
      keepActor: true,
      awaitDispose: true
    }), deadline);
    if (actorOwnsPendingRun(pending)) actor.activeRun = null;
    console.info(JSON.stringify({
      event: "sdk_pending_run_cancelled_agent_evicted",
      requestId: pending.requestId,
      cacheKey: pending.cacheKey,
      sessionKey: pending.sessionKey,
      agentId: pending.agentId,
      runId: pending.run?.id || pending.cacheKey,
      model: sdkModelSelection(pending.model),
      source: options.source ?? "unknown"
    }));
    return null;
  })();
  return pending.cleanupPromise;
}

async function awaitRunCleanup(pending, phase, work, deadline = Date.now() + runCleanupTimeoutMs) {
  let timer;
  try {
    return await Promise.race([
      Promise.resolve().then(work),
      new Promise((_, reject) => {
        timer = setTimeout(() => reject(new HttpError("SDK cleanup deadline exceeded.", 504, "cursor_sdk_cleanup_timeout")), Math.max(0, deadline - Date.now()));
      })
    ]);
  } catch (error) {
    runtimeCounters.cleanupFailures += 1;
    console.warn(JSON.stringify({
      event: "sdk_run_cleanup_failed", requestId: pending.lastRequestId,
      sessionKey: pending.sessionKey, executionId: pending.executionId,
      agentId: pending.agentId, runId: pending.run?.id, generation: pending.generation,
      phase, errorCode: error?.code ?? "cursor_sdk_cleanup_failed"
    }));
    return null;
  } finally {
    clearTimeout(timer);
  }
}

function pendingLeaseExpiredError() {
  return new HttpError("Cursor SDK pending lease expired. Tool execution outcome remains owned by the caller.", 409, "cursor_sdk_pending_lease_expired");
}

function clearPendingLease(pending) {
  clearTimeout(pending.leaseTimer);
  pending.leaseTimer = null;
  pending.leaseExpiresAt = null;
  pending.waitingSince = null;
}

function renewPendingLease(pending) {
  if (!actorOwnsPendingRun(pending) || pending.terminalError) return;
  clearTimeout(pending.leaseTimer);
  pending.waitingSince ??= Date.now();
  pending.leaseExpiresAt = Date.now() + pendingLeaseMs;
  const expiresAt = pending.leaseExpiresAt;
  const reclaim = () => {
    void withSessionActorTransition(pending.actor, async () => {
      if (pending.leaseExpiresAt !== expiresAt || !actorOwnsPendingRun(pending)) return;
      if (Date.now() < expiresAt) {
        schedule();
        return;
      }
      await expirePendingAgentRun(pending);
    }).catch((error) => {
      console.warn(JSON.stringify({ event: "sdk_pending_lease_reclaim_failed", executionId: pending.executionId, errorCode: error?.code ?? "cursor_sdk_cleanup_failed" }));
    });
  };
  const schedule = () => {
    pending.leaseTimer = setTimeout(reclaim, Math.min(Math.max(0, expiresAt - Date.now()), 2_147_483_647));
    pending.leaseTimer.unref?.();
  };
  schedule();
}

async function expirePendingAgentRun(pending) {
  if (!actorOwnsPendingRun(pending) || pending.terminalError) return;
  runtimeCounters.leaseExpired += 1;
  return cancelActiveRunAndEvictAgent(pending, { source: "lease_expired", error: pendingLeaseExpiredError() });
}

function recordRunTermination(pending, error, source) {
  if (pending.terminationRecorded) return;
  pending.terminationRecorded = true;
  const reason = source === "failed" ? "failed" : source === "lease_expired" ? "lease_expired" : "cancelled";
  if (isAuthenticationSDKError(error)) runtimeCounters.authenticationFailures += 1;
  if (error?.code === "cursor_sdk_cancelled") runtimeCounters.cancelled += 1;
  const toolCallIds = pendingExternalCallIds(pending);
  for (const callId of toolCallIds) {
    retiredToolCalls.set(callId, { cacheKey: pending.cacheKey, error });
  }
  while (retiredToolCalls.size > 4096) retiredToolCalls.delete(retiredToolCalls.keys().next().value);
  const entry = {
    sessionKey: pending.trajectorySessionId, sdkSessionKey: pending.sessionKey,
    executionId: pending.executionId, agentId: pending.agentId, runId: pending.run?.id ?? null,
    requestId: pending.lastRequestId, generation: pending.generation,
    terminatedAt: new Date().toISOString(), reason, source,
    errorCode: codeFromError(error, statusFromError(error)), pendingToolCount: toolCallIds.length
  };
  recentRunTerminations.push(entry);
  if (recentRunTerminations.length > 64) recentRunTerminations.shift();
  logTrajectoryExecutionTerminal(pending, reason === "failed" ? "failed" : "cancelled", error, reason);
  console.info(JSON.stringify({ event: "sdk_run_terminated", ...entry }));
}

function assertNoRetiredToolResults(cacheKey, results) {
  for (const result of results) {
    const retired = retiredToolCalls.get(result.callId);
    if (retired?.cacheKey === cacheKey) throw retired.error;
  }
}

function runtimeSnapshot() {
  const now = Date.now();
  const runs = [...sessionActors.values()].flatMap((actor) => {
    const pending = actor.activeRun;
    if (!pending) return [];
    const subscriber = activePendingAgentSubscriber(pending);
    return [{
      sessionKey: pending.trajectorySessionId, sdkSessionKey: pending.sessionKey,
      requestId: pending.lastRequestId, initialRequestId: pending.requestId,
      executionId: pending.executionId, agentId: pending.agentId, runId: pending.run?.id ?? null,
      generation: pending.generation, model: pending.model ?? null,
      phase: pending.cancelledByRequest ? "cancelling" : pending.emitted.size > 0 ? "waiting_tools"
        : pending.terminalOutput ? "terminal_delivery" : pending.run ? "running" : "starting",
      createdAt: new Date(pending.createdAt).toISOString(), ageMs: now - pending.createdAt,
      subscriber: { attached: Boolean(subscriber), requestId: subscriber?.requestId ?? null },
      pendingToolCount: pending.parked.size, pendingToolCallIds: pendingExternalCallIds(pending),
      waitingSince: pending.waitingSince ? new Date(pending.waitingSince).toISOString() : null,
      leaseExpiresAt: pending.leaseExpiresAt ? new Date(pending.leaseExpiresAt).toISOString() : null,
      leaseRemainingMs: pending.leaseExpiresAt ? Math.max(0, pending.leaseExpiresAt - now) : null,
      terminalError: pending.terminalError ? { code: codeFromError(pending.terminalError, statusFromError(pending.terminalError)), status: statusFromError(pending.terminalError) } : null
    }];
  });
  return {
    schemaVersion: 1, observedAt: new Date(now).toISOString(), serviceInvocationId,
    pid: process.pid, startedAt: runtimeStartedAt, pendingLeaseMs, cleanupTimeoutMs: runCleanupTimeoutMs,
    counts: { agents: activeAgentCount(), activeRuns: runs.length, waitingTools: runs.filter((run) => run.phase === "waiting_tools").length, detachedRuns: runs.filter((run) => !run.subscriber.attached).length },
    counters: { ...runtimeCounters }, runs, recentTerminations: [...recentRunTerminations]
  };
}

function abortPendingToolCallbacks(pending) {
  const abortedResult = {
    output: ABORTED_TOOL_RESULT_MESSAGE,
    isError: true
  };
  const sdkResult = toSdkToolResult(abortedResult);
  clearPendingToolBatchTimer(pending);
  pending.readyBatch = null;
  pending.delivery = null;
  for (const [key, parked] of pending.parked) {
    pending.parked.delete(key);
    pending.emitted.delete(key);
    if (parked.callId) {
      pending.expected.delete(parked.callId);
      pending.settledSdkCallIds.add(parked.callId);
      pending.settledSdkToolResults.set(parked.callId, {
        toolName: parked.toolCall.type,
        argsSha256: summarizeToolTraceValue(parked.toolCall.args).sha256,
        result: sdkResult
      });
    }
    parked.resolve(sdkResult);
  }
}

function requirePendingAgentRunForToolResults(existing, results) {
  if (!existing && results.length > 0) {
    throw new HttpError(
      "No pending Cursor SDK tool call matches the returned results.",
      409,
      "cursor_sdk_tool_result_unmatched"
    );
  }
}

function createPendingAgentRun(cacheKey, agentEntry, requestId, sessionKey, agentContext, trajectory = {}) {
  const actor = sessionActor(cacheKey);
  actor.generation += 1;
  const authoritativeTranscriptItemHashes = agentContext
    ? [...agentContext.transcriptItemHashes]
    : agentEntry.transcriptItemHashes;
  const provisionalTranscriptItemHashes = agentContext
    ? [...agentContext.transcriptItemHashes]
    : agentEntry.provisionalTranscriptItemHashes ?? agentEntry.transcriptItemHashes;
  actor.agentEntry = {
    agent: agentEntry.agent,
    touchedAt: Date.now(),
    systemPromptFingerprint: agentEntry.systemPromptFingerprint,
    bootstrapFingerprint: agentContext?.bootstrapFingerprint ?? agentEntry.bootstrapFingerprint,
    transcriptItemHashes: authoritativeTranscriptItemHashes,
    provisionalTranscriptItemHashes,
    contextSnapshot: actor.agentEntry?.agent === agentEntry.agent
      ? actor.agentEntry.contextSnapshot
      : undefined
  };
  const pending = {
    cacheKey,
    actor,
    generation: actor.generation,
    agent: agentEntry.agent,
    agentId: agentEntry.agent.agentId,
    run: null,
    runAttachment: deferred(),
    runAttachmentSettled: false,
    runCancelled: false,
    cancelledByRequest: null,
    requestIds: new Set(),
    lastRequestId: requestId,
    cleanupPromise: null,
    leaseTimer: null,
    leaseExpiresAt: null,
    waitingSince: null,
    expected: new Set(),
    settledSdkCallIds: new Set(),
    settledSdkToolResults: new Map(),
    parked: new Map(),
    emitted: new Set(),
    readyBatch: null,
    nextEvent: deferred(),
    delivery: null,
    terminalOutput: null,
    terminalError: null,
    toolBatchDiscoveryMs,
    toolBatchGraceMs,
    batchTimer: null,
    nextInternalToolId: 0,
    completionPromise: null,
    requestId,
    sessionKey,
    executionId: trajectory.executionId ?? `execution_${crypto.randomUUID().replaceAll("-", "")}`,
    ingressRequestId: trajectory.ingressRequestId ?? requestId,
    trajectorySessionId: trajectory.trajectorySessionId ?? sessionKey,
    trajectoryInputs: trajectory.trajectoryInputs ?? [],
    executionStartedLogged: false,
    executionTerminalLogged: false,
    outputId: null,
    outputAcceptedAt: null,
    traceSequence: 0,
    streamToolArgsByCallId: new Map(),
    streamToolCallCounts: new Map(),
    callbackToolArgsByCallId: new Map(),
    callbackToolCallCounts: new Map(),
    carriedUsage: null,
    segmentText: "",
    fullText: "",
    bootstrapFingerprint: actor.agentEntry.bootstrapFingerprint,
    systemPromptFingerprint: actor.agentEntry.systemPromptFingerprint,
    transcriptItemHashes: Array.isArray(actor.agentEntry.provisionalTranscriptItemHashes)
      ? [...actor.agentEntry.provisionalTranscriptItemHashes]
      : undefined,
    acceptedBootstrapFingerprint: agentContext?.bootstrapFingerprint,
    acceptedTranscriptItemHashes: agentContext
      ? [...agentContext.transcriptItemHashes]
      : undefined,
    authoritativeBootstrapFingerprint: agentContext?.bootstrapFingerprint,
    authoritativeTranscriptItemHashes: agentContext
      ? [...agentContext.transcriptItemHashes]
      : undefined,
    createdAt: Date.now(),
    firstCallbackAt: null,
    firstParkedAt: null,
    batchFrozenAt: null,
    batchEmittedAt: null,
    batchFreezeCount: 0,
    batchEmissionCount: 0,
    reasoningSegmentOpen: false,
    emitReasoning: false
  };
  actor.activeRun = pending;
  actor.touchedAt = Date.now();
  return pending;
}

function pendingAgentContextState(pending) {
  return typeof pending.authoritativeBootstrapFingerprint === "string"
    && Array.isArray(pending.authoritativeTranscriptItemHashes)
    && Array.isArray(pending.transcriptItemHashes)
    ? {
        systemPromptFingerprint: pending.systemPromptFingerprint,
        bootstrapFingerprint: pending.authoritativeBootstrapFingerprint,
        transcriptItemHashes: [...pending.authoritativeTranscriptItemHashes],
        provisionalTranscriptItemHashes: [...pending.transcriptItemHashes]
      }
    : { systemPromptFingerprint: pending.systemPromptFingerprint };
}

function pendingAuthoritativeContextState(pending) {
  return {
    bootstrapFingerprint: pending.authoritativeBootstrapFingerprint,
    transcriptItemHashes: pending.authoritativeTranscriptItemHashes
  };
}

function pendingProvisionalContextState(pending) {
  const queued = pending.actor.inbox.at(-1);
  const checkpoint = queued?.provisionalCheckpoint;
  if (queued?.agentContext && checkpoint && pending.transcriptItemHashes
    && isTranscriptPrefix(checkpoint, pending.transcriptItemHashes)) {
    return {
      bootstrapFingerprint: queued.agentContext.bootstrapFingerprint,
      transcriptItemHashes: [...queued.agentContext.transcriptItemHashes, ...pending.transcriptItemHashes.slice(checkpoint.length)]
    };
  }
  return {
    bootstrapFingerprint: pending.bootstrapFingerprint,
    transcriptItemHashes: pending.transcriptItemHashes
  };
}

function appendPendingContextItem(pending, value) {
  if (!Array.isArray(pending.transcriptItemHashes)) return;
  pending.transcriptItemHashes.push(contextItemHash(value));
  const entry = pending.actor.agentEntry;
  if (!actorOwnsPendingRun(pending) || entry?.agent !== pending.agent) return;
  entry.provisionalTranscriptItemHashes = [...pending.transcriptItemHashes];
  entry.touchedAt = Date.now();
  pending.actor.touchedAt = entry.touchedAt;
}

function truncatePendingContext(pending, length) {
  if (!Array.isArray(pending.transcriptItemHashes) || !Number.isSafeInteger(length)) return;
  pending.transcriptItemHashes = pending.transcriptItemHashes.slice(0, length);
  const entry = pending.actor.agentEntry;
  if (!actorOwnsPendingRun(pending) || entry?.agent !== pending.agent) return;
  entry.provisionalTranscriptItemHashes = [...pending.transcriptItemHashes];
  entry.touchedAt = Date.now();
  pending.actor.touchedAt = entry.touchedAt;
}

function assertPendingInputContext(pending, current) {
  if (!current || !Array.isArray(pending.authoritativeTranscriptItemHashes)) return;
  if (
    pending.authoritativeBootstrapFingerprint !== current.bootstrapFingerprint
    || !isTranscriptPrefix(pending.authoritativeTranscriptItemHashes, current.transcriptItemHashes)
  ) {
    throw new HttpError(
      "Responses context does not extend the pending Cursor Agent transcript.",
      409,
      "cursor_sdk_agent_context_conflict"
    );
  }
}

function adoptPendingInputContext(pending, current, input) {
  if (!current || !Array.isArray(pending.authoritativeTranscriptItemHashes)) return;
  if (
    pending.authoritativeBootstrapFingerprint !== current.bootstrapFingerprint
    || !isTranscriptPrefix(pending.authoritativeTranscriptItemHashes, current.transcriptItemHashes)
  ) return;
  pending.authoritativeBootstrapFingerprint = current.bootstrapFingerprint;
  pending.authoritativeTranscriptItemHashes = [...current.transcriptItemHashes];
  pending.bootstrapFingerprint = current.bootstrapFingerprint;
  pending.transcriptItemHashes = [...current.transcriptItemHashes];
  const entry = pending.actor.agentEntry;
  if (!actorOwnsPendingRun(pending) || entry?.agent !== pending.agent) return;
  entry.bootstrapFingerprint = pending.authoritativeBootstrapFingerprint;
  entry.transcriptItemHashes = [...pending.authoritativeTranscriptItemHashes];
  entry.provisionalTranscriptItemHashes = [...pending.transcriptItemHashes];
  if (input) entry.contextSnapshot = agentContextSnapshot(input) ?? entry.contextSnapshot;
  entry.touchedAt = Date.now();
  pending.actor.touchedAt = entry.touchedAt;
}

function contextItemHash(value) {
  return crypto.createHash("sha256").update(stableJson(value)).digest("hex");
}

function assistantContextItem(text) {
  return { type: "message", role: "assistant", text, imageCount: 0 };
}

function toolCallContextItem(parked) {
  return {
    type: "tool_call",
    callId: parked.externalCallId ?? parked.callId ?? "",
    name: parked.toolCall.type,
    arguments: normalizeJsonValue(parked.toolCall.args)
  };
}

function attachPendingAgentSubscriber(pending, input = {}) {
  if (!actorOwnsPendingRun(pending)) {
    throw new HttpError("Cursor SDK run is no longer active.", 409, "cursor_sdk_run_inactive");
  }
  const actor = pending.actor;
  const previous = actor.subscriber;
  if (previous) {
    previous.unbindAbort?.();
    actor.subscriber = null;
  }
  const subscriber = {
    actor,
    pending,
    requestId: input.requestId,
    eventSink: input.eventSink,
    deferredEventSink: input.deferredEventSink,
    progressSink: input.progressSink,
    unbindAbort: null
  };
  actor.subscriber = subscriber;
  if (input.requestId) {
    pending.requestIds.add(input.requestId);
    pending.lastRequestId = input.requestId;
  }
  subscriber.unbindAbort = bindPendingAgentRunAbort(pending, input.signal, subscriber);
  signalPendingAgentRun(pending);
  return subscriber;
}

function detachPendingAgentSubscriber(subscriber) {
  if (!subscriber) return;
  subscriber.unbindAbort?.();
  subscriber.unbindAbort = null;
  if (subscriber.actor.subscriber === subscriber) {
    subscriber.actor.subscriber = null;
    if (actorOwnsPendingRun(subscriber.pending) && !subscriber.pending.leaseExpiresAt) {
      renewPendingLease(subscriber.pending);
    }
  }
}

function activePendingAgentSubscriber(pending) {
  if (!actorOwnsPendingRun(pending)) return null;
  const subscriber = pending.actor.subscriber;
  return subscriber?.pending === pending ? subscriber : null;
}

function traceSdkPayload(event) {
  if (!event || typeof event !== "object") return { type: "unknown", value: event };
  switch (event.type) {
    case "assistant":
      return {
        type: "assistant",
        content: (Array.isArray(event.message?.content) ? event.message.content : []).map((block) => {
          if (block?.type === "text") return { type: "text", text: block.text };
          if (block?.type === "tool_use") return { type: "tool_use", id: block.id, name: block.name, input: block.input };
          return { type: block?.type || "unknown" };
        })
      };
    case "thinking":
      return { type: "thinking", text: event.text, thinkingDurationMs: event.thinking_duration_ms };
    case "tool_call":
      return { type: "tool_call", callId: event.call_id, name: event.name, status: event.status, args: event.args };
    case "status":
      return { type: "status", status: event.status, message: event.message };
    case "task":
      return { type: "task", status: event.status, text: event.text };
    case "request":
      return { type: "request", requestId: event.request_id };
    case "system":
      return { type: "system", subtype: event.subtype, model: event.model, tools: event.tools };
    case "user":
      return { type: "user", content: event.message?.content };
    case "usage":
      return { type: "usage", usage: event.usage };
    default:
      return { type: event.type || "unknown" };
  }
}

function semanticUnknownSdkEvent(sdkType, reason, metadata = {}) {
  return [{ kind: "semantic-unknown", sdkType, reason, ...metadata }];
}

function normalizeSdkEvent(event) {
  if (!isRecord(event)) return semanticUnknownSdkEvent("unknown", "invalid_event");
  const sdkType = typeof event.type === "string" && event.type ? event.type : "unknown";
  switch (sdkType) {
    case "assistant": { // Validate every block before allowing any text to escape.
      if (!isRecord(event.message) || !Array.isArray(event.message.content)) {
        return semanticUnknownSdkEvent(sdkType, "invalid_assistant_content");
      }
      const normalized = [];
      for (const block of event.message.content) {
        if (!isRecord(block)) return semanticUnknownSdkEvent(sdkType, "invalid_assistant_block");
        if (block.type === "text") {
          if (typeof block.text !== "string") {
            return semanticUnknownSdkEvent(sdkType, "invalid_assistant_text");
          }
          normalized.push({ kind: "text", sdkType, text: block.text });
          continue;
        }
        if (block.type === "tool_use") {
          if (
            typeof block.id !== "string"
            || !block.id.trim()
            || typeof block.name !== "string"
            || !block.name.trim()
          ) {
            return semanticUnknownSdkEvent(sdkType, "invalid_assistant_tool_use");
          }
          normalized.push({
            kind: "diagnostic",
            sdkType,
            name: "assistant_tool_use",
            block: { id: block.id, name: block.name, input: block.input }
          });
          continue;
        }
        return semanticUnknownSdkEvent(sdkType, "unknown_assistant_block", {
          blockType: typeof block.type === "string" ? block.type : "unknown"
        });
      }
      return normalized.length > 0
        ? normalized
        : [{ kind: "diagnostic", sdkType, name: "assistant_empty" }];
    }
    case "tool_call": {
      const callId = typeof event.call_id === "string" ? event.call_id.trim() : "";
      const sdkName = typeof event.name === "string" ? event.name.trim() : "";
      if (!callId) return semanticUnknownSdkEvent(sdkType, "invalid_tool_call_id");
      if (!sdkName) return semanticUnknownSdkEvent(sdkType, "invalid_tool_name");
      if (!new Set(["running", "completed", "error"]).has(event.status)) {
        return semanticUnknownSdkEvent(sdkType, "unknown_tool_status", {
          status: typeof event.status === "string" ? event.status : "unknown"
        });
      }
      const toolName = sdkName === "mcp" && typeof event.args?.toolName === "string" && event.args.toolName.trim()
        ? event.args.toolName.trim()
        : sdkName;
      const args = sdkName === "mcp" && isRecord(event.args?.args) ? event.args.args : event.args;
      return [{ kind: "tool_call", sdkType, callId, sdkName, toolName, status: event.status, args }];
    }
    case "thinking": {
      if (typeof event.text !== "string") return semanticUnknownSdkEvent(sdkType, "invalid_reasoning_text");
      if (
        event.thinking_duration_ms !== undefined
        && (
          typeof event.thinking_duration_ms !== "number"
          || !Number.isFinite(event.thinking_duration_ms)
          || event.thinking_duration_ms < 0
        )
      ) {
        return semanticUnknownSdkEvent(sdkType, "invalid_reasoning_duration");
      }
      return [{
        kind: "reasoning",
        sdkType,
        text: event.text,
        ...(event.thinking_duration_ms !== undefined ? { thinkingDurationMs: event.thinking_duration_ms } : {})
      }];
    }
    case "usage": {
      const usage = normalizeSdkUsage(event.usage);
      return usage
        ? [{ kind: "usage", sdkType, usage }]
        : semanticUnknownSdkEvent(sdkType, "invalid_usage");
    }
    case "status": {
      if (event.status === "CREATING" || event.status === "RUNNING") {
        return [{
          kind: "progress",
          sdkType,
          status: event.status,
          ...(typeof event.message === "string" ? { message: event.message } : {})
        }];
      }
      if (["FINISHED", "ERROR", "CANCELLED", "EXPIRED"].includes(event.status)) {
        return [{
          kind: "terminal-impacting",
          sdkType,
          status: event.status,
          ...(typeof event.message === "string" ? { message: event.message } : {})
        }];
      }
      return semanticUnknownSdkEvent(sdkType, "unknown_run_status", {
        status: typeof event.status === "string" ? event.status : "unknown"
      });
    }
    case "system":
      return [{ kind: "diagnostic", sdkType, name: "system" }];
    case "user":
      return [{ kind: "diagnostic", sdkType, name: "user" }];
    case "request":
      return [{
        kind: "diagnostic",
        sdkType,
        name: "request",
        ...(typeof event.request_id === "string" ? { requestId: event.request_id } : {})
      }];
    case "task":
      return [{
        kind: "diagnostic",
        sdkType,
        name: "task",
        ...(typeof event.status === "string" ? { status: event.status } : {}),
        ...(typeof event.text === "string" ? { text: event.text } : {})
      }];
    default:
      return semanticUnknownSdkEvent(sdkType, "unknown_event_type");
  }
}

function sdkSemanticUnknownError(event) {
  const error = new HttpError(
    `Cursor SDK emitted an unsupported semantic event (${event.reason}).`,
    502,
    "sdk_semantic_unknown"
  );
  error.sdkType = event.sdkType;
  error.reason = event.reason;
  return error;
}

function logSdkSemanticUnknown(pending, run, error) {
  console.warn(JSON.stringify({
    event: "sdk_semantic_unknown",
    requestId: pending.requestId,
    sessionKey: pending.sessionKey,
    agentId: pending.agentId,
    runId: run.id,
    sdkType: error.sdkType,
    reason: error.reason
  }));
  error.semanticUnknownLogged = true;
}

function terminalRunStatus(status) {
  if (status === "FINISHED") return "finished";
  if (status === "CANCELLED") return "cancelled";
  if (status === "ERROR" || status === "EXPIRED") return "error";
  return null;
}

function assertTerminalStatus(previous, current) {
  if (!previous || previous.status === current.status) return current;
  throw sdkSemanticUnknownError({
    sdkType: "status",
    reason: "conflicting_terminal_status",
    previousStatus: previous.status,
    status: current.status
  });
}

function assertRunResultMatchesTerminalStatus(terminal, result) {
  if (!isRecord(result) || !new Set(["finished", "error", "cancelled"]).has(result.status)) {
    throw sdkSemanticUnknownError({ sdkType: "result", reason: "invalid_run_result" });
  }
  if (!terminal) return;
  const expected = terminalRunStatus(terminal.status);
  if (expected !== result.status) {
    throw sdkSemanticUnknownError({
      sdkType: "status",
      reason: "terminal_status_mismatch",
      status: terminal.status,
      resultStatus: result.status
    });
  }
}

function logSdkTraceEvent(pending, run, event) {
  pending.traceSequence += 1;
  console.info(JSON.stringify({
    event: "sdk_trace_event",
    sequence: pending.traceSequence,
    requestId: pending.requestId,
    sessionKey: pending.sessionKey,
    agentId: pending.agentId,
    runId: run.id,
    sdk: traceSdkPayload(event)
  }));
}

async function consumePendingAgentRun(pending, run) {
  let usage = null;
  let turnUsage = null;
  let terminalStatus = null;
  try {
    for await (const rawEvent of run.stream()) {
      if (pending.terminalError) throw pending.terminalError;
      activePendingAgentSubscriber(pending)?.progressSink?.();
      logSdkTraceEvent(pending, run, rawEvent);
      for (const event of normalizeSdkEvent(rawEvent)) {
        if (event.kind === "semantic-unknown") {
          closePendingReasoningSegment(pending, "semantic_unknown");
          const error = sdkSemanticUnknownError(event);
          logSdkSemanticUnknown(pending, run, error);
          throw error;
        }
        if (event.kind === "tool_call") {
          closePendingReasoningSegment(pending, "tool_call");
          const phase = `stream_${event.status}`;
          const record = logToolArgsTrace({
            pending,
            runId: run.id,
            phase,
            callId: event.callId,
            toolName: event.toolName,
            args: event.args
          });
          const callId = event.callId;
          const streamCount = (pending.streamToolCallCounts.get(callId) || 0) + 1;
          pending.streamToolCallCounts.set(callId, streamCount);
          pending.streamToolArgsByCallId.set(callId, record);
          console.info(JSON.stringify({
            event: "sdk_tool_event_observed",
            ...pendingDiagnosticClock(pending),
            phase,
            requestId: pending.requestId,
            sessionKey: pending.sessionKey,
            runId: run.id,
            callId,
            toolName: event.toolName,
            streamCount,
            state: pendingToolState(pending)
          }));
          recordPendingToolCallStatus(pending, callId, event.status);
          continue;
        }
        if (event.kind === "usage") {
          turnUsage = event.usage;
          continue;
        }
        if (event.kind === "text") {
          closePendingReasoningSegment(pending, "assistant_text");
          pending.outputAcceptedAt ??= new Date().toISOString();
          const outputId = currentTrajectoryOutputId(pending);
          pending.segmentText += event.text;
          pending.fullText += event.text;
          const subscriber = activePendingAgentSubscriber(pending);
          if (subscriber?.eventSink && event.text) {
            subscriber.eventSink({
              type: "text",
              text: event.text,
              outputId,
              executionId: pending.executionId,
              runId: run.id,
              agentId: pending.agentId
            });
          }
          continue;
        }
        if (event.kind === "reasoning") {
          emitPendingReasoningEvent(pending, event);
          continue;
        }
        if (event.kind === "terminal-impacting") {
          closePendingReasoningSegment(pending, "terminal_status");
          terminalStatus = assertTerminalStatus(terminalStatus, event);
        }
      }
    }
    closePendingReasoningSegment(pending, "stream_ended");
    const result = await run.wait();
    assertRunResultMatchesTerminalStatus(terminalStatus, result);
    const cumulativeUsage = normalizeSdkUsage(result.usage);
    if (result.usage !== undefined && !cumulativeUsage) {
      throw sdkSemanticUnknownError({ sdkType: "result", reason: "invalid_result_usage" });
    }
    console.info(JSON.stringify({
      event: "cursor_usage_observed",
      runId: run.id,
      agentId: pending.agentId,
      turnUsage,
      cumulativeRunUsage: cumulativeUsage,
      exposedUsage: turnUsage ? "per_turn" : "prompt_estimate"
    }));
    // RunResult.usage is cumulative across turns. Only the usage event emitted
    // for this turn may cross the bridge boundary; the caller falls back to its
    // full prompt estimate when the SDK did not emit a per-turn usage event.
    usage = turnUsage;
    if (result.status === "error") throw sdkRunFailureError(result);
    let finalText = pending.segmentText;
    if (!pending.fullText && typeof result.result === "string") {
      pending.fullText = result.result;
      finalText = result.result;
    }
    const publishedFinalText = stripFinalMarker(finalText);
    console.info(JSON.stringify({
      event: "sdk_trace_output",
      requestId: pending.requestId,
      sessionKey: pending.sessionKey,
      agentId: pending.agentId,
      runId: run.id,
      status: result.status,
      textChars: publishedFinalText.length
    }));
    const outputId = finalizeTrajectoryOutput(pending, run.id, "final", publishedFinalText);
    const output = {
      text: publishedFinalText,
      toolCalls: [],
      agentID: pending.agentId,
      runID: run.id,
      executionID: pending.executionId,
      outputID: outputId,
      outputType: "final",
      status: result.status,
      ...(usage ? { usage } : {})
    };
    if (output.text) appendPendingContextItem(pending, assistantContextItem(output.text));
    logTrajectoryExecutionTerminal(pending, result.status, null, "run_wait");
    await completePendingAgentRun(pending, output);
    return output;
  } catch (error) {
    closePendingReasoningSegment(pending, "run_error");
    if (error?.code === "sdk_semantic_unknown" && !error.semanticUnknownLogged) {
      logSdkSemanticUnknown(pending, run, error);
    }
    await failPendingAgentRun(pending, error, { cancelRun: true });
    throw error;
  }
}

function emitPendingReasoningEvent(pending, event) {
  if (!pending.emitReasoning) return;
  if (event.text) {
    pending.reasoningSegmentOpen = true;
    activePendingAgentSubscriber(pending)?.eventSink?.({ type: "reasoning", text: event.text, done: false });
  }
  if (event.thinkingDurationMs === undefined || !pending.reasoningSegmentOpen) return;
  activePendingAgentSubscriber(pending)?.eventSink?.({
    type: "reasoning",
    text: "",
    done: true,
    thinkingDurationMs: event.thinkingDurationMs
  });
  pending.reasoningSegmentOpen = false;
}

function closePendingReasoningSegment(pending, reason) {
  if (!pending.reasoningSegmentOpen) return;
  pending.reasoningSegmentOpen = false;
  activePendingAgentSubscriber(pending)?.eventSink?.({ type: "reasoning", text: "", done: true });
  console.warn(JSON.stringify({
    event: "cursor_sdk_reasoning_segment_closed",
    requestId: pending.requestId,
    sessionKey: pending.sessionKey,
    runId: pending.run?.id || pending.cacheKey,
    reason
  }));
}

async function waitForPendingAgentEvent(pending, subscriberInput) {
  if (pending.terminalError) throw pending.terminalError;
  const subscriber = subscriberInput ?? attachPendingAgentSubscriber(pending);
  const detachOnReturn = subscriberInput === undefined;
  try {
    for (;;) {
      if (pending.terminalError) throw pending.terminalError;
      if (pending.leaseExpiresAt && pending.leaseExpiresAt <= Date.now()) throw pendingLeaseExpiredError();
      if (pending.actor.subscriber !== subscriber) {
        throw new HttpError(
          "Cursor SDK stream subscriber was replaced by a newer request.",
          499,
          "cursor_sdk_subscriber_replaced"
        );
      }
      const event = takePendingAgentEvent(pending);
      if (event?.type === "tool_call") {
        renewPendingLease(pending);
        for (const call of event.calls) {
          const comparedTo = call.sdkCallId ? pending.callbackToolArgsByCallId.get(call.sdkCallId) : undefined;
          logToolArgsTrace({
            pending,
            runId: pending.run?.id || pending.cacheKey,
            phase: "bridge_output",
            callId: call.sdkCallId,
            toolName: call.toolCall.type,
            args: call.toolCall.args,
            comparedTo
          });
        }
        return {
          text: String(event.narration ?? "").trim(),
          toolCalls: event.calls.map((call) => ({
            ...(call.callId ? { callId: call.callId } : {}),
            name: call.toolCall.type,
            arguments: call.toolCall.args,
            trajectoryId: call.outputId,
            executionId: pending.executionId,
            runId: pending.run?.id || pending.cacheKey,
            agentId: pending.agentId
          })),
          agentID: pending.agentId,
          runID: pending.run?.id || pending.cacheKey,
          executionID: pending.executionId,
          ...(event.narrationOutputId ? {
            outputID: event.narrationOutputId
          } : {}),
          outputType: "commentary",
          status: "tool_call"
        };
      }
      if (event?.type === "done") {
        clearPendingToolBatchTimer(pending);
        pending.readyBatch = null;
        const usage = combineSdkUsage(pending.carriedUsage, event.output.usage);
        const output = usage ? { ...event.output, usage } : { ...event.output };
        Object.defineProperty(output, pendingAgentOutputOwner, {
          value: { pending, delivery: pending.delivery },
          enumerable: false
        });
        return output;
      }

      const wakeup = pending.nextEvent;
      await wakeup.promise;
      if (pending.nextEvent === wakeup) pending.nextEvent = deferred();
    }
  } finally {
    if (detachOnReturn) detachPendingAgentSubscriber(subscriber);
  }
}

function takePendingAgentEvent(pending) {
  if (pending.terminalError) throw pending.terminalError;
  if (pending.delivery) return pending.delivery.event;
  if (pending.emitted.size === 0 && pending.readyBatch?.size > 0) {
    const batch = [...pending.readyBatch].flatMap((key) => {
      const parked = pending.parked.get(key);
      return parked ? [[key, parked]] : [];
    });
    pending.readyBatch = null;
    if (batch.length > 0) {
      for (const [key] of batch) pending.emitted.add(key);
      pending.batchEmittedAt = Date.now();
      pending.batchEmissionCount += 1;
      console.info(JSON.stringify({
        event: "sdk_tool_batch_emitted",
        ...pendingDiagnosticClock(pending),
        requestId: pending.requestId,
        sessionKey: pending.sessionKey,
        runId: pending.run?.id || pending.cacheKey,
        batchIndex: pending.batchEmissionCount,
        callIds: batch.map(([, parked]) => parked.callId).filter(Boolean),
        state: pendingToolState(pending)
      }));
      schedulePendingToolBatch(pending);
      const runId = pending.run?.id || pending.cacheKey;
      const narration = takePendingNarration(pending);
      const narrationOutputId = String(narration ?? "").trim()
        ? finalizeTrajectoryOutput(pending, runId, "commentary", narration)
        : undefined;
      const event = {
        type: "tool_call",
        calls: batch.map(([, parked]) => ({
          sdkCallId: parked.callId,
          callId: parked.externalCallId,
          toolCall: parked.toolCall,
          outputId: logTrajectoryToolOutput(pending, runId, parked)
        })),
        narration,
        narrationOutputId
      };
      const narrationText = String(event.narration ?? "").trim();
      if (narrationText) appendPendingContextItem(pending, assistantContextItem(narrationText));
      const preToolCallCheckpointLength = pending.transcriptItemHashes?.length;
      for (const [, parked] of batch) appendPendingContextItem(pending, toolCallContextItem(parked));
      pending.delivery = { type: "tool_call", event, preToolCallCheckpointLength };
      return event;
    }
  }
  if (pending.terminalOutput && pending.parked.size === 0 && pending.emitted.size === 0
    && !pending.actor.inbox.some((turn) => turn.state === "native_pending")) {
    const event = { type: "done", output: pending.terminalOutput };
    pending.delivery = { type: "done", event };
    return event;
  }
  return null;
}

function acknowledgePendingAgentOutput(output) {
  const owner = output?.[pendingAgentOutputOwner];
  if (!owner || owner.delivery?.type !== "done") return false;
  const { pending, delivery } = owner;
  if (pending.delivery !== delivery) return false;
  const resumable = output.status === "finished"
    && !pending.terminalError
    && actorOwnsPendingRun(pending)
    && pending.parked.size === 0
    && pending.emitted.size === 0
    && typeof pending.model === "string"
    && Boolean(pending.model);
  owner.acknowledgement = resumable
    ? writePersistedAgentState(pending.cacheKey, {
        sdkAgentId: pending.agentId,
        model: pending.model,
        dirty: false,
        ...pendingAgentContextState(pending)
      }, {
        guard: () => !pending.terminalError && actorOwnsAgentGeneration(pending)
      }).catch((error) => {
        console.warn(JSON.stringify({
          event: "sdk_agent_state_clean_failed",
          requestId: pending.requestId,
          cacheKey: pending.cacheKey,
          sessionKey: pending.sessionKey,
          agentId: pending.agentId,
          runId: pending.run?.id,
          model: sdkModelSelection(pending.model),
          message: error instanceof Error ? error.message : String(error)
        }));
      })
    : Promise.resolve();
  pending.delivery = null;
  clearPendingLease(pending);
  if (actorOwnsPendingRun(pending)) {
    pending.actor.activeRun = null;
    pending.actor.touchedAt = Date.now();
  }
  return true;
}

function pendingAgentOutputAcknowledgement(output) {
  return output?.[pendingAgentOutputOwner]?.acknowledgement ?? Promise.resolve();
}

function parkPendingToolCall(pending, { callId, toolCall }) {
  if (pending.terminalError) return Promise.reject(pending.terminalError);
  const settledSdkToolResults = pending.settledSdkToolResults ??= new Map();
  const key = callId ? `sdk:${callId}` : `anonymous:${pending.nextInternalToolId++}`;
  const parked = pending.parked.get(key);
  const settled = callId ? settledSdkToolResults.get(callId) : undefined;
  const previous = parked || settled;
  if (previous) {
    const argsSha256 = summarizeToolTraceValue(toolCall.args).sha256;
    const previousToolName = parked ? previous.toolCall.type : previous.toolName;
    const previousArgsSha256 = parked
      ? summarizeToolTraceValue(previous.toolCall.args).sha256
      : previous.argsSha256;
    const argsMatch = previousToolName === toolCall.type && previousArgsSha256 === argsSha256;
    const action = argsMatch
      ? parked
        ? "reuse_parked_callback"
        : "reuse_settled_result"
      : "reject_mismatched_duplicate";
    console.warn(JSON.stringify({
      event: "sdk_tool_call_duplicate",
      ...pendingDiagnosticClock(pending),
      requestId: pending.requestId,
      sessionKey: pending.sessionKey,
      runId: pending.run?.id || pending.cacheKey,
      callId,
      toolName: toolCall.type,
      reason: parked ? "parked" : "settled",
      action,
      argsMatch,
      streamCount: callId ? pending.streamToolCallCounts.get(callId) || 0 : 0,
      callbackCount: callId ? pending.callbackToolCallCounts.get(callId) || 0 : 0,
      state: pendingToolState(pending)
    }));
    if (argsMatch) return parked?.promise ?? Promise.resolve(settled.result);
    return Promise.reject(new HttpError(
      `Cursor SDK repeated forwarded tool call ${callId || key}.`,
      409,
      "cursor_sdk_tool_call_duplicate"
    ));
  }
  const result = deferred();
  pending.firstCallbackAt ??= Date.now();
  pending.parked.set(key, {
    callId,
    externalCallId: externalToolCallId(
      pending.sessionKey,
      `${pending.executionId}\0${callId || key}`,
      toolCall.type
    ),
    toolCall,
    promise: result.promise,
    resolve: result.resolve,
    reject: result.reject
  });
  pending.firstParkedAt ??= Date.now();
  schedulePendingToolBatch(pending);
  return result.promise;
}

function recordPendingToolCallStatus(pending, callId, status) {
  if (!callId) return;
  if (status === "running") {
    if (pending.settledSdkCallIds.has(callId) || pending.expected.has(callId)) return;
    pending.expected.add(callId);
  } else if (status === "completed" || status === "error") {
    pending.expected.delete(callId);
    pending.settledSdkCallIds.add(callId);
  }
  schedulePendingToolBatch(pending);
}

function schedulePendingToolBatch(pending) {
  if (pending.emitted.size > 0) return;
  if (pending.readyBatch?.size > 0) return;
  const hasUnemitted = [...pending.parked.keys()].some((key) => !pending.emitted.has(key));
  if (!hasUnemitted) {
    clearPendingToolBatchTimer(pending);
    return;
  }
  const observedCallKeys = new Set([...pending.expected].map((callId) => `sdk:${callId}`));
  for (const key of pending.parked.keys()) observedCallKeys.add(key);
  // shortcut: timers approximate the missing SDK batch-end event; remove when the SDK exposes one.
  const delayMs = Math.max(0, observedCallKeys.size > 1
    ? pending.toolBatchGraceMs
    : pending.toolBatchDiscoveryMs);
  if (delayMs === 0) {
    freezePendingToolBatch(pending);
    return;
  }
  clearPendingToolBatchTimer(pending);
  const timer = setTimeout(() => {
    if (pending.batchTimer !== timer) return;
    pending.batchTimer = null;
    freezePendingToolBatch(pending);
  }, delayMs);
  pending.batchTimer = timer;
  timer.unref?.();
}

function freezePendingToolBatch(pending) {
  if (pending.readyBatch?.size > 0) return;
  const available = [...pending.parked.entries()].filter(([key]) => !pending.emitted.has(key));
  if (available.length === 0) {
    clearPendingToolBatchTimer(pending);
    return;
  }
  // shortcut: anonymous SDK calls remain singleton; remove when SDK call IDs are always available.
  const batch = available.some(([, parked]) => !parked.callId) ? available.slice(0, 1) : available;
  clearPendingToolBatchTimer(pending);
  pending.batchFrozenAt = Date.now();
  pending.batchFreezeCount += 1;
  pending.readyBatch = new Set(batch.map(([key]) => key));
  console.info(JSON.stringify({
    event: "sdk_tool_batch_frozen",
    ...pendingDiagnosticClock(pending),
    requestId: pending.requestId,
    sessionKey: pending.sessionKey,
    agentId: pending.agentId,
    runId: pending.run?.id || pending.cacheKey,
    model: sdkModelSelection(pending.model),
    batchIndex: pending.batchFreezeCount,
    callIds: batch.map(([, parked]) => parked.callId).filter(Boolean),
    availableCallIds: available.map(([, parked]) => parked.callId).filter(Boolean),
    expected: [...pending.expected],
    state: pendingToolState(pending)
  }));
  signalPendingAgentRun(pending);
}

function clearPendingToolBatchTimer(pending) {
  if (pending.batchTimer) clearTimeout(pending.batchTimer);
  pending.batchTimer = null;
}

function resolvePendingToolResults(pending, results, options = {}) {
  if (pending.terminalError) throw pending.terminalError;
  if (pending.leaseExpiresAt && pending.leaseExpiresAt <= Date.now()) {
    throw pendingLeaseExpiredError();
  }
  if (pending.emitted.size === 0) {
    throw new HttpError("No pending Cursor SDK tool call matches the returned results.", 409, "cursor_sdk_tool_result_unmatched");
  }
  const emitted = [...pending.emitted].map((key) => ({ key, parked: pending.parked.get(key) }));
  console.info(JSON.stringify({
    event: "sdk_tool_results_resolving",
    ...pendingDiagnosticClock(pending),
    requestId: pending.requestId,
    sessionKey: pending.sessionKey,
    runId: pending.run?.id || pending.cacheKey,
    resultCallIds: results.map((result) => result.callId).filter(Boolean),
    emittedCallIds: emitted.map(({ parked }) => parked?.callId).filter(Boolean),
    state: pendingToolState(pending)
  }));
  if (emitted.some(({ parked }) => !parked)) {
    throw new HttpError("No pending Cursor SDK tool call matches the returned results.", 409, "cursor_sdk_tool_result_unmatched");
  }

  if (emitted.some(({ parked }) => !parked.callId)) {
    // shortcut: singleton anonymous calls pair by position; remove when SDK call IDs are always available.
    if (emitted.length !== 1 || results.length !== 1) {
      throw new HttpError(
        `Expected ${emitted.length} Cursor SDK tool result(s), received ${results.length}.`,
        409,
        "cursor_sdk_tool_result_batch_mismatch"
      );
    }
    const [{ key, parked }] = emitted;
    if (results[0].callId && results[0].callId !== parked.externalCallId) {
      throw new HttpError("Tool result does not match the pending callback.", 409, "cursor_sdk_tool_result_batch_mismatch");
    }
    const annotationTurns = options.annotationTurns ?? [];
    const result = annotationTurns.length > 0
      ? toolResultWithSteeringAnnotation(results[0], annotationTurns)
      : results[0];
    if (annotationTurns.length > 0) recordSteeringAnnotation(pending, annotationTurns);
    if (pending.delivery?.type === "tool_call") pending.delivery = null;
    pending.emitted.delete(key);
    pending.parked.delete(key);
    if (parked.callId) {
      pending.expected.delete(parked.callId);
      pending.settledSdkCallIds.add(parked.callId);
    }
    const sdkResult = toSdkToolResult(result);
    if (parked.callId) {
      pending.settledSdkToolResults.set(parked.callId, {
        toolName: parked.toolCall.type,
        argsSha256: summarizeToolTraceValue(parked.toolCall.args).sha256,
        result: sdkResult
      });
    }
    parked.resolve(sdkResult);
    clearPendingLease(pending);
    logTrajectoryInputsAccepted(pending, [result], "tool_callback");
    schedulePendingToolBatch(pending);
    signalPendingAgentRun(pending);
    return;
  }

  const emittedByCallId = new Map(emitted.map((entry) => [entry.parked.externalCallId, entry]));
  const matchedResults = new Map();
  for (const result of results) {
    const callId = typeof result.callId === "string" ? result.callId : "";
    if (!emittedByCallId.has(callId) || matchedResults.has(callId)) {
      console.warn(JSON.stringify({
        event: "sdk_tool_result_ignored",
        reason: matchedResults.has(callId) ? "replayed" : "unknown",
        requestId: pending.requestId,
        sessionKey: pending.sessionKey,
        callId
      }));
      continue;
    }
    matchedResults.set(callId, result);
  }

  const missingCallIds = [...emittedByCallId.keys()].filter((callId) => !matchedResults.has(callId));
  if (missingCallIds.length > 0) {
    throw new HttpError(
      `Missing Cursor SDK tool result(s) for: ${missingCallIds.join(", ")}.`,
      409,
      "cursor_sdk_tool_result_batch_mismatch"
    );
  }

  const annotationTurns = options.annotationTurns ?? [];
  clearPendingLease(pending);
  if (annotationTurns.length > 0) {
    const finalCallId = emitted.at(-1).parked.externalCallId;
    matchedResults.set(
      finalCallId,
      toolResultWithSteeringAnnotation(matchedResults.get(finalCallId), annotationTurns)
    );
    recordSteeringAnnotation(pending, annotationTurns);
  }
  if (pending.delivery?.type === "tool_call") pending.delivery = null;
  for (const [callId, { key, parked }] of emittedByCallId) {
    pending.emitted.delete(key);
    pending.parked.delete(key);
    if (parked.callId) {
      pending.expected.delete(parked.callId);
      pending.settledSdkCallIds.add(parked.callId);
    }
    const sdkResult = toSdkToolResult(matchedResults.get(callId));
    if (parked.callId) {
      pending.settledSdkToolResults.set(parked.callId, {
        toolName: parked.toolCall.type,
        argsSha256: summarizeToolTraceValue(parked.toolCall.args).sha256,
        result: sdkResult
      });
    }
    parked.resolve(sdkResult);
    logTrajectoryInputsAccepted(pending, [matchedResults.get(callId)], "tool_callback");
  }
  schedulePendingToolBatch(pending);
  signalPendingAgentRun(pending);
}

function toolResultWithSteeringAnnotation(result, turns) {
  const annotation = turns
    .map((turn) => `<user_interjection>\n${turn.prompt}\n</user_interjection>`)
    .join("\n\n");
  const output = stringifyToolResult(result.output);
  return {
    ...result,
    output: output ? `${output}\n\n${annotation}` : annotation,
    images: [...(result.images ?? []), ...turns.flatMap((turn) => turn.images ?? [])]
  };
}

function recordSteeringAnnotation(pending, turns) {
  logTrajectoryInputsAccepted(
    pending,
    turns.flatMap((turn) => turn.trajectoryInputs ?? []),
    "tool_annotation"
  );
  markSteeringTurnsDelivered(pending.actor, turns, "annotated");
  console.info(JSON.stringify({
    event: "sdk_steering_turns_annotated",
    cacheKey: pending.cacheKey,
    sessionKey: pending.sessionKey,
    runId: pending.run?.id || pending.cacheKey,
    turnCount: turns.length
  }));
}

async function completePendingAgentRun(pending, output) {
  if (pending.terminalError || pending.cancelledByRequest) return;
  pending.terminalOutput = output;
  if (pending.parked.size === 0 && pending.emitted.size === 0) {
    clearPendingToolBatchTimer(pending);
    pending.readyBatch = null;
  }
  signalPendingAgentRun(pending);
  if (!activePendingAgentSubscriber(pending) && !pending.leaseExpiresAt) renewPendingLease(pending);
}

function failPendingAgentRun(pending, error, options = {}) {
  if (pending.terminalError) return pending.failurePromise ?? pending.cleanupPromise ?? Promise.resolve();
  const ownsRun = actorOwnsPendingRun(pending);
  closePendingReasoningSegment(pending, "failure");
  const runId = pending.run?.id || pending.cacheKey;
  if (pending.segmentText) {
    finalizeTrajectoryOutput(pending, runId, "commentary", pending.segmentText, true);
    pending.segmentText = "";
  }
  logTrajectory("trajectory_error", {
    sessionKey: pending.trajectorySessionId,
    sdkSessionKey: pending.sessionKey,
    ingressRequestId: pending.ingressRequestId,
    requestId: pending.requestId,
    executionId: pending.executionId,
    agentId: pending.agentId,
    ...(pending.run?.id ? { runId: pending.run.id } : {}),
    errorCode: error?.code ?? "cursor_sdk_run_failed",
    phase: pending.run ? "run" : "agent_send",
    retryable: isRetryableSDKRunError(error),
    terminal: true
  });
  logTrajectoryExecutionTerminal(
    pending,
    pending.run ? "failed" : "send_failed",
    error,
    pending.run ? "run" : "agent_send"
  );
  console.warn(JSON.stringify({
    event: "sdk_pending_run_failed",
    ...pendingDiagnosticClock(pending),
    requestId: pending.requestId,
    sessionKey: pending.sessionKey,
    agentId: pending.agentId,
    runId: pending.run?.id || pending.cacheKey,
    model: sdkModelSelection(pending.model),
    error: {
      name: error?.name,
      code: error?.code,
      message: error?.message || String(error)
    },
    cancelRun: options.cancelRun === true,
    state: pendingToolState(pending)
  }));
  pending.terminalError = error;
  pending.terminalOutput = null;
  clearPendingLease(pending);
  if (ownsRun) recordRunTermination(pending, error, "failed");
  const stateBarrier = ownsRun && typeof pending.model === "string" && pending.model
    ? writePersistedAgentState(pending.cacheKey, {
        sdkAgentId: pending.agentId,
        model: pending.model,
        dirty: true,
        ...pendingAgentContextState(pending)
      }).then(() => true).catch((stateError) => {
        console.warn(JSON.stringify({
          event: "sdk_agent_state_dirty_failed",
          requestId: pending.requestId,
          cacheKey: pending.cacheKey,
          sessionKey: pending.sessionKey,
          agentId: pending.agentId,
          runId: pending.run?.id,
          model: sdkModelSelection(pending.model),
          message: stateError instanceof Error ? stateError.message : String(stateError)
        }));
        return false;
      })
    : Promise.resolve(false);
  pending.carriedUsage = null;
  clearPendingToolBatchTimer(pending);
  pending.readyBatch = null;
  pending.delivery = null;
  for (const parked of pending.parked.values()) parked.reject(error);
  pending.parked.clear();
  pending.emitted.clear();
  if (ownsRun) {
    pending.actor.activeRun = null;
    pending.actor.touchedAt = Date.now();
  }
  if (ownsRun && pending.actor.subscriber?.pending === pending) {
    pending.actor.subscriber.unbindAbort?.();
    pending.actor.subscriber = null;
  }
  const contextOverflow = error?.code === "cursor_sdk_context_compacted";
  const cleanupDeadline = Date.now() + runCleanupTimeoutMs;
  const cancellationRequested = options.cancelRun === true && Boolean(pending.run);
  const cancellation = cancellationRequested
    ? awaitRunCleanup(pending, "cancel", () => cancelPendingSdkRun(pending), cleanupDeadline)
    : Promise.resolve();
  const dispose = () => ownsRun
    ? awaitRunCleanup(pending, "dispose", () => evictAgent(pending.cacheKey, pending.agent, {
        invalidatePersistedPromise: stateBarrier,
        awaitDispose: isAuthenticationSDKError(error) || contextOverflow,
        keepActor: true
      }), cleanupDeadline)
    : Promise.resolve();
  const eviction = contextOverflow ? cancellation.then(dispose) : dispose();
  signalPendingAgentRun(pending);
  pending.failurePromise = Promise.all([stateBarrier, eviction, cancellation])
    .then(([, disposed, cancelled]) => {
      if (!contextOverflow) return;
      error.contextRetrySafe = ownsRun && cancellationRequested
        && disposed !== null && cancelled !== null;
      try {
        console.info(JSON.stringify({
          event: "sdk_context_overflow_cleanup",
          requestId: pending.requestId,
          sessionKey: pending.sessionKey,
          executionId: pending.executionId,
          runId: pending.run?.id,
          generation: pending.generation,
          contextRetrySafe: error.contextRetrySafe
        }));
      } catch { /* Cleanup ownership does not depend on observation. */ }
    });
  if (contextOverflow) error.contextRecoveryBarrier = pending.failurePromise;
  return pending.failurePromise;
}

async function attachPendingAgentRun(pending, run) {
  pending.run = run;
  settlePendingRunAttachment(pending);
  const cancellation = pending.terminalError ?? pending.cancelledByRequest;
  if (!cancellation) {
    startNativeSteering(pending);
    return;
  }
  await awaitRunCleanup(pending, "late_attachment_cancel", () => cancelPendingSdkRun(pending));
  throw cancellation;
}

async function cancelPendingSdkRun(pending) {
  if (!pending.run || pending.runCancelled) return;
  pending.runCancelled = true;
  await pending.run.cancel();
}

function settlePendingRunAttachment(pending) {
  if (pending.runAttachmentSettled) return;
  pending.runAttachmentSettled = true;
  pending.runAttachment.resolve();
}

function bindPendingAgentRunAbort(pending, signal, subscriber) {
  if (!signal) return () => {};
  const abort = () => {
    if (subscriber && pending.actor.subscriber !== subscriber) return;
    void withSessionActorTransition(pending.actor, () => {
      if (subscriber && pending.actor.subscriber !== subscriber) return;
      if (signal.reason?.code === "cursor_sdk_subscriber_disconnected") {
        detachPendingAgentSubscriber(subscriber);
        signalPendingAgentRun(pending);
        return;
      }
      return cancelActiveRunAndEvictAgent(pending, {
        source: "subscriber_abort",
        error: signal.reason ?? cancelledAgentRequestError()
      });
    }).catch((error) => {
      console.warn(JSON.stringify({
        event: "sdk_pending_run_cancel_agent_eviction_failed",
        requestId: pending.requestId,
        cacheKey: pending.cacheKey,
        sessionKey: pending.sessionKey,
        agentId: pending.agentId,
        runId: pending.run?.id,
        model: sdkModelSelection(pending.model),
        message: error instanceof Error ? error.message : String(error)
      }));
    });
  };
  if (signal.aborted) abort();
  else signal.addEventListener("abort", abort, { once: true });
  return () => signal.removeEventListener("abort", abort);
}

function openAgentRequestLifecycle(requestId, request, response, options = {}) {
  const idleTimeoutMs = options.idleTimeoutMs ?? runIdleTimeoutMs;
  const maxTimeoutMs = options.maxTimeoutMs ?? runMaxTimeoutMs;
  let entry = agentRequestLifecycles.get(requestId);
  if (entry && !entry.expiry) {
    throw new HttpError("Another request is already using this Cursor SDK request ID.", 409, "cursor_sdk_request_conflict");
  }
  if (!entry) {
    entry = { controller: new AbortController(), expiry: null };
    agentRequestLifecycles.set(requestId, entry);
  }
  if (entry.expiry) clearTimeout(entry.expiry);
  entry.expiry = null;

  const abortFromTransport = () => {
    if (response?.writableEnded) return;
    entry.controller.abort(new HttpError("Cursor SDK subscriber disconnected.", 499, "cursor_sdk_subscriber_disconnected"));
  };
  request?.once("aborted", abortFromTransport);
  response?.once("close", abortFromTransport);
  response?.once("error", abortFromTransport);
  let idleDeadline = null;
  const touch = () => {
    if (entry.controller.signal.aborted) return;
    if (idleDeadline) clearTimeout(idleDeadline);
    idleDeadline = setTimeout(() => {
      entry.controller.abort(new HttpError("Cursor SDK bridge run became idle.", 504, "cursor_sdk_idle_timeout"));
    }, idleTimeoutMs);
    idleDeadline.unref?.();
  };
  touch();
  const maxDeadline = entry.controller.signal.aborted
    ? null
    : setTimeout(() => {
        entry.controller.abort(new HttpError("Cursor SDK bridge run timed out.", 504, "cursor_sdk_timeout"));
      }, maxTimeoutMs);
  maxDeadline?.unref?.();

  return {
    signal: entry.controller.signal,
    touch,
    close: () => {
      if (idleDeadline) clearTimeout(idleDeadline);
      if (maxDeadline) clearTimeout(maxDeadline);
      request?.off("aborted", abortFromTransport);
      response?.off("close", abortFromTransport);
      response?.off("error", abortFromTransport);
      if (agentRequestLifecycles.get(requestId) === entry) {
        agentRequestLifecycles.delete(requestId);
      }
    }
  };
}

async function cancelAgentRequest(requestId, error, ownership) {
  const actor = ownership
    ? sessionActors.get(agentCacheKey(ownership))
    : [...sessionActors.values()].find((actor) => actor.activeRun?.requestIds.has(requestId));
  const pending = actor?.activeRun;
  const generation = pending?.generation;
  const matches = () => {
    if (!pending || !actorOwnsPendingRun(pending) || pending.generation !== generation || pending.cancelledByRequest) return false;
    if (pending.requestIds.has(requestId)) return pending.lastRequestId === requestId;
    if (actor.subscriber) return false;
    const ids = ownership?.pendingToolCallIds;
    const emitted = pendingExternalCallIds(pending);
    return Array.isArray(ids) && ids.length > 0 && ids.length === emitted.length
      && ids.every((id) => typeof id === "string" && id.length > 0)
      && new Set(ids).size === ids.length && emitted.every((id) => ids.includes(id));
  };
  let entry = agentRequestLifecycles.get(requestId);
  const cancelled = Boolean(entry && !entry.expiry && !entry.controller.signal.aborted);
  if (!entry) {
    entry = { controller: new AbortController(), expiry: null };
    entry.expiry = setTimeout(() => {
      if (agentRequestLifecycles.get(requestId) === entry) {
        agentRequestLifecycles.delete(requestId);
      }
    }, runMaxTimeoutMs);
    entry.expiry.unref?.();
    agentRequestLifecycles.set(requestId, entry);
    pruneAgentRequestLifecycles();
  }
  entry.controller.abort(error);
  if (!pending) return cancelled;
  const runCancelled = await withSessionActorTransition(actor, async () => {
    if (!matches()) return false;
    await cancelActiveRunAndEvictAgent(pending, { source: "caller_cancel", error });
    return true;
  });
  return cancelled || runCancelled;
}

function pruneAgentRequestLifecycles() {
  if (agentRequestLifecycles.size <= maxAgentRequestLifecycles) return;
  for (const [requestId, entry] of agentRequestLifecycles) {
    if (agentRequestLifecycles.size <= maxAgentRequestLifecycles) return;
    if (!entry.expiry) continue;
    clearTimeout(entry.expiry);
    agentRequestLifecycles.delete(requestId);
  }
}

function signalPendingAgentRun(pending) {
  pending.nextEvent.resolve();
}

function toSdkToolResult(result) {
  if (result.images?.length) {
    return {
      content: [
        { type: "text", text: stringifyToolResult(result.output) },
        ...result.images.map((image) => ({ type: "image", data: image.data, mimeType: image.mimeType }))
      ],
      ...(result.isError ? { isError: true } : {})
    };
  }
  if (result.isError) {
    return { content: [{ type: "text", text: stringifyToolResult(result.output) }], isError: true };
  }
  return typeof result.output === "string" ? result.output : result.output ?? "";
}

function normalizeSdkUsage(value) {
  if (!isRecord(value)) return null;
  const keys = ["inputTokens", "outputTokens", "cacheReadTokens", "cacheWriteTokens", "totalTokens"];
  if (keys.some((key) => typeof value[key] !== "number" || !Number.isFinite(value[key]) || value[key] < 0)) {
    return null;
  }
  if (
    Object.prototype.hasOwnProperty.call(value, "reasoningTokens")
    && (
      typeof value.reasoningTokens !== "number"
      || !Number.isFinite(value.reasoningTokens)
      || value.reasoningTokens < 0
    )
  ) return null;
  return {
    inputTokens: value.inputTokens,
    outputTokens: value.outputTokens,
    cacheReadTokens: value.cacheReadTokens,
    cacheWriteTokens: value.cacheWriteTokens,
    totalTokens: value.totalTokens,
    ...(typeof value.reasoningTokens === "number" && Number.isFinite(value.reasoningTokens)
      ? { reasoningTokens: value.reasoningTokens }
      : {})
  };
}

function combineSdkUsage(first, second) {
  if (!first) return second ?? null;
  if (!second) return first;
  const usage = {
    inputTokens: first.inputTokens + second.inputTokens,
    outputTokens: first.outputTokens + second.outputTokens,
    cacheReadTokens: first.cacheReadTokens + second.cacheReadTokens,
    cacheWriteTokens: first.cacheWriteTokens + second.cacheWriteTokens,
    totalTokens: first.totalTokens + second.totalTokens
  };
  if (typeof first.reasoningTokens === "number" || typeof second.reasoningTokens === "number") {
    usage.reasoningTokens = (first.reasoningTokens ?? 0) + (second.reasoningTokens ?? 0);
  }
  return usage;
}

export {
  acknowledgePendingAgentOutput,
  adoptPendingInputContext,
  assertNoRetiredToolResults,
  assertPendingInputContext,
  attachPendingAgentRun,
  attachPendingAgentSubscriber,
  bindPendingAgentRunAbort,
  cancelActiveRunAndEvictAgent,
  cancelAgentRequest,
  consumePendingAgentRun,
  createPendingAgentRun,
  detachPendingAgentSubscriber,
  expirePendingAgentRun,
  failPendingAgentRun,
  markSteeringTurnsDelivered,
  normalizeSdkEvent,
  normalizeSdkUsage,
  openAgentRequestLifecycle,
  parkPendingToolCall,
  pendingAgentContextState,
  pendingAgentOutputAcknowledgement,
  pendingAuthoritativeContextState,
  pendingExternalCallIds,
  pendingProvisionalContextState,
  pendingToolState,
  recordPendingToolCallStatus,
  requirePendingAgentRunForToolResults,
  resolvePendingToolResults,
  runtimeSnapshot,
  settlePendingRunAttachment,
  startNativeSteering,
  supersedingToolResults,
  syntheticPendingToolResults,
  traceSdkPayload,
  truncatePendingContext,
  waitForPendingAgentEvent,
};
