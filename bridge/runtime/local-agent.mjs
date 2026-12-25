import crypto from "node:crypto";
import { setTimeout as sleep } from "node:timers/promises";
import { agentCacheKey, agentContextIncrementalPrompt, agentContextReplayCause, agentContextStrictlyExtends, agentContextSuffixPrompt, agentProvisionalReplayCause, evictAgent, evictCachedAgent, getAgent, hasIndependentIncrementalPrompt, isTranscriptPrefix, pendingContextRetry, sdkModelSelection, systemPromptFingerprint, systemPromptReplayCause, transcriptDivergenceDetail, transcriptSuffixCheckpoint, writePersistedAgentState } from "./agent-state.mjs";
import { ABORTED_TOOL_RESULT_MESSAGE, RECOVERY_PROMPT_SUFFIX, maxRunRetries } from "./bootstrap.mjs";
import { clientToolMetadata, normalizeJsonValue } from "./client-tools.mjs";
import { HttpError, cancelledAgentRequestError, isAuthenticationSDKError, isRetryableSDKRunError } from "./errors.mjs";
import { pendingDiagnosticClock, retryDelayMs } from "./helpers.mjs";
import { acknowledgePendingAgentOutput, adoptPendingInputContext, assertNoRetiredToolResults, assertPendingInputContext, attachPendingAgentRun, attachPendingAgentSubscriber, cancelActiveRunAndEvictAgent, consumePendingAgentRun, createPendingAgentRun, detachPendingAgentSubscriber, expirePendingAgentRun, failPendingAgentRun, markSteeringTurnsDelivered, parkPendingToolCall, pendingAgentContextState, pendingAgentOutputAcknowledgement, pendingAuthoritativeContextState, pendingExternalCallIds, pendingProvisionalContextState, pendingToolState, requirePendingAgentRunForToolResults, resolvePendingToolResults, settlePendingRunAttachment, startNativeSteering, supersedingToolResults, syntheticPendingToolResults, truncatePendingContext, waitForPendingAgentEvent } from "./pending-run.mjs";
import { actorIsIdle, actorOwnsPendingRun, dropActor, sessionActor, withSessionActorTransition } from "./session-actor.mjs";
import { forceNextRunAgentKeys, sessionActors } from "./state.mjs";
import { isRecord, stableJson } from "./tool-schema.mjs";
import { logToolArgsTrace, logTrajectory, logTrajectoryInputsAccepted, logTrajectoryObservationError, pendingRunIdentity, trajectoryCheckpointHash, trajectoryInputIdFor, trajectorySessionState } from "./trajectory.mjs";

async function runLocalAgentUnlocked(input, onEvent, signal, onProgress, options = {}) {
  for (let attempt = 0; ; attempt += 1) {
    let emittedEvent = false;
    const emit = onEvent
      ? (event) => {
          emittedEvent = true;
          return onEvent(event);
        }
      : undefined;

    try {
      signal?.throwIfAborted();
      return await runLocalAgentBody(input, emit, signal, onProgress, options);
    } catch (error) {
      signal?.throwIfAborted();
      const shouldRetry =
        attempt < maxRunRetries &&
        !emittedEvent &&
        input.resumeToolResults.length === 0 &&
        !input.supersedePendingRun &&
        !isAuthenticationSDKError(error) &&
        isRetryableSDKRunError(error);
      if (!shouldRetry) throw error;
      input.fullReplayCause = "retryable_sdk_error";
      await evictCachedAgent(input);
      console.warn(`Retrying Cursor SDK run after retryable upstream error (${attempt + 1}/${maxRunRetries}).`);
      await sleep(retryDelayMs(attempt), undefined, { signal });
    }
  }
}

async function runLocalAgentBody(input, onEvent, signal, onProgress, options = {}) {
  signal?.throwIfAborted();
  const cacheKey = agentCacheKey(input);
  const actor = sessionActor(cacheKey);
  const admission = await withSessionActorTransition(actor, async () => {
    signal?.throwIfAborted();
    let existing = actor.activeRun;
    if (!input.supersedePendingRun) assertNoRetiredToolResults(cacheKey, input.resumeToolResults);
    if (existing?.leaseExpiresAt && existing.leaseExpiresAt <= Date.now()) {
      await expirePendingAgentRun(existing);
      if (!input.supersedePendingRun) assertNoRetiredToolResults(cacheKey, input.resumeToolResults);
      existing = null;
    }
    if (!input.supersedePendingRun) {
      try {
        requirePendingAgentRunForToolResults(existing, input.resumeToolResults);
      } catch (error) {
        console.warn(JSON.stringify({
          event: "sdk_tool_results_unmatched",
          requestId: input.requestId,
          cacheKey,
          sessionKey: input.sessionKey,
          model: sdkModelSelection(input.model),
          ...pendingRunIdentity(existing),
          resumeToolResultsCount: input.resumeToolResults.length
        }));
        throw error;
      }
    }
    if (
      existing
      && input.resumeToolResults.length === 0
      && !input.supersedePendingRun
      && !systemPromptReplayCause(existing, input)
      && pendingContextRetry(existing, input.agentContext)
    ) {
      return {
        response: continuePendingAgentRun(existing, input, null, onEvent, signal, onProgress, {
          suppressUntilDelivery: actor.inbox.length > 0
        })
      };
    }
    if (input.internalToolCorrection) {
      if (existing && systemPromptReplayCause(existing, input)) {
        throw new HttpError("An internal tool correction cannot change systemPrompt.", 409, "cursor_sdk_agent_context_conflict");
      }
      if (!existing || input.resumeToolResults.length === 0) {
        throw new HttpError(
          "An internal tool correction requires the exposed pending tool batch.",
          409,
          "cursor_sdk_tool_correction_unmatched"
        );
      }
      return {
        response: continuePendingAgentRun(
          existing,
          input,
          input.resumeToolResults,
          onEvent,
          signal,
          onProgress,
          { internalToolCorrection: true }
        )
      };
    }
    const pendingReplayCause = existing
      ? systemPromptReplayCause(existing, input)
        ?? agentContextReplayCause(pendingAuthoritativeContextState(existing), input.agentContext)
        ?? (input.resumeToolResults.length === 0
          && !(input.supersedePendingRun && input.supersedingTurnAborted === true)
          ? agentProvisionalReplayCause(
              pendingAuthoritativeContextState(existing),
              pendingProvisionalContextState(existing),
              input.agentContext
            )
          : null)
      : null;
    if (existing && pendingReplayCause) {
      input.fullReplayDetail = transcriptDivergenceDetail(pendingReplayCause, {
        transcriptItemHashes: existing.authoritativeTranscriptItemHashes,
        provisionalTranscriptItemHashes: pendingProvisionalContextState(existing).transcriptItemHashes,
        contextSnapshot: actor.agentEntry?.contextSnapshot
      }, input);
      if (existing.emitted.size > 0) {
        if (input.supersedePendingRun) {
          const supersede = supersedingToolResults(existing, input);
          if (!supersede.results) {
            throw new HttpError(
              "Cursor SDK agent is waiting for the previous tool result.",
              409,
              "cursor_sdk_tool_result_pending"
            );
          }
          const hasSyntheticResult = supersede.results.some((result) => (
            result.isError === true && result.output === ABORTED_TOOL_RESULT_MESSAGE
          ));
          if (hasSyntheticResult && input.supersedingTurnAborted !== true) {
            throw new HttpError(
              "A divergent Responses replay must settle every exposed tool call or explicitly abort the turn.",
              409,
              "cursor_sdk_tool_result_batch_mismatch"
            );
          }
          resolvePendingToolResults(existing, supersede.results);
        } else if (input.resumeToolResults.length > 0) {
          resolvePendingToolResults(existing, input.resumeToolResults);
        } else {
          throw new HttpError(
            "Cursor SDK agent is waiting for the previous tool result.",
            409,
            "cursor_sdk_tool_result_pending"
          );
        }
      }
      try {
        logTrajectory("trajectory_context_replacement", {
          sessionKey: input.trajectorySessionId ?? existing.trajectorySessionId,
          sdkSessionKey: input.sessionKey,
          ingressRequestId: input.ingressRequestId ?? input.requestId,
          requestId: input.requestId,
          previousRequestId: existing.lastRequestId,
          executionId: existing.executionId,
          agentId: existing.agentId,
          runId: existing.run?.id,
          replayCause: pendingReplayCause,
          resumeToolResultsCount: input.resumeToolResults.length,
          supersedePendingRun: input.supersedePendingRun === true,
          ...input.fullReplayDetail
        });
      } catch {
        logTrajectoryObservationError("context_replacement", "trace_context_replacement_failed");
      }
      await cancelActiveRunAndEvictAgent(existing, {
        source: "agent_context_replaced",
        error: cancelledAgentRequestError()
      });
      input.fullReplayCause = pendingReplayCause;
      input.resumeToolResults = [];
      input.supersedePendingRun = false;
      input.supersedingTurnAborted = false;
      input.supersededToolCallIds = [];
      input.fullReplay = true;
      existing = null;
    }
    if (existing) {
      if (input.supersedePendingRun) {
        const turn = steeringTurnFromInput(actor, input);
        const knownTurn = actor.steeringTurns.get(turn.identity);
        if (knownTurn) {
          return {
            response: continuePendingAgentRun(existing, input, null, onEvent, signal, onProgress, {
              suppressUntilDelivery: ["queued", "native_pending"].includes(knownTurn.state)
            })
          };
        }
        const supersede = supersedingToolResults(existing, input);
        // Keep retry identity stable after the submitted prefix has been acknowledged.
        Object.assign(turn, supersedingPrompt(input, existing));
        depositSteeringTurn(actor, turn);
        startNativeSteering(existing);
        if (supersede.mismatched && supersede.pendingCallIds.length > 0) {
          console.warn(JSON.stringify({
            event: "sdk_superseding_turn_recovered_mismatched_pending",
            cacheKey,
            sessionKey: input.sessionKey,
            declaredCallIds: input.supersededToolCallIds,
            pendingCallIds: supersede.pendingCallIds,
            suppliedResultCallIds: input.resumeToolResults.map((result) => result.callId),
            pendingAgeMs: Date.now() - existing.createdAt
          }));
        }
        console.info(JSON.stringify({
          event: "sdk_steering_turn_deposited",
          cacheKey,
          sessionKey: input.sessionKey,
          delivery: "annotate",
          inboxSize: actor.inbox.length,
          suppliedToolResultCount: input.resumeToolResults.length,
          syntheticToolResultCount: (supersede.results ?? [])
            .filter((result) => result.isError && result.output === ABORTED_TOOL_RESULT_MESSAGE).length,
          pendingAgeMs: Date.now() - existing.createdAt
        }));
        return {
          response: continuePendingAgentRun(existing, input, supersede.results, onEvent, signal, onProgress, {
            suppressUntilDelivery: supersede.results === null
          })
        };
      }
      if (input.resumeToolResults.length === 0) {
        const extendsPendingContext = input.agentContext
          ? agentContextStrictlyExtends(pendingAuthoritativeContextState(existing), input.agentContext)
          : hasIndependentIncrementalPrompt(input);
        if (extendsPendingContext) {
          const actualCallIds = pendingExternalCallIds(existing);
          const queuedCheckpoint = actor.inbox.at(-1)?.agentContext;
          const recoverySuffix = agentContextSuffixPrompt(
            input,
            queuedCheckpoint && input.agentContext
                && queuedCheckpoint.bootstrapFingerprint === input.agentContext.bootstrapFingerprint
                && isTranscriptPrefix(queuedCheckpoint.transcriptItemHashes, input.agentContext.transcriptItemHashes)
              ? queuedCheckpoint.transcriptItemHashes
              : transcriptSuffixCheckpoint(
                  pendingAuthoritativeContextState(existing),
                  pendingProvisionalContextState(existing),
                  input.agentContext
                )
          );
          const recoveryInput = {
            ...input,
            incrementalPrompt: recoverySuffix?.prompt ?? input.incrementalPrompt,
            incrementalImages: recoverySuffix?.images ?? input.incrementalImages,
            supersededToolCallIds: actualCallIds,
            supersedingTurnAborted: false
          };
          const turn = steeringTurnFromInput(actor, recoveryInput);
          const knownTurn = actor.steeringTurns.get(turn.identity);
          if (knownTurn) {
            return {
              response: continuePendingAgentRun(existing, input, null, onEvent, signal, onProgress, {
                suppressUntilDelivery: ["queued", "native_pending"].includes(knownTurn.state)
              })
            };
          }
          depositSteeringTurn(actor, turn);
          startNativeSteering(existing);
          const results = syntheticPendingToolResults(existing);
          console.warn(JSON.stringify({
            event: "sdk_dead_turn_recovered",
            cacheKey,
            sessionKey: input.sessionKey,
            pendingCallIds: actualCallIds,
            syntheticToolResultCount: results?.length ?? 0,
            pendingAgeMs: Date.now() - existing.createdAt
          }));
          return {
            response: continuePendingAgentRun(existing, input, results, onEvent, signal, onProgress, {
              suppressUntilDelivery: results === null
            })
          };
        }
        if (input.agentContext) {
          throw new HttpError(
            "Responses transcript does not contain a new item for the active Cursor Agent.",
            409,
            "cursor_sdk_transcript_not_extended"
          );
        }
        if (!input.fullReplay) {
          console.warn(JSON.stringify({
            event: "sdk_pending_run_without_tool_result",
            requestId: input.requestId,
            cacheKey,
            sessionKey: input.sessionKey,
            model: sdkModelSelection(input.model),
            ...pendingRunIdentity(existing),
            promptChars: input.prompt.length,
            incrementalPromptChars: input.incrementalPrompt.length,
            pendingAgeMs: Date.now() - existing.createdAt,
            pendingToolCallIds: [...existing.emitted]
              .map((key) => existing.parked.get(key)?.callId)
              .filter(Boolean)
          }));
          throw new HttpError("Cursor SDK agent is waiting for the previous tool result.", 409, "cursor_sdk_tool_result_pending");
        }
        console.warn(JSON.stringify({
          event: "sdk_pending_run_settled_for_full_replay",
          requestId: input.requestId,
          cacheKey,
          sessionKey: input.sessionKey,
          model: sdkModelSelection(input.model),
          ...pendingRunIdentity(existing),
          replayCause: "missing_incremental_prompt",
          pendingAgeMs: Date.now() - existing.createdAt
        }));
        await cancelActiveRunAndEvictAgent(existing, {
          source: "full_replay_fallback",
          error: cancelledAgentRequestError()
        });
        input.fullReplayCause = "missing_incremental_prompt";
      } else {
        console.info(JSON.stringify({
          event: "sdk_tool_results_matched",
          requestId: input.requestId,
          cacheKey,
          sessionKey: input.sessionKey,
          model: sdkModelSelection(input.model),
          ...pendingRunIdentity(existing),
          resumeToolResultsCount: input.resumeToolResults.length,
          pendingAgeMs: Date.now() - existing.createdAt
        }));
        return {
          response: continuePendingAgentRun(existing, input, input.resumeToolResults, onEvent, signal, onProgress)
        };
      }
    }

    if (input.supersedePendingRun) {
      console.info(JSON.stringify({
        event: "sdk_superseding_turn_without_pending_run",
        cacheKey,
        sessionKey: input.sessionKey,
        resumeToolResultsCount: input.resumeToolResults.length
      }));
      input.supersedePendingRun = false;
      input.supersedingTurnAborted = false;
      input.supersededToolCallIds = [];
      input.resumeToolResults = [];
    }
    let agentEntry = await getAgent(input, signal, actor);
    if (agentEntry.cached && !input.agentContext && !hasIndependentIncrementalPrompt(input)) {
      input.fullReplayCause ??= "missing_incremental_prompt";
      await evictAgent(agentEntry.cacheKey, agentEntry.agent, { keepActor: true });
      agentEntry = await getAgent(input, signal, actor);
    }
    return { response: startPendingAgentRun(input, agentEntry, onEvent, signal, onProgress) };
  }).catch((error) => {
    if (sessionActors.get(cacheKey) === actor && actorIsIdle(actor)) dropActor(cacheKey);
    throw error;
  });
  const output = await admission.response;
  if (options.deferTerminalAck !== true) {
    acknowledgePendingAgentOutput(output);
    await pendingAgentOutputAcknowledgement(output);
  }
  return output;
}

async function continuePendingAgentRun(existing, input, results, onEvent, signal, onProgress, options = {}) {
  signal?.throwIfAborted();
  if (results) {
    const correctionCheckpoint = options.internalToolCorrection
      ? existing.delivery?.preToolCallCheckpointLength
      : undefined;
    if (
      options.internalToolCorrection
      && (
        existing.delivery?.type !== "tool_call"
        || (
          Array.isArray(existing.transcriptItemHashes)
          && !Number.isSafeInteger(correctionCheckpoint)
        )
      )
    ) {
      throw new HttpError(
        "The pending Cursor SDK delivery is not an internal tool correction batch.",
        409,
        "cursor_sdk_tool_correction_unmatched"
      );
    }
    if (!options.internalToolCorrection) assertPendingInputContext(existing, input.agentContext);
    resolvePendingToolResults(existing, results, {
      annotationTurns: queuedAnnotationTurns(existing.actor)
    });
    if (options.internalToolCorrection) {
      if (Number.isSafeInteger(correctionCheckpoint)) {
        truncatePendingContext(existing, correctionCheckpoint);
      }
    } else {
      if (existing.actor.inbox.some((turn) => turn.state === "native_pending")) {
        existing.steeringInputContext = input.agentContext;
        existing.steeringInputCheckpoint = existing.transcriptItemHashes ? [...existing.transcriptItemHashes] : undefined;
      } else {
        adoptPendingInputContext(existing, input.agentContext, input);
        existing.steeringInputContext = undefined;
        existing.steeringInputCheckpoint = undefined;
      }
    }
  }
  const subscriber = attachPendingAgentSubscriber(existing, {
    requestId: input.requestId,
    eventSink: !results && options.suppressUntilDelivery ? null : onEvent,
    deferredEventSink: !results && options.suppressUntilDelivery ? onEvent : undefined,
    progressSink: onProgress,
    signal
  });
  logTrajectory("trajectory_context_decision", {
    sessionKey: input.trajectorySessionId ?? existing.trajectorySessionId,
    sdkSessionKey: input.sessionKey,
    ingressRequestId: input.ingressRequestId ?? input.requestId,
    requestId: input.requestId,
    executionId: existing.executionId,
    agentId: existing.agentId,
    ...(existing.run?.id ? { runId: existing.run.id } : {}),
    decision: input.supersedePendingRun ? "steer_run" : "continue_run",
    checkpointHash: trajectoryCheckpointHash(existing),
    contextItemCount: existing.transcriptItemHashes?.length ?? 0,
    model: sdkModelSelection(input.model)
  });
  logTrajectory("trajectory_execution_attached", {
    sessionKey: input.trajectorySessionId ?? existing.trajectorySessionId,
    sdkSessionKey: input.sessionKey,
    ingressRequestId: input.ingressRequestId ?? input.requestId,
    requestId: input.requestId,
    executionId: existing.executionId,
    agentId: existing.agentId,
    ...(existing.run?.id ? { runId: existing.run.id } : {}),
    attachmentKind: results ? "continuation" : "reattach"
  });
  let output;
  try {
    output = await waitForPendingAgentEvent(existing, subscriber);
  } finally {
    detachPendingAgentSubscriber(subscriber);
  }
  if (output.status === "tool_call" || existing.actor.inbox.length === 0) return output;
  signal?.throwIfAborted();
  // Keep acknowledgement and replacement pending creation synchronous so no
  // concurrent request can observe an idle actor and send on the same Agent.
  acknowledgePendingAgentOutput(output);
  return startSteeringInboxRun(existing, input, onEvent, signal, onProgress, output.usage ?? null);
}

async function startPendingAgentRun(
  input,
  agentEntry,
  onEvent,
  signal,
  onProgress,
  carriedUsage = null,
  deliveringTurns = []
) {
  const cacheKey = agentEntry.cacheKey;
  const actor = sessionActor(cacheKey);
  const trajectoryState = trajectorySessionState(input.trajectorySessionId ?? input.sessionKey);
  const executionId = `execution_${crypto.randomUUID().replaceAll("-", "")}`;
  if (!trajectoryState.lastAgentId) {
    logTrajectory("trajectory_agent_transition", {
      sessionKey: input.trajectorySessionId ?? input.sessionKey,
      sdkSessionKey: input.sessionKey,
      ingressRequestId: input.ingressRequestId ?? input.requestId,
      requestId: input.requestId,
      toAgentId: agentEntry.agent.agentId,
      transitionKind: agentEntry.resumed ? "resumed" : "created",
      transitionCause: agentEntry.resumed ? "persisted_agent" : input.fullReplayCause ?? "session_start",
      model: sdkModelSelection(input.model)
    });
  } else if (trajectoryState.lastAgentId !== agentEntry.agent.agentId) {
    logTrajectory("trajectory_agent_transition", {
      sessionKey: input.trajectorySessionId ?? input.sessionKey,
      sdkSessionKey: input.sessionKey,
      ingressRequestId: input.ingressRequestId ?? input.requestId,
      requestId: input.requestId,
      fromAgentId: trajectoryState.lastAgentId,
      toAgentId: agentEntry.agent.agentId,
      transitionKind: "replaced",
      transitionCause: input.fullReplayCause ?? "agent_replaced",
      model: sdkModelSelection(input.model)
    });
  }
  trajectoryState.lastAgentId = agentEntry.agent.agentId;
  const contextPrompt = deliveringTurns.length > 0 && input.agentContext
    ? { prompt: input.incrementalPrompt, images: input.incrementalImages }
    : agentContextIncrementalPrompt(input, agentEntry);
  const pending = createPendingAgentRun(
    cacheKey,
    agentEntry,
    input.requestId,
    input.sessionKey,
    input.agentContext,
    {
      executionId,
      ingressRequestId: input.ingressRequestId ?? input.requestId,
      trajectorySessionId: input.trajectorySessionId ?? input.sessionKey,
      trajectoryInputs: input.trajectoryInputs ?? []
    }
  );
  pending.model = input.model;
  pending.emitReasoning = input.emitReasoning === true;
  pending.carriedUsage = carriedUsage;
  const subscriber = attachPendingAgentSubscriber(pending, {
    requestId: input.requestId,
    eventSink: onEvent,
    progressSink: onProgress,
    signal
  });
  const useIncrementalPrompt = agentEntry.cached
    && (contextPrompt !== undefined || (!input.agentContext && hasIndependentIncrementalPrompt(input)));
  const promptSource = useIncrementalPrompt
    ? agentEntry.resumed
      ? "resumed-incremental"
      : "cached-incremental"
    : "created-full";
  const recoverySuffixApplied = promptSource === "created-full" && input.hasIncrementalPrompt === true;
  const prompt = recoverySuffixApplied
    ? `${input.prompt}\n\n${RECOVERY_PROMPT_SUFFIX}`
    : useIncrementalPrompt
      ? input.incrementalPrompt
      : input.prompt;
  const selectedPrompt = useIncrementalPrompt && contextPrompt !== undefined
    ? contextPrompt.prompt
    : prompt;
  const selectedImages = useIncrementalPrompt
    ? contextPrompt?.images ?? input.incrementalImages
    : input.images;
  const force = forceNextRunAgentKeys.delete(cacheKey);

  try {
    signal?.throwIfAborted();
    await writePersistedAgentState(cacheKey, {
      sdkAgentId: agentEntry.agent.agentId,
      model: input.model,
      dirty: true,
      ...pendingAgentContextState(pending)
    });
    console.info(JSON.stringify({
      event: "sdk_prompt_selected",
      requestId: input.requestId,
      sessionKey: input.sessionKey,
      agentId: agentEntry.agent.agentId,
      agentCacheHit: agentEntry.cacheHit === true,
      agentResumed: agentEntry.resumed === true,
      sentPromptChars: selectedPrompt.length,
      promptSource,
      replayCause: promptSource === "created-full"
        ? agentEntry.replayCause
          ?? input.fullReplayCause
          ?? (hasIndependentIncrementalPrompt(input) ? "agent_unavailable" : "first_turn")
        : null,
      recoverySuffixApplied
    }));
    const replayCause = promptSource === "created-full"
      ? agentEntry.replayCause
        ?? input.fullReplayCause
        ?? (hasIndependentIncrementalPrompt(input) ? "agent_unavailable" : "first_turn")
      : null;
    const replayDetail = [agentEntry.replayDetail, input.fullReplayDetail]
      .find((detail) => detail && detail.cause === replayCause) ?? null;
    const checkpointHash = trajectoryCheckpointHash(pending);
    logTrajectory("trajectory_context_decision", {
      sessionKey: pending.trajectorySessionId,
      sdkSessionKey: pending.sessionKey,
      ingressRequestId: pending.ingressRequestId,
      requestId: pending.requestId,
      executionId: pending.executionId,
      agentId: pending.agentId,
      decision: promptSource === "created-full" ? "start_full" : "send_incremental",
      decisionCause: replayCause,
      checkpointHash,
      contextItemCount: pending.transcriptItemHashes?.length ?? 0,
      sentPromptChars: selectedPrompt.length,
      model: sdkModelSelection(input.model)
    });
    if (promptSource === "created-full" && replayCause !== "first_turn") {
      logTrajectory("trajectory_replay", {
        sessionKey: pending.trajectorySessionId,
        sdkSessionKey: pending.sessionKey,
        ingressRequestId: pending.ingressRequestId,
        requestId: pending.requestId,
        executionId: pending.executionId,
        agentId: pending.agentId,
        replayKind: "sdk_context",
        replayCause,
        divergenceKind: replayDetail?.divergenceKind,
        divergedItemIndex: replayDetail?.divergedItemIndex,
        knownTranscriptItemCount: replayDetail?.knownTranscriptItemCount,
        clientTranscriptItemCount: replayDetail?.clientTranscriptItemCount,
        divergedItemPreview: replayDetail?.divergedItemPreview,
        knownItemPreview: replayDetail?.knownItemPreview,
        divergedCharOffset: replayDetail?.divergedCharOffset,
        knownItemHash: replayDetail?.knownItemHash,
        clientItemHash: replayDetail?.clientItemHash,
        knownRequestId: replayDetail?.knownRequestId,
        checkpointHash,
        contextItemCount: pending.transcriptItemHashes?.length ?? 0
      });
    }
    logTrajectory("trajectory_execution_started", {
      sessionKey: pending.trajectorySessionId,
      sdkSessionKey: pending.sessionKey,
      ingressRequestId: pending.ingressRequestId,
      requestId: pending.requestId,
      executionId: pending.executionId,
      agentId: pending.agentId,
      inputIds: pending.trajectoryInputs.map((entry, index) => trajectoryInputIdFor(pending, entry, index)).filter(Boolean),
      checkpointHash,
      promptMode: promptSource === "created-full" ? "full" : "incremental",
      model: sdkModelSelection(input.model)
    });
    pending.executionStartedLogged = true;
    const run = await agentEntry.agent.send(selectedImages?.length ? { text: selectedPrompt, images: selectedImages } : selectedPrompt, {
      ...localAgentSendOptions(input, {
        force,
        pending,
        onDelta: (args) => handleCursorSdkDelta(pending, args)
      }),
      idempotencyKey: input.requestId
    });
    await attachPendingAgentRun(pending, run);
    logTrajectory("trajectory_execution_attached", {
      sessionKey: pending.trajectorySessionId,
      sdkSessionKey: pending.sessionKey,
      ingressRequestId: pending.ingressRequestId,
      requestId: pending.requestId,
      executionId: pending.executionId,
      agentId: pending.agentId,
      runId: run.id
    });
    logTrajectoryInputsAccepted(pending, [
      ...pending.trajectoryInputs,
      ...deliveringTurns.flatMap((turn) => turn.trajectoryInputs ?? [])
    ], "agent_send");
    const addedSemanticIds = [
      ...pending.trajectoryInputs,
      ...deliveringTurns.flatMap((turn) => turn.trajectoryInputs ?? [])
    ].map((entry, index) => trajectoryInputIdFor(pending, entry, index)).filter(Boolean);
    if (trajectoryState.lastCheckpointHash !== checkpointHash) {
      logTrajectory("trajectory_context_checkpoint", {
        sessionKey: pending.trajectorySessionId,
        sdkSessionKey: pending.sessionKey,
        ingressRequestId: pending.ingressRequestId,
        requestId: pending.requestId,
        executionId: pending.executionId,
        agentId: pending.agentId,
        runId: run.id,
        checkpointHash,
        ...(trajectoryState.lastCheckpointHash ? {
          previousCheckpointHash: trajectoryState.lastCheckpointHash
        } : {}),
        addedSemanticIds,
        totalItemCount: pending.transcriptItemHashes?.length ?? 0,
        checkpointState: "authoritative"
      });
      trajectoryState.lastCheckpointHash = checkpointHash;
    }
    markSteeringTurnsDelivered(pending.actor, deliveringTurns, "sent");
    pending.completionPromise = consumePendingAgentRun(pending, run);
    pending.completionPromise.catch(() => undefined);
    return await waitForPendingAgentEvent(pending, subscriber);
  } catch (error) {
    settlePendingRunAttachment(pending);
    if (signal?.reason?.code === "cursor_sdk_subscriber_disconnected") throw signal.reason;
    if (signal?.aborted || pending.cancelledByRequest) {
      await withSessionActorTransition(pending.actor, () => cancelActiveRunAndEvictAgent(pending, {
        source: "subscriber_abort",
        error: signal?.reason ?? pending.cancelledByRequest ?? error
      })).catch(() => undefined);
      throw signal?.reason ?? pending.cancelledByRequest ?? error;
    }
    if (error?.code === "cursor_sdk_subscriber_replaced") throw error;
    await failPendingAgentRun(pending, error, { cancelRun: true });
    throw error;
  } finally {
    settlePendingRunAttachment(pending);
    detachPendingAgentSubscriber(subscriber);
  }
}

async function handleCursorSdkDelta(pending, args) {
  const update = args?.update;
  if (!isRecord(update) || !["summary-started", "summary", "summary-completed"].includes(update.type)) {
    return;
  }
  const summary = update.type === "summary" && typeof update.summary === "string" ? update.summary : "";
  console.warn(JSON.stringify({
    event: "cursor_sdk_summary_update",
    ...pendingDiagnosticClock(pending),
    requestId: pending.requestId,
    sessionKey: pending.sessionKey,
    runId: pending.run?.id || pending.cacheKey,
    type: update.type,
    ...(summary ? {
      summaryChars: summary.length,
      summarySha256: crypto.createHash("sha256").update(summary).digest("hex")
    } : {})
  }));
  if (update.type !== "summary-started") return;
  await failPendingAgentRun(
    pending,
    new HttpError(
      "Cursor SDK compacted the conversation, so cursor2response can no longer preserve the full transcript.",
      413,
      "cursor_sdk_context_compacted"
    ),
    { cancelRun: true }
  );
}

function supersedingPrompt(input, pending) {
  const context = input.agentContext;
  const fallback = { prompt: input.incrementalPrompt, images: input.incrementalImages };
  if (!context || context.transcriptItemOffsets.length === 0) return fallback;
  const fullPrompt = input.prompt.slice(0, context.promptTextChars);
  const bootstrap = fullPrompt.slice(0, context.transcriptItemOffsets[0]);
  let suffix = input.incrementalPrompt;
  if (bootstrap && suffix.startsWith(bootstrap)) suffix = suffix.slice(bootstrap.length);
  else if (suffix.startsWith("INPUT:\n")) suffix = suffix.slice("INPUT:\n".length);
  const offset = fullPrompt.length - suffix.length;
  const firstItem = context.transcriptItemOffsets.indexOf(offset);
  if (firstItem < 0 || !fullPrompt.endsWith(suffix)) return fallback;
  const queued = pending.actor.inbox.at(-1)?.agentContext;
  const accepted = queued?.bootstrapFingerprint === context.bootstrapFingerprint
    && isTranscriptPrefix(queued.transcriptItemHashes, context.transcriptItemHashes)
    ? queued.transcriptItemHashes
    : pending.authoritativeTranscriptItemHashes;
  const firstMissing = Array.isArray(accepted) && isTranscriptPrefix(accepted, context.transcriptItemHashes)
    ? Math.max(firstItem, accepted.length)
    : firstItem;
  return agentContextSuffixPrompt(input, context.transcriptItemHashes.slice(0, firstMissing));
}

function steeringTurnFromInput(actor, input) {
  if (!input.incrementalPrompt) {
    throw new HttpError(
      "A superseding Responses turn requires a new user prompt.",
      400,
      "cursor_sdk_superseding_turn_missing_prompt"
    );
  }
  const identity = crypto
    .createHash("sha256")
    .update(stableJson({
      cacheKey: actor.cacheKey,
      supersededToolCallIds: input.supersededToolCallIds,
      prompt: input.incrementalPrompt,
      images: input.incrementalImages
    }))
    .digest("hex");
  return {
    identity,
    prompt: input.incrementalPrompt,
    images: input.incrementalImages,
    systemPrompt: input.systemPrompt,
    agentContext: input.agentContext,
    model: input.model,
    workingDirectory: input.workingDirectory,
    clientTools: input.clientTools,
    trajectoryInputs: steeringTrajectoryInputs(actor.activeRun, input.trajectoryInputs ?? []),
    supersedingTurnAborted: input.supersedingTurnAborted === true,
    state: "queued",
    createdAt: Date.now()
  };
}

function depositSteeringTurn(actor, turn) {
  turn.provisionalCheckpoint = actor.activeRun?.transcriptItemHashes
    ? [...actor.activeRun.transcriptItemHashes] : undefined;
  actor.inbox.push(turn);
  actor.steeringTurns.set(turn.identity, turn);
  actor.touchedAt = Date.now();
}

function steeringTrajectoryInputs(pending, inputs) {
  try {
    const delivered = pending.steeringTrajectoryUserHashes
      ?? (pending.trajectoryInputs ?? []).filter((entry) => entry.source === "user").map((entry) => entry.contentSha256);
    const accepted = delivered.concat(pending.actor.inbox.flatMap((turn) => turn.trajectoryInputs
      .filter((entry) => entry.source === "user").map((entry) => entry.contentSha256)));
    const users = inputs.filter((entry) => entry.source === "user");
    if (!accepted.every((hash, index) => hash && users[index]?.contentSha256 === hash)) return inputs;
    let userIndex = 0;
    return inputs.filter((entry) => entry.source !== "user" || userIndex++ >= accepted.length);
  } catch {
    logTrajectoryObservationError("steering_inputs", "trace_input_projection_failed");
    return inputs;
  }
}

function queuedAnnotationTurns(actor) {
  const firstPending = actor.inbox.findIndex((turn) => turn.state === "native_pending");
  return (firstPending < 0 ? actor.inbox : actor.inbox.slice(0, firstPending))
    .filter((turn) => turn.state === "queued");
}

function queuedSteeringTurns(actor) {
  return actor.inbox.filter((turn) => turn.state === "queued");
}

function mergedSteeringPrompt(turns) {
  return turns.map((turn) => turn.prompt).join("\n\n");
}

function startSteeringInboxRun(existing, input, onEvent, signal, onProgress, carriedUsage) {
  const turns = queuedSteeringTurns(existing.actor);
  if (turns.length === 0) {
    throw new HttpError("No steering turn is available for delivery.", 409, "cursor_sdk_steering_inbox_empty");
  }
  const latest = turns.at(-1);
  const followUpInput = {
    ...input,
    systemPrompt: latest.systemPrompt,
    agentContext: existing.steeringInputContext ?? latest.agentContext ?? input.agentContext,
    model: latest.model,
    workingDirectory: latest.workingDirectory,
    clientTools: latest.clientTools,
    trajectoryInputs: turns.flatMap((turn) => turn.trajectoryInputs ?? []),
    incrementalPrompt: mergedSteeringPrompt(turns),
    incrementalImages: turns.flatMap((turn) => turn.images ?? []),
    hasIncrementalPrompt: true,
    resumeToolResults: [],
    supersedePendingRun: false,
    supersedingTurnAborted: false,
    supersededToolCallIds: [],
    fullReplay: false
  };
  return startPendingAgentRun(
    followUpInput,
    {
      agent: existing.agent,
      cacheKey: existing.cacheKey,
      cached: true,
      cacheHit: true,
      resumed: false,
      model: followUpInput.model,
      systemPromptFingerprint: existing.systemPromptFingerprint,
      bootstrapFingerprint: existing.bootstrapFingerprint,
      transcriptItemHashes: existing.authoritativeTranscriptItemHashes,
      provisionalTranscriptItemHashes: existing.transcriptItemHashes
    },
    onEvent,
    signal,
    onProgress,
    carriedUsage,
    turns
  );
}

function localAgentSendOptions(input, optionsInput = {}) {
  const options = {
    model: sdkModelSelection(input.model),
    mode: "agent"
  };
  if (typeof optionsInput.onDelta === "function") options.onDelta = optionsInput.onDelta;
  const local = {};
  if (optionsInput.force === true) {
    local.force = true;
  }
  if (input.clientTools.length > 0) {
    local.customTools = clientForwardingCustomTools(input.clientTools, optionsInput.pending);
  }
  if (Object.keys(local).length > 0) options.local = local;
  return options;
}

function clientForwardingCustomTools(clientTools = [], pending) {
  return Object.fromEntries(clientTools.flatMap((tool) => {
    const name = typeof tool?.name === "string" ? tool.name.trim() : "";
    if (!name) return [];
    const inputSchema = isRecord(tool.parameters)
      ? normalizeJsonValue(tool.parameters)
      : { type: "object", properties: {} };
    return [[name, {
      ...(typeof tool.description === "string" && tool.description ? { description: tool.description } : {}),
      inputSchema,
      ...clientToolMetadata(tool),
      execute: async (args, context) => {
        if (!pending || !actorOwnsPendingRun(pending)) {
          throw new Error(`No pending outer client session for forwarded tool call ${name}.`);
        }
        const toolCall = {
          type: name,
          args: isRecord(args) && !Array.isArray(args) ? args : {}
        };
        const callId = typeof context?.toolCallId === "string" ? context.toolCallId : undefined;
        const comparedTo = callId ? pending.streamToolArgsByCallId.get(callId) : undefined;
        const callbackCount = callId ? (pending.callbackToolCallCounts.get(callId) || 0) + 1 : 1;
        if (callId) pending.callbackToolCallCounts.set(callId, callbackCount);
        console.info(JSON.stringify({
          event: "sdk_tool_callback_enter",
          ...pendingDiagnosticClock(pending),
          requestId: pending.requestId,
          sessionKey: pending.sessionKey,
          runId: pending.run?.id || pending.cacheKey,
          callId,
          toolName: name,
          callbackCount,
          streamCount: callId ? pending.streamToolCallCounts.get(callId) || 0 : 0,
          state: pendingToolState(pending)
        }));
        const callbackTrace = logToolArgsTrace({
          pending,
          runId: pending.run?.id || pending.cacheKey,
          phase: "custom_callback",
          callId,
          toolName: name,
          args: toolCall.args,
          comparedTo
        });
        if (callId) pending.callbackToolArgsByCallId.set(callId, callbackTrace);
        try {
          const result = await parkPendingToolCall(pending, { callId, toolCall });
          console.info(JSON.stringify({
            event: "sdk_tool_callback_parked",
            ...pendingDiagnosticClock(pending),
            requestId: pending.requestId,
            sessionKey: pending.sessionKey,
            runId: pending.run?.id || pending.cacheKey,
            callId,
            toolName: name,
            callbackCount,
            state: pendingToolState(pending)
          }));
          return result;
        } catch (error) {
          console.warn(JSON.stringify({
            event: "sdk_tool_callback_rejected",
            ...pendingDiagnosticClock(pending),
            requestId: pending.requestId,
            sessionKey: pending.sessionKey,
            runId: pending.run?.id || pending.cacheKey,
            callId,
            toolName: name,
            callbackCount,
            error: {
              name: error?.name,
              code: error?.code,
              message: error?.message || String(error)
            },
            state: pendingToolState(pending)
          }));
          throw error;
        }
      }
    }]];
  }));
}

export {
  handleCursorSdkDelta,
  localAgentSendOptions,
  runLocalAgentBody,
  runLocalAgentUnlocked,
};
