import crypto from "node:crypto";
import { serviceInvocationId, traceChunkMaxChars, traceMaxTextChars, trajectoryMaxContentChars } from "./bootstrap.mjs";
import { diagnosticClock, stringifyToolResult } from "./helpers.mjs";
import { maxTrajectorySessionStates, tracedTrajectoryInputContentIds, trajectorySessionStates } from "./state.mjs";
import { stableJson } from "./tool-schema.mjs";

function truncateTraceText(value, maxChars = traceMaxTextChars) {
  const text = typeof value === "string" ? value : String(value ?? "");
  if (text.length <= maxChars) return text;
  const marker = `\n\n[... trace truncated: ${text.length - maxChars} chars omitted ...]\n\n`;
  const available = Math.max(0, maxChars - marker.length);
  const headChars = Math.ceil(available / 2);
  const tailChars = Math.floor(available / 2);
  return `${text.slice(0, headChars)}${marker}${text.slice(text.length - tailChars)}`;
}

function traceChunkRecords(input, maxChars = traceChunkMaxChars) {
  const text = typeof input.text === "string" ? input.text : String(input.text ?? "");
  const hash = typeof input.sha256 === "string"
    ? input.sha256
    : crypto.createHash("sha256").update(text).digest("hex");
  const chunks = [];
  for (let start = 0; start < text.length || (start === 0 && text.length === 0);) {
    let end = Math.min(text.length, start + Math.max(1, maxChars));
    if (end < text.length && /[\uD800-\uDBFF]/.test(text[end - 1]) && /[\uDC00-\uDFFF]/.test(text[end])) end -= 1;
    chunks.push(text.slice(start, end));
    if (end >= text.length) break;
    start = end;
  }
  return chunks.map((chunk, index) => ({
    event: input.event ?? "sdk_trace_input_chunk",
    requestId: input.requestId,
    sessionKey: input.sessionKey,
    reason: input.reason,
    field: input.field,
    ...(input.agentId ? { agentId: input.agentId } : {}),
    ...(input.runId ? { runId: input.runId } : {}),
    ...(input.callId ? { callId: input.callId } : {}),
    ...(input.toolName ? { toolName: input.toolName } : {}),
    ...(input.phase ? { phase: input.phase } : {}),
    sha256: hash,
    chunkIndex: index,
    chunkCount: chunks.length,
    totalChars: text.length,
    content: chunk
  }));
}

function writeTrajectoryRecord(record) {
  let serialized;
  try {
    serialized = JSON.stringify(record);
  } catch {
    serialized = JSON.stringify({
      event: "trajectory_observation_error",
      trajectorySchemaVersion: 1,
      eventId: crypto.randomUUID(),
      serviceInvocationId,
      scope: "record_serialization",
      errorCode: "trace_record_write_failed"
    });
  }
  console.info(serialized);
}

function logTrajectory(event, input) {
  writeTrajectoryRecord({
    event,
    trajectorySchemaVersion: 1,
    eventId: crypto.randomUUID(),
    serviceInvocationId,
    ...diagnosticClock(),
    ...input
  });
}

function trajectoryCheckpointHash(pending) {
  try {
    return crypto.createHash("sha256").update(stableJson({
      bootstrapFingerprint: pending.bootstrapFingerprint ?? null,
      transcriptItemHashes: pending.transcriptItemHashes ?? []
    })).digest("hex");
  } catch {
    logTrajectoryObservationError("checkpoint_hash", "trace_checkpoint_hash_failed");
    return undefined;
  }
}

function trajectoryInputIdFor(pending, input, index) {
  try {
    const occurrenceKey = input.source === "tool_result"
      ? `${input.callId || `anonymous:${index}`}\0${input.contentSha256}`
      : `${input.contextCheckpointHash ?? trajectoryCheckpointHash(pending)}\0${input.itemIndex ?? index}\0${input.contentSha256}`;
    return `input_${crypto.createHash("sha256")
      .update(`${pending.trajectorySessionId}\0${input.source}\0${occurrenceKey}`)
      .digest("hex")
      .slice(0, 32)}`;
  } catch {
    logTrajectoryObservationError("input_id", "trace_input_id_failed");
    return undefined;
  }
}

function logTrajectoryInputsAccepted(pending, inputs, acceptedBy) {
  try {
    const acceptedInCall = new Set();
    for (const [index, input] of (inputs ?? []).entries()) {
      if (!input?.contentSha256) continue;
      const content = typeof input.content === "string" ? input.content : stringifyToolResult(input.content);
      const inputId = trajectoryInputIdFor(pending, input, index);
      if (!inputId || acceptedInCall.has(inputId)) continue;
      acceptedInCall.add(inputId);
      const requestId = input.trajectoryRequestId ?? pending.requestId;
      const ingressRequestId = input.trajectoryIngressRequestId ?? pending.ingressRequestId;
      if (!tracedTrajectoryInputContentIds.has(inputId)) {
        const recordedContent = content.slice(0, trajectoryMaxContentChars);
        for (const record of traceChunkRecords({
          event: "trajectory_input_content_chunk",
          requestId,
          sessionKey: pending.trajectorySessionId,
          text: recordedContent,
          sha256: input.contentSha256
        })) {
          writeTrajectoryRecord({
            ...record,
            trajectorySchemaVersion: 1,
            eventId: crypto.randomUUID(),
            serviceInvocationId,
            sdkSessionKey: input.trajectorySdkSessionKey ?? pending.sessionKey,
            ingressRequestId,
            inputId,
            source: input.source,
            ...(input.itemIndex !== undefined ? { itemIndex: input.itemIndex } : {}),
            ...(input.callId ? { callId: input.callId } : {}),
            ...(input.isError !== undefined ? { isError: input.isError } : {}),
            contentSha256: record.sha256,
            contentChars: record.totalChars,
            observedChars: content.length,
            truncated: content.length > recordedContent.length
          });
        }
        tracedTrajectoryInputContentIds.add(inputId);
        while (tracedTrajectoryInputContentIds.size > 16384) {
          tracedTrajectoryInputContentIds.delete(tracedTrajectoryInputContentIds.values().next().value);
        }
      }
      logTrajectory("trajectory_input_accepted", {
        sessionKey: pending.trajectorySessionId,
        sdkSessionKey: input.trajectorySdkSessionKey ?? pending.sessionKey,
        ingressRequestId,
        requestId,
        inputId,
        source: input.source,
        ...(input.itemIndex !== undefined ? { itemIndex: input.itemIndex } : {}),
        contentSha256: input.contentSha256,
        contentChars: input.contentChars,
        checkpointHash: input.contextCheckpointHash ?? trajectoryCheckpointHash(pending),
        executionId: pending.executionId,
        agentId: pending.agentId,
        ...(pending.run?.id ? { runId: pending.run.id } : {}),
        acceptedBy
      });
    }
  } catch {
    logTrajectoryObservationError("input_recording", "trace_input_record_failed");
  }
}

function currentTrajectoryOutputId(pending) {
  pending.outputId ??= `output_${crypto.randomUUID().replaceAll("-", "")}`;
  return pending.outputId;
}

function finalizeTrajectoryOutput(pending, runId, outputType, text, provisional = false) {
  let outputId;
  try {
    outputId = currentTrajectoryOutputId(pending);
    const content = String(text ?? "");
    const contentSha256 = crypto.createHash("sha256").update(content).digest("hex");
    const recordedContent = content.slice(0, trajectoryMaxContentChars);
    if (content || outputType === "final") {
      for (const record of traceChunkRecords({
        event: "trajectory_output_content_chunk",
        requestId: pending.requestId,
        sessionKey: pending.trajectorySessionId,
        agentId: pending.agentId,
        runId,
        text: recordedContent,
        sha256: contentSha256
      })) {
        writeTrajectoryRecord({
          ...record,
          trajectorySchemaVersion: 1,
          eventId: crypto.randomUUID(),
          serviceInvocationId,
          sdkSessionKey: pending.sessionKey,
          ingressRequestId: pending.ingressRequestId,
          executionId: pending.executionId,
          outputId,
          outputType,
          provisional,
          acceptedAt: pending.outputAcceptedAt ?? new Date().toISOString(),
          contentSha256: record.sha256,
          contentChars: record.totalChars,
          observedChars: content.length,
          truncated: content.length > recordedContent.length
        });
      }
    }
  } catch {
    logTrajectoryObservationError("output_recording", "trace_output_record_failed");
    outputId = undefined;
  } finally {
    pending.outputId = null;
    pending.outputAcceptedAt = null;
  }
  return outputId;
}

function logTrajectoryToolOutput(pending, runId, parked) {
  try {
    const outputId = `output_${crypto.randomUUID().replaceAll("-", "")}`;
    const summary = summarizeToolTraceValue(parked.toolCall.args);
    const recordedContent = summary.text.slice(0, trajectoryMaxContentChars);
    for (const record of traceChunkRecords({
      event: "trajectory_output_content_chunk",
      requestId: pending.requestId,
      sessionKey: pending.trajectorySessionId,
      agentId: pending.agentId,
      runId,
      callId: parked.externalCallId,
      toolName: parked.toolCall.type,
      text: recordedContent,
      sha256: summary.sha256
    })) {
      writeTrajectoryRecord({
        ...record,
        trajectorySchemaVersion: 1,
        eventId: crypto.randomUUID(),
        serviceInvocationId,
        sdkSessionKey: pending.sessionKey,
        ingressRequestId: pending.ingressRequestId,
        executionId: pending.executionId,
        outputId,
        outputType: "tool_call",
        contentKind: "arguments",
        contentSha256: record.sha256,
        contentChars: record.totalChars,
        observedChars: summary.text.length,
        truncated: summary.text.length > recordedContent.length
      });
    }
    return outputId;
  } catch {
    logTrajectoryObservationError("tool_output_recording", "trace_tool_output_record_failed");
    return undefined;
  }
}

function logTrajectoryObservationError(scope, errorCode) {
  try {
    writeTrajectoryRecord({
      event: "trajectory_observation_error",
      trajectorySchemaVersion: 1,
      eventId: crypto.randomUUID(),
      serviceInvocationId,
      scope,
      errorCode
    });
  } catch {
    // A failed diagnostic sink cannot turn an observation failure into a request failure.
  }
}

function logTrajectoryExecutionTerminal(pending, status, error, phase) {
  if (!pending.executionStartedLogged || pending.executionTerminalLogged) return;
  pending.executionTerminalLogged = true;
  logTrajectory("trajectory_execution_terminal", {
    sessionKey: pending.trajectorySessionId,
    sdkSessionKey: pending.sessionKey,
    ingressRequestId: pending.ingressRequestId,
    requestId: pending.requestId,
    executionId: pending.executionId,
    agentId: pending.agentId,
    ...(pending.run?.id ? { runId: pending.run.id } : {}),
    status,
    durationMs: Date.now() - pending.createdAt,
    ...(error?.code ? { errorCode: error.code } : {}),
    ...(phase ? { phase } : {})
  });
}

function summarizeToolTraceValue(value) {
  let text;
  let fingerprintText;
  try {
    text = JSON.stringify(value ?? null);
    fingerprintText = stableJson(value ?? null);
  } catch {
    text = String(value);
    fingerprintText = text;
  }
  let stringCount = 0;
  let stringChars = 0;
  let realNewlines = 0;
  let literalBackslashN = 0;
  const visit = (entry) => {
    if (typeof entry === "string") {
      stringCount += 1;
      stringChars += entry.length;
      realNewlines += (entry.match(/\n/g) ?? []).length;
      literalBackslashN += (entry.match(/\\n/g) ?? []).length;
      return;
    }
    if (Array.isArray(entry)) {
      for (const item of entry) visit(item);
      return;
    }
    if (entry && typeof entry === "object") {
      for (const item of Object.values(entry)) visit(item);
    }
  };
  visit(value);
  return {
    sha256: crypto.createHash("sha256").update(fingerprintText).digest("hex"),
    jsonChars: text.length,
    stringCount,
    stringChars,
    realNewlines,
    literalBackslashN,
    text
  };
}

function toolArgsTraceChunkRecords(input, maxChars = traceChunkMaxChars) {
  return traceChunkRecords({
    event: "sdk_trace_tool_args_chunk",
    requestId: input.requestId,
    sessionKey: input.sessionKey,
    reason: input.phase,
    field: "toolArgs",
    runId: input.runId,
    callId: input.callId,
    toolName: input.toolName,
    phase: input.phase,
    text: input.summary.text,
    sha256: input.summary.sha256
  }, maxChars);
}

function pendingRunIdentity(pending) {
  if (!pending) return {};
  return {
    pendingRequestId: pending.requestId,
    agentId: pending.agentId,
    ...(pending.run?.id ? { runId: pending.run.id } : {})
  };
}

function logToolArgsTrace({ pending, runId, phase, callId, toolName, args, comparedTo }) {
  const summary = summarizeToolTraceValue(args);
  const matchesComparedTo = comparedTo ? comparedTo.summary.sha256 === summary.sha256 : undefined;
  console.info(JSON.stringify({
    event: "sdk_trace_tool_args",
    phase,
    requestId: pending.requestId,
    sessionKey: pending.sessionKey,
    agentId: pending.agentId,
    runId,
    callId,
    toolName,
    sha256: summary.sha256,
    jsonChars: summary.jsonChars,
    stringCount: summary.stringCount,
    stringChars: summary.stringChars,
    realNewlines: summary.realNewlines,
    literalBackslashN: summary.literalBackslashN,
    comparedToPhase: comparedTo?.phase,
    comparedToSha256: comparedTo?.summary?.sha256,
    matchesComparedTo
  }));
  // Escaping regressions are the reason these phase traces exist, but a mismatch is
  // just one field inside a high-volume info record. Emit a separate warn so a
  // monitor can alert on real corruption without tailing every tool call.
  if (matchesComparedTo === false) {
    console.warn(JSON.stringify({
      event: "sdk_tool_args_mismatch",
      phase,
      comparedToPhase: comparedTo?.phase,
      requestId: pending.requestId,
      sessionKey: pending.sessionKey,
      runId,
      callId,
      toolName,
      sha256: summary.sha256,
      comparedToSha256: comparedTo?.summary?.sha256,
      jsonChars: summary.jsonChars,
      comparedToJsonChars: comparedTo?.summary?.jsonChars,
      realNewlines: summary.realNewlines,
      comparedToRealNewlines: comparedTo?.summary?.realNewlines,
      literalBackslashN: summary.literalBackslashN,
      comparedToLiteralBackslashN: comparedTo?.summary?.literalBackslashN
    }));
  }
  return { phase, summary };
}

function takePendingNarration(pending) {
  const text = pending.segmentText;
  pending.segmentText = "";
  return text;
}

function trajectorySessionState(sessionKey) {
  let state = trajectorySessionStates.get(sessionKey);
  if (!state) {
    state = { lastAgentId: null, lastCheckpointHash: null, touchedAt: Date.now() };
    trajectorySessionStates.set(sessionKey, state);
    if (trajectorySessionStates.size > maxTrajectorySessionStates) {
      const oldest = [...trajectorySessionStates.entries()]
        .sort((left, right) => left[1].touchedAt - right[1].touchedAt)[0];
      if (oldest) trajectorySessionStates.delete(oldest[0]);
    }
  }
  state.touchedAt = Date.now();
  return state;
}

export {
  currentTrajectoryOutputId,
  finalizeTrajectoryOutput,
  logToolArgsTrace,
  logTrajectory,
  logTrajectoryExecutionTerminal,
  logTrajectoryInputsAccepted,
  logTrajectoryObservationError,
  logTrajectoryToolOutput,
  pendingRunIdentity,
  summarizeToolTraceValue,
  takePendingNarration,
  toolArgsTraceChunkRecords,
  traceChunkRecords,
  trajectoryCheckpointHash,
  trajectoryInputIdFor,
  trajectorySessionState,
  truncateTraceText,
};
