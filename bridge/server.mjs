import crypto from "node:crypto";
import http from "node:http";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { activeAgentCount, agentCacheKey, composerToolCallFromText, localAgentCreateOptions, normalizeModel, optionalSystemPrompt, sdkModelSelection, sdkWorkingDirectory } from "./runtime/agent-state.mjs";
import { ABORTED_TOOL_RESULT_MESSAGE, Agent, Cursor, bridgeToken, clientMcpServerMode, clientMcpServerName, clientToolCallbackPath, configureCursorSdkNetwork, host, maxJsonBytes, port } from "./runtime/bootstrap.mjs";
import { bridgePrompt, clientMcpToolDefinitions, isForwardableSDKToolCall, normalizeSDKToolCall, parseClientTools, toolCallFromDelta } from "./runtime/client-tools.mjs";
import { HttpError, cancelledAgentRequestError, isAuthenticationSDKError, isBenignCancellationError, isBenignPipeError, isRetryableSDKRunError, openAiError, requiredString, sdkRunFailureSummary, statusFromError } from "./runtime/errors.mjs";
import { bearerToken, diagnosticClock, formatBytes, normalizedClientPlatform, normalizedClientSource, stringifyToolResult } from "./runtime/helpers.mjs";
import { handleCursorSdkDelta, localAgentSendOptions, runLocalAgentBody, runLocalAgentUnlocked } from "./runtime/local-agent.mjs";
import { captureActiveClientToolCall, clientForwardingMcpServerSource, runClientForwardingMcpServerFromEnvironment } from "./runtime/mcp-server.mjs";
import { acknowledgePendingAgentOutput, attachPendingAgentRun, attachPendingAgentSubscriber, bindPendingAgentRunAbort, cancelAgentRequest, consumePendingAgentRun, createPendingAgentRun, detachPendingAgentSubscriber, failPendingAgentRun, normalizeSdkEvent, normalizeSdkUsage, openAgentRequestLifecycle, parkPendingToolCall, pendingAgentOutputAcknowledgement, recordPendingToolCallStatus, requirePendingAgentRunForToolResults, resolvePendingToolResults, runtimeSnapshot, traceSdkPayload, waitForPendingAgentEvent } from "./runtime/pending-run.mjs";
import { pruneSessionActors, resetSessionActorsForTests, sessionActor, sessionActorCountForTests } from "./runtime/session-actor.mjs";
import { EMPTY_ACTOR_TTL_MS, MAX_EMPTY_SESSION_ACTORS, sessionActors } from "./runtime/state.mjs";
import { isRecord, validateClientMcpToolCall } from "./runtime/tool-schema.mjs";
import { summarizeToolTraceValue, takePendingNarration, toolArgsTraceChunkRecords, traceChunkRecords, truncateTraceText } from "./runtime/trajectory.mjs";

let server = null;


if (isMainModule()) {
  installBridgeProcessHandlers();
  if (process.argv.includes(clientMcpServerMode)) {
    await runClientForwardingMcpServerFromEnvironment();
  } else {
    startServer();
    process.on("SIGINT", () => closeAndExit(0));
    process.on("SIGTERM", () => closeAndExit(0));
  }
}

export {
  ABORTED_TOOL_RESULT_MESSAGE,
  Agent,
  agentCacheKey,
  bridgePrompt,
  attachPendingAgentSubscriber,
  attachPendingAgentRun,
  bindPendingAgentRunAbort,
  clientMcpToolDefinitions,
  clientForwardingMcpServerSource,
  configureCursorSdkNetwork,
  localAgentCreateOptions,
  localAgentSendOptions,
  isForwardableSDKToolCall,
  isAuthenticationSDKError,
  isRetryableSDKRunError,
  composerToolCallFromText,
  consumePendingAgentRun,
  cancelAgentRequest,
  runtimeSnapshot,
  sessionActor,
  sessionActorCountForTests,
  resetSessionActorsForTests,
  pruneSessionActors,
  MAX_EMPTY_SESSION_ACTORS,
  EMPTY_ACTOR_TTL_MS,
  createPendingAgentRun,
  detachPendingAgentSubscriber,
  failPendingAgentRun,
  handleCursorSdkDelta,
  normalizeSDKToolCall,
  normalizeModel,
  normalizeSdkEvent,
  normalizeSdkUsage,
  normalizeResumeToolResults,
  openAgentRequestLifecycle,
  openAiError,
  parseBridgePromptFields,
  parseTrajectoryInputs,
  parkPendingToolCall,
  recordPendingToolCallStatus,
  requirePendingAgentRunForToolResults,
  resolvePendingToolResults,
  runLocalAgentBody,
  runLocalAgentUnlocked,
  acknowledgePendingAgentOutput,
  sdkRunFailureSummary,
  statusFromError,
  startServer,
  takePendingNarration,
  traceChunkRecords,
  summarizeToolTraceValue,
  toolArgsTraceChunkRecords,
  truncateTraceText,
  validateClientMcpToolCall,
  waitForPendingAgentEvent,
  traceSdkPayload,
  toolCallFromDelta
};

function startServer() {
  if (server) return server;
  server = http.createServer((request, response) => {
    handleRequest(request, response).catch(async (error) => {
      await error?.contextRecoveryBarrier;
      if (response.destroyed || response.writableEnded) return;
      writeJson(response, openAiError(error), statusFromError(error));
    });
  });
  server.listen(port, host, () => {
    console.log(`Cursor SDK local-agent bridge listening on http://${host}:${port}/sdk`);
  });
  return server;
}

async function handleRequest(request, response) {
  const url = new URL(request.url || "/", `http://${request.headers.host || `${host}:${port}`}`);

  if (request.method === "GET" && url.pathname === "/health") {
    writeJson(response, {
      ok: true, agents: activeAgentCount(),
      ...(process.env.CURSOR2RESPONSE_LAUNCH_ID ? {
        launchId: process.env.CURSOR2RESPONSE_LAUNCH_ID,
        launcherPid: Number(process.env.CURSOR2RESPONSE_LAUNCHER_PID),
        pid: process.pid
      } : {})
    });
    return;
  }

  if (request.method === "GET" && url.pathname === "/runtime") {
    if (bridgeToken && bearerToken(request) !== bridgeToken) {
      writeJson(response, openAiError(new HttpError("Invalid bridge token", 401, "unauthorized")), 401);
      return;
    }
    writeJson(response, runtimeSnapshot());
    return;
  }

  if (request.method === "POST" && url.pathname === "/models") {
    if (bridgeToken && bearerToken(request) !== bridgeToken) {
      writeJson(response, openAiError(new HttpError("Invalid bridge token", 401, "unauthorized")), 401);
      return;
    }
    const body = await readJsonBody(request);
    const apiKey = requiredString(body.apiKey, "apiKey");
    const models = await Cursor.models.list({ apiKey });
    writeJson(response, { models });
    return;
  }

  if (request.method === "POST" && url.pathname === clientToolCallbackPath) {
    await handleClientToolCallback(request, response);
    return;
  }

  if (request.method === "POST" && url.pathname === "/sdk/cancel") {
    if (bridgeToken && bearerToken(request) !== bridgeToken) {
      writeJson(response, openAiError(new HttpError("Invalid bridge token", 401, "unauthorized")), 401);
      return;
    }
    const body = await readJsonBody(request);
    const requestId = requiredString(body.requestId, "requestId");
    const cancelled = await cancelAgentRequest(
      requestId,
      cancelledAgentRequestError(),
      typeof body.apiKey === "string" && typeof body.sessionKey === "string" ? {
        apiKey: body.apiKey,
        model: normalizeModel(typeof body.model === "string" ? body.model : ""),
        workingDirectory: sdkWorkingDirectory(body.workingDirectory),
        sessionKey: body.sessionKey,
        pendingToolCallIds: body.pendingToolCallIds
      } : undefined
    );
    writeJson(response, { ok: true, cancelled });
    return;
  }

  if (request.method !== "POST" || url.pathname !== "/sdk") {
    writeJson(response, openAiError(new HttpError("Not found", 404, "not_found")), 404);
    return;
  }

  if (bridgeToken && bearerToken(request) !== bridgeToken) {
    writeJson(response, openAiError(new HttpError("Invalid bridge token", 401, "unauthorized")), 401);
    return;
  }

  const body = await readJsonBody(request);
  const apiKey = requiredString(body.apiKey, "apiKey");
  const systemPrompt = optionalSystemPrompt(body.systemPrompt);
  const model = normalizeModel(typeof body.model === "string" ? body.model : "");
  const sessionKey = typeof body.sessionKey === "string" && body.sessionKey ? body.sessionKey : crypto.randomUUID();
  const workingDirectory = sdkWorkingDirectory(body.workingDirectory);
  const requestId = typeof body.requestId === "string" && body.requestId ? body.requestId : crypto.randomUUID();
  const ingressRequestId = typeof body.ingressRequestId === "string" && body.ingressRequestId
    ? body.ingressRequestId
    : requestId;
  const trajectorySessionId = typeof body.trajectorySessionId === "string" && body.trajectorySessionId
    ? body.trajectorySessionId
    : sessionKey;
  const resumeToolResults = normalizeResumeToolResults(body.resumeToolResults, {
    requestId,
    ingressRequestId,
    sessionKey,
    trajectorySessionId
  });
  const supersedePendingRun = body.supersedePendingRun === true;
  const supersedingTurnAborted = body.supersedingTurnAborted === true;
  const internalToolCorrection = body.internalToolCorrection === true;
  const fullReplayCause = typeof body.fullReplayCause === "string" && /^[a-z][a-z0-9_]{0,63}$/.test(body.fullReplayCause)
    ? body.fullReplayCause
    : undefined;
  const supersededToolCallIds = Array.isArray(body.supersededToolCallIds)
    ? body.supersededToolCallIds.filter((callId) => typeof callId === "string" && Boolean(callId.trim())).map((callId) => callId.trim())
    : [];
  const {
    prompt,
    incrementalPrompt,
    promptAlreadyPrepared,
    hasIncrementalPrompt,
    fullReplay
  } = parseBridgePromptFields(body, resumeToolResults);
  const agentContext = parseAgentContext(body.agentContext, prompt);
  const images = parseImages(body.images);
  const incrementalImages = parseImages(body.incrementalImages);
  if (agentContext && agentContext.transcriptItemImageCounts.reduce((total, count) => total + count, 0) !== (images?.length ?? 0)) {
    throw new HttpError("Image attachments do not match Responses context metadata.", 400, "cursor_sdk_agent_context_invalid");
  }
  const clientTools = resumeToolResults.length > 0 && !supersedePendingRun && !agentContext
    ? []
    : parseClientTools(body.tools);
  const streamEvents = body.streamEvents === true;
  const emitReasoning = body.emitReasoning === true;
  const clientSource = normalizedClientSource(body.clientSource);
  const clientPlatform = normalizedClientPlatform(body.clientPlatform);
  const trajectoryInputs = parseTrajectoryInputs(body.trajectoryInputs, {
    requestId,
    ingressRequestId,
    sessionKey,
    trajectorySessionId
  });
  console.info(JSON.stringify({
    event: "sdk_bridge_request",
    ...diagnosticClock(),
    requestId,
    mode: "agent",
    model: sdkModelSelection(model),
    clientSource,
    clientPlatform,
    sessionKey,
    promptChars: prompt.length,
    incrementalPromptChars: incrementalPrompt.length,
    resumeToolResultsCount: resumeToolResults.length,
    supersedePendingRun,
    supersedingTurnAborted,
    internalToolCorrection,
    fullReplayCause: fullReplayCause ?? null,
    emitReasoning,
    toolCount: clientTools.length,
    toolNames: clientTools.map((tool) => tool.name),
    agentContextItems: agentContext?.transcriptItemHashes.length ?? 0
  }));

  const input = {
    apiKey,
    systemPrompt,
    model,
    images,
    incrementalImages,
    prompt: promptAlreadyPrepared ? prompt : bridgePrompt(prompt, clientTools),
    incrementalPrompt: promptAlreadyPrepared ? incrementalPrompt : bridgePrompt(incrementalPrompt, clientTools),
    sessionKey,
    workingDirectory,
    requestId,
    ingressRequestId,
    trajectorySessionId,
    clientTools,
    resumeToolResults,
    supersedePendingRun,
    supersedingTurnAborted,
    internalToolCorrection,
    supersededToolCallIds,
    fullReplayCause,
    hasIncrementalPrompt,
    fullReplay,
    agentContext,
    trajectoryInputs,
    emitReasoning
  };
  console.info(JSON.stringify({
    event: "sdk_trace_input",
    requestId,
    sessionKey,
    model: sdkModelSelection(model),
    promptChars: input.prompt.length,
    incrementalPromptChars: input.incrementalPrompt.length,
    promptSha256: crypto.createHash("sha256").update(input.prompt).digest("hex"),
    incrementalPromptSha256: crypto.createHash("sha256").update(input.incrementalPrompt).digest("hex"),
    promptAlreadyPrepared,
    toolCount: clientTools.length,
    toolNames: clientTools.map((tool) => tool.name)
  }));
  const lifecycle = openAgentRequestLifecycle(requestId, request, response);
  try {
    if (streamEvents) {
      await streamLocalAgent(input, response, lifecycle.signal, lifecycle.touch);
      return;
    }

    const output = await runLocalAgent(input, undefined, lifecycle.signal, lifecycle.touch);
    if (writeJson(response, output)) {
      acknowledgePendingAgentOutput(output);
      await pendingAgentOutputAcknowledgement(output);
    }
  } finally {
    lifecycle.close();
  }
}

function parseBridgePromptFields(body, resumeToolResults) {
  if (resumeToolResults.length > 0 && body.supersedePendingRun !== true) {
    return {
      prompt: typeof body.prompt === "string" ? body.prompt : "",
      incrementalPrompt: "",
      promptAlreadyPrepared: true,
      hasIncrementalPrompt: false,
      fullReplay: false
    };
  }
  const prompt = requiredString(body.prompt, "prompt");
  const hasIncrementalPrompt = typeof body.incrementalPrompt === "string" && Boolean(body.incrementalPrompt.trim());
  const incrementalPrompt = hasIncrementalPrompt ? body.incrementalPrompt : prompt;
  const promptAlreadyPrepared = body.promptAlreadyPrepared === true;
  return {
    prompt,
    incrementalPrompt,
    promptAlreadyPrepared,
    hasIncrementalPrompt,
    fullReplay: !hasIncrementalPrompt
  };
}

function parseImages(value) {
  if (value === undefined) return undefined;
  if (!Array.isArray(value)) throw new HttpError("Invalid image inputs.", 400, "invalid_request_error");
  return value.map((image) => {
    if (isRecord(image) && "url" in image) {
      throw new HttpError("Local Cursor SDK image inputs require a base64 data URL; remote image URLs are unsupported.", 400, "unsupported_parameter");
    }
    if (!isRecord(image) || typeof image.data !== "string" || !/^[A-Za-z0-9+/]+={0,2}$/.test(image.data)
      || !["image/png", "image/jpeg", "image/webp", "image/gif"].includes(image.mimeType)
      || Buffer.from(image.data, "base64").toString("base64").replace(/=+$/, "") !== image.data.replace(/=+$/, "")) {
      throw new HttpError("Image inputs must contain valid base64 PNG, JPEG, WebP or GIF data.", 400, "invalid_request_error");
    }
    return { data: image.data, mimeType: image.mimeType };
  });
}

function parseAgentContext(value, prompt) {
  if (value === undefined) return undefined;
  const hashPattern = /^[a-f0-9]{64}$/;
  const valid = isRecord(value)
    && typeof value.bootstrapFingerprint === "string"
    && hashPattern.test(value.bootstrapFingerprint)
    && Array.isArray(value.transcriptItemHashes)
    && value.transcriptItemHashes.every((hash) => typeof hash === "string" && hashPattern.test(hash))
    && Array.isArray(value.transcriptItemOffsets)
    && Array.isArray(value.transcriptItemImageCounts)
    && value.transcriptItemOffsets.length === value.transcriptItemHashes.length
    && value.transcriptItemImageCounts.length === value.transcriptItemHashes.length
    && Number.isSafeInteger(value.transcriptEndOffset)
    && value.transcriptEndOffset >= 0
    && Number.isSafeInteger(value.promptTextChars)
    && value.promptTextChars >= value.transcriptEndOffset
    && value.promptTextChars <= prompt.length
    && value.transcriptItemOffsets.every((offset, index) => (
      Number.isSafeInteger(offset)
      && offset >= 0
      && offset <= value.transcriptEndOffset
      && (index === 0 || offset > value.transcriptItemOffsets[index - 1])
    ))
    && value.transcriptItemImageCounts.every((count) => Number.isSafeInteger(count) && count >= 0);
  if (!valid) {
    throw new HttpError("Invalid Responses Agent context metadata.", 400, "cursor_sdk_agent_context_invalid");
  }
  return {
    bootstrapFingerprint: value.bootstrapFingerprint,
    transcriptItemHashes: [...value.transcriptItemHashes],
    transcriptItemOffsets: [...value.transcriptItemOffsets],
    transcriptItemImageCounts: [...value.transcriptItemImageCounts],
    transcriptEndOffset: value.transcriptEndOffset,
    promptTextChars: value.promptTextChars
  };
}

function parseTrajectoryInputs(value, context = {}) {
  if (!Array.isArray(value)) return [];
  const hashPattern = /^[a-f0-9]{64}$/;
  return value.flatMap((entry) => {
    if (!isRecord(entry) || entry.source !== "user" || typeof entry.content !== "string") return [];
    const contentSha256 = crypto.createHash("sha256").update(entry.content).digest("hex");
    return [{
      source: entry.source,
      content: entry.content,
      contentSha256,
      contentChars: entry.content.length,
      itemIndex: Number.isSafeInteger(entry.itemIndex) ? entry.itemIndex : undefined,
      contextCheckpointHash: typeof entry.contextCheckpointHash === "string" && hashPattern.test(entry.contextCheckpointHash)
        ? entry.contextCheckpointHash
        : undefined,
      trajectoryRequestId: context.requestId,
      trajectoryIngressRequestId: context.ingressRequestId,
      trajectorySdkSessionKey: context.sessionKey,
      trajectorySessionId: context.trajectorySessionId
    }];
  });
}

function normalizeResumeToolResults(value, context) {
  if (!Array.isArray(value)) return [];
  return value.filter(isRecord).map((result) => {
    const content = stringifyToolResult(result.output);
    const contentSha256 = crypto.createHash("sha256").update(content).digest("hex");
    return {
      callId: typeof result.callId === "string" ? result.callId : undefined,
      output: result.output,
      images: parseImages(result.images),
      isError: result.isError === true,
      content,
      contentSha256,
      contentChars: content.length,
      source: "tool_result",
      trajectoryRequestId: context.requestId,
      trajectoryIngressRequestId: context.ingressRequestId,
      trajectorySdkSessionKey: context.sessionKey,
      trajectorySessionId: context.trajectorySessionId
    };
  });
}

async function handleClientToolCallback(request, response) {
  if (bridgeToken && bearerToken(request) !== bridgeToken) {
    writeJson(response, openAiError(new HttpError("Invalid bridge token", 401, "unauthorized")), 401);
    return;
  }

  const body = await readJsonBody(request);
  const cacheKey = requiredString(body.cacheKey, "cacheKey");
  const toolName = requiredString(body.toolName, "toolName");
  const args = isRecord(body.arguments) ? body.arguments : {};
  const accepted = await captureActiveClientToolCall(cacheKey, { type: toolName, args });
  writeJson(response, { ok: true, accepted });
}

async function streamLocalAgent(input, response, signal, onProgress) {
  let closed = false;
  const markClosed = () => {
    closed = true;
  };
  const socket = response.socket;
  response.on("close", markClosed);
  response.on("error", markClosed);
  socket?.on?.("error", markClosed);
  response.writeHead(200, {
    "Content-Type": "application/x-ndjson; charset=utf-8",
    "Cache-Control": "no-cache, no-transform",
    "Access-Control-Allow-Origin": "*"
  });
  const emit = (event) => {
    if (closed) return false;
    const wrote = writeNdjson(response, event);
    if (!wrote) closed = true;
    return wrote;
  };
  try {
    const output = await runLocalAgent(input, emit, signal, onProgress);
    if (emit({ type: "done", output })) {
      acknowledgePendingAgentOutput(output);
      await pendingAgentOutputAcknowledgement(output);
    }
  } catch (error) {
    await error?.contextRecoveryBarrier;
    emit({ type: "error", error: openAiError(error).error });
  } finally {
    response.off("close", markClosed);
    response.off("error", markClosed);
    socket?.off?.("error", markClosed);
    if (!response.writableEnded && !response.destroyed) {
      response.end();
    }
  }
}

async function runLocalAgent(input, onEvent, signal, onProgress) {
  return runLocalAgentUnlocked(input, onEvent, signal, onProgress, { deferTerminalAck: true });
}

function clientForwardingMcpServers(clientTools = [], cacheKey = "") {
  return {
    [clientMcpServerName]: {
      type: "stdio",
      command: process.execPath,
      args: [fileURLToPath(import.meta.url), clientMcpServerMode],
      env: {
        CURSOR_SDK_BRIDGE_CALLBACK_URL: `http://${host}:${port}${clientToolCallbackPath}`,
        CURSOR_SDK_BRIDGE_CALLBACK_TOKEN: bridgeToken,
        CURSOR_SDK_BRIDGE_AGENT_CACHE_KEY: cacheKey,
        CURSOR_SDK_BRIDGE_CLIENT_TOOLS_JSON: JSON.stringify(clientMcpToolDefinitions(clientTools))
      }
    }
  };
}

async function readJsonBody(request) {
  let body = "";
  for await (const chunk of request) {
    body += chunk;
    if (body.length > maxJsonBytes) {
      throw new HttpError(
        `Request body too large: exceeds the ${formatBytes(maxJsonBytes)} bridge limit `
        + `(CURSOR_SDK_BRIDGE_MAX_JSON_BYTES=${maxJsonBytes}). `
        + "This is a bridge-side cap, not a Cursor account limit. "
        + "Shorten the conversation, send fewer tool definitions, or raise CURSOR_SDK_BRIDGE_MAX_JSON_BYTES.",
        413,
        "request_too_large"
      );
    }
  }
  if (!body.trim()) return {};
  try {
    return JSON.parse(body);
  } catch {
    throw new HttpError("Invalid JSON", 400, "invalid_json");
  }
}

function writeJson(response, body, status = 200) {
  if (response.writableEnded || response.destroyed) return false;
  const data = Buffer.from(JSON.stringify(body));
  response.writeHead(status, {
    "Content-Type": "application/json; charset=utf-8",
    "Content-Length": String(data.length),
    "Cache-Control": "no-cache, no-transform",
    "Access-Control-Allow-Origin": "*"
  });
  response.end(data);
  return true;
}

function writeNdjson(response, body) {
  if (response.writableEnded || response.destroyed) return false;
  try {
    response.write(`${JSON.stringify(body)}\n`);
    return true;
  } catch (error) {
    if (error?.code === "EPIPE" || error?.code === "ERR_STREAM_DESTROYED") {
      return false;
    }
    throw error;
  }
}

function installBridgeProcessHandlers() {
  process.on("unhandledRejection", (reason) => {
    if (isBenignCancellationError(reason) || isBenignPipeError(reason)) return;
    if (isRetryableSDKRunError(reason)) {
      console.warn("Ignored late retryable Cursor SDK upstream error.");
      return;
    }
    console.error(reason);
    closeAndExit(1);
  });
  process.on("uncaughtException", (error) => {
    if (isBenignCancellationError(error) || isBenignPipeError(error)) return;
    if (isRetryableSDKRunError(error)) {
      console.warn("Ignored late retryable Cursor SDK upstream error.");
      return;
    }
    console.error(error);
    closeAndExit(1);
  });
}

async function closeAndExit(code) {
  for (const actor of sessionActors.values()) {
    try {
      actor.agentEntry?.agent.close();
    } catch {}
  }
  server?.close(() => process.exit(code));
  setTimeout(() => process.exit(code), 500).unref();
}

function isMainModule() {
  return process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);
}
