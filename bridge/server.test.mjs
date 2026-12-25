import { afterAll, describe, expect, it, vi } from "vitest";
import { spawn, spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdirSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { once } from "node:events";
import http from "node:http";
import path from "node:path";
import { fileURLToPath } from "node:url";

// Seeded persisted agent state expires by age, so this file reads every clock as PERSISTED_AT.
const PERSISTED_AT = Date.UTC(2026, 0, 1);
vi.hoisted(() => {
  class PinnedDate extends Date {
    static now() { return PERSISTED_AT; }
  }
  vi.stubGlobal("Date", PinnedDate);
});

const agentStateTestContext = vi.hoisted(() => {
  const previousDirectory = process.env.CURSOR_SDK_BRIDGE_AGENT_STATE_DIR;
  const directory = process.getBuiltinModule("node:fs").mkdtempSync(
    process.getBuiltinModule("node:path").join(process.getBuiltinModule("node:os").tmpdir(), "cursor2response-bridge-state-test-"));
  process.env.CURSOR_SDK_BRIDGE_AGENT_STATE_DIR = directory;
  return { directory, previousDirectory };
});
const fsPromiseTestHooks = vi.hoisted(() => ({
  failAgentStateWrites: false,
  agentStateDirectory: ""
}));
vi.mock("node:fs/promises", async (importOriginal) => {
  const actual = await importOriginal();
  return {
    ...actual,
    open: (filePath, ...args) => {
      if (
        fsPromiseTestHooks.failAgentStateWrites
        && fsPromiseTestHooks.agentStateDirectory
        && String(filePath).startsWith(`${fsPromiseTestHooks.agentStateDirectory}/`)
        && String(filePath).endsWith(".tmp")
      ) {
        return Promise.reject(new Error("injected agent state write failure"));
      }
      return actual.open(filePath, ...args);
    }
  };
});
import {
  ABORTED_TOOL_RESULT_MESSAGE,
  Agent,
  agentCacheKey,
  acknowledgePendingAgentOutput,
  attachPendingAgentSubscriber,
  attachPendingAgentRun,
  bindPendingAgentRunAbort,
  bridgePrompt,
  clientForwardingMcpServerSource,
  clientMcpToolDefinitions,
  composerToolCallFromText,
  configureCursorSdkNetwork,
  consumePendingAgentRun,
  cancelAgentRequest,
  createPendingAgentRun as createBridgePendingAgentRun,
  detachPendingAgentSubscriber,
  failPendingAgentRun,
  handleCursorSdkDelta,
  localAgentCreateOptions,
  localAgentSendOptions,
  isAuthenticationSDKError,
  isForwardableSDKToolCall,
  isRetryableSDKRunError,
  normalizeModel,
  normalizeSdkEvent,
  normalizeSdkUsage,
  normalizeResumeToolResults,
  openAgentRequestLifecycle,
  normalizeSDKToolCall,
  openAiError,
  parseBridgePromptFields,
  parseTrajectoryInputs,
  parkPendingToolCall,
  recordPendingToolCallStatus,
  requirePendingAgentRunForToolResults,
  resolvePendingToolResults,
  runLocalAgentBody,
  runLocalAgentUnlocked,
  sessionActor,
  sessionActorCountForTests,
  resetSessionActorsForTests,
  pruneSessionActors,
  MAX_EMPTY_SESSION_ACTORS,
  EMPTY_ACTOR_TTL_MS,
  sdkRunFailureSummary,
  statusFromError,
  summarizeToolTraceValue,
  takePendingNarration,
  traceChunkRecords,
  traceSdkPayload,
  toolArgsTraceChunkRecords,
  truncateTraceText,
  toolCallFromDelta,
  validateClientMcpToolCall,
  waitForPendingAgentEvent
} from "./server.mjs";

const bridgeScriptPath = fileURLToPath(new URL("./server.mjs", import.meta.url));
fsPromiseTestHooks.agentStateDirectory = agentStateTestContext.directory;

function createPendingAgentRun(...args) {
  const pending = createBridgePendingAgentRun(...args);
  pending.toolBatchDiscoveryMs = 1;
  pending.toolBatchGraceMs = 1;
  return pending;
}

function persistedAgentStatePath(input) {
  return path.join(agentStateTestContext.directory, `${agentCacheKey(input)}.json`);
}

function seedPersistedAgentState(input, overrides = {}) {
  mkdirSync(agentStateTestContext.directory, { recursive: true, mode: 0o700 });
  writeFileSync(persistedAgentStatePath(input), JSON.stringify({
    version: 1,
    cacheKey: agentCacheKey(input),
    sdkAgentId: "agent-persisted",
    model: input.model,
    updatedAt: PERSISTED_AT,
    dirty: false,
    ...overrides
  }), { mode: 0o600 });
}

function finishedAgent(agentId, text = "done") {
  return {
    agentId,
    close: vi.fn(),
    send: vi.fn(async () => ({
      id: `run-${agentId}`,
      async *stream() {
        yield { type: "assistant", message: { content: [{ type: "text", text }] } };
      },
      wait: vi.fn().mockResolvedValue({ status: "finished", result: "" }),
      cancel: vi.fn()
    }))
  };
}

function localAgentInput(identity, overrides = {}) {
  return {
    apiKey: `cursor-test-key-${identity}`,
    model: "model-a",
    workingDirectory: `/tmp/cursor2response-${identity}`,
    sessionKey: `session-${identity}`,
    requestId: `request-${identity}`,
    prompt: "FULL TRANSCRIPT",
    incrementalPrompt: "FULL TRANSCRIPT",
    hasIncrementalPrompt: false,
    fullReplay: true,
    clientTools: [],
    resumeToolResults: [],
    supersedePendingRun: false,
    supersededToolCallIds: [],
    ...overrides
  };
}

function jsonLogRecords(spy, event) {
  return spy.mock.calls.flatMap(([message]) => {
    try {
      const record = JSON.parse(message);
      return record?.event === event ? [record] : [];
    } catch {
      return [];
    }
  });
}

function stableJson(value) {
  if (Array.isArray(value)) return JSON.stringify(value.map((item) => JSON.parse(stableJson(item))));
  if (!value || typeof value !== "object") return JSON.stringify(value);
  return JSON.stringify(Object.fromEntries(
    Object.keys(value).sort().map((key) => [key, JSON.parse(stableJson(value[key]))])
  ));
}

function transcriptHash(value) {
  return createHash("sha256").update(stableJson(value)).digest("hex");
}

function messageItem(role, text) {
  return {
    value: { type: "message", role, text, imageCount: 0 },
    prompt: `${role.toUpperCase()}: ${text}`
  };
}

function agentContextPrompt(bootstrap, items, suffix = "") {
  const header = `${bootstrap}\nINPUT:\n`;
  const itemOffsets = [];
  let prompt = header;
  for (const [index, item] of items.entries()) {
    if (index > 0) prompt += "\n";
    itemOffsets.push(prompt.length);
    prompt += item.prompt;
  }
  const transcriptEndOffset = prompt.length;
  prompt += suffix;
  return {
    prompt,
    agentContext: {
      bootstrapFingerprint: createHash("sha256").update(header).digest("hex"),
      transcriptItemHashes: items.map((item) => transcriptHash(item.value)),
      transcriptItemOffsets: itemOffsets,
      transcriptItemImageCounts: items.map(() => 0),
      transcriptEndOffset,
      promptTextChars: prompt.length
    }
  };
}

afterAll(() => {
  rmSync(agentStateTestContext.directory, { recursive: true, force: true });
  if (agentStateTestContext.previousDirectory === undefined) {
    delete process.env.CURSOR_SDK_BRIDGE_AGENT_STATE_DIR;
  } else {
    process.env.CURSOR_SDK_BRIDGE_AGENT_STATE_DIR = agentStateTestContext.previousDirectory;
  }
});
describe("session actor retention", () => {
  it("keeps repeated failed admissions from retaining empty actors", async () => {
    resetSessionActorsForTests();
    vi.spyOn(Agent, "create").mockRejectedValue(new Error("injected create failure"));
    for (let index = 0; index < 55; index += 1) {
      await expect(runLocalAgentBody(localAgentInput(`failed-${index}`), () => {}, undefined))
        .rejects.toThrow("injected create failure");
    }
    expect(sessionActorCountForTests()).toBe(0);
    vi.restoreAllMocks();
  });

  it("cleans 140 unique empty actors after failed admission", async () => {
    resetSessionActorsForTests();
    vi.spyOn(Agent, "create").mockRejectedValue(new Error("injected create failure"));
    for (let index = 0; index < 140; index += 1) {
      await expect(runLocalAgentBody(localAgentInput(`bounded-${index}`), () => {}, undefined))
        .rejects.toThrow("injected create failure");
    }
    expect(sessionActorCountForTests()).toBe(0);
    vi.restoreAllMocks();
  });

  it("enforces the empty-actor cap by evicting the oldest idle actors", () => {
    resetSessionActorsForTests();
    const activeKey = "active-actor";
    const activeAgent = finishedAgent("active");
    createPendingAgentRun(
      activeKey,
      {
        agent: activeAgent,
        systemPromptFingerprint: "fp",
        bootstrapFingerprint: "bp",
        transcriptItemHashes: [],
        provisionalTranscriptItemHashes: []
      },
      "request-active",
      "session-active"
    );
    expect(sessionActorCountForTests()).toBe(1);

    for (let index = 0; index < MAX_EMPTY_SESSION_ACTORS + 5; index += 1) {
      sessionActor(`idle-${index}`);
    }
    expect(sessionActorCountForTests()).toBe(MAX_EMPTY_SESSION_ACTORS + 1);
    expect(sessionActor(activeKey).activeRun).toBeTruthy();
  });

  it("keeps a new empty actor attached when 128 agent-bearing actors exist", () => {
    resetSessionActorsForTests();
    for (let index = 0; index < MAX_EMPTY_SESSION_ACTORS; index += 1) {
      const actor = sessionActor(`agent-${index}`);
      actor.agentEntry = { agent: finishedAgent(`agent-${index}`) };
    }
    expect(sessionActorCountForTests()).toBe(MAX_EMPTY_SESSION_ACTORS);

    const created = sessionActor("new-empty-actor");
    expect(sessionActorCountForTests()).toBe(MAX_EMPTY_SESSION_ACTORS + 1);
    expect(sessionActor("new-empty-actor")).toBe(created);
  });

  it("evicts idle actors after the TTL while preserving active runs", () => {
    resetSessionActorsForTests();
    const nowSpy = vi.spyOn(Date, "now");
    const start = 1_000_000;
    nowSpy.mockReturnValue(start);

    const activeKey = "active-actor";
    const activeAgent = finishedAgent("active");
    createPendingAgentRun(
      activeKey,
      {
        agent: activeAgent,
        systemPromptFingerprint: "fp",
        bootstrapFingerprint: "bp",
        transcriptItemHashes: [],
        provisionalTranscriptItemHashes: []
      },
      "request-active",
      "session-active"
    );

    for (let index = 0; index < 5; index += 1) {
      sessionActor(`idle-${index}`);
    }
    expect(sessionActorCountForTests()).toBe(6);

    pruneSessionActors(start + EMPTY_ACTOR_TTL_MS + 1);
    expect(sessionActorCountForTests()).toBe(1);
    expect(sessionActor(activeKey).activeRun).toBeTruthy();

    nowSpy.mockRestore();
  });

  it("preserves per-session serialization when a failed admission has a queued request", async () => {
    vi.useFakeTimers();
    resetSessionActorsForTests();
    let rejectFirstCreate;
    let resolveSecondCreate;
    let createCalls = 0;
    let inFlightCreates = 0;
    let maxConcurrentCreates = 0;

    vi.spyOn(Agent, "create").mockImplementation(() => {
      createCalls += 1;
      inFlightCreates += 1;
      maxConcurrentCreates = Math.max(maxConcurrentCreates, inFlightCreates);
      if (createCalls === 1) {
        return new Promise((_, reject) => {
          rejectFirstCreate = (error) => {
            inFlightCreates -= 1;
            reject(error);
          };
        });
      }
      if (createCalls === 2) {
        return new Promise((resolve) => {
          resolveSecondCreate = () => {
            inFlightCreates -= 1;
            resolve(finishedAgent("second"));
          };
        });
      }
      inFlightCreates -= 1;
      return Promise.resolve(finishedAgent(`call-${createCalls}`));
    });

    const first = runLocalAgentBody(localAgentInput("queued", { requestId: "req-1" }), () => {}, undefined);
    const second = runLocalAgentBody(localAgentInput("queued", { requestId: "req-2" }), () => {}, undefined);
    let third;
    try {
      await vi.waitFor(() => expect(createCalls).toBe(1));
      rejectFirstCreate(new Error("injected create failure"));
      await expect(first).rejects.toThrow("injected create failure");

      await vi.waitFor(() => expect(createCalls).toBe(2));
      third = runLocalAgentBody(localAgentInput("queued", { requestId: "req-3" }), () => {}, undefined);
      await vi.advanceTimersByTimeAsync(10);

      expect(maxConcurrentCreates).toBe(1);
      expect(createCalls).toBe(2);
    } finally {
      resolveSecondCreate?.();
      await Promise.allSettled([first, second, third].filter(Boolean));
      vi.useRealTimers();
      vi.restoreAllMocks();
    }
  });
});
describe("Cursor SDK local-agent bridge", () => {
  it("recomputes trace metadata without rejecting a real tool result", () => {
    const output = { result: "ok", nested: [1, true] };
    const content = JSON.stringify(output);
    expect(normalizeResumeToolResults([{
      callId: "call-read",
      output,
      isError: false,
      contentSha256: "invalid",
      contentChars: 1
    }], {
      requestId: "run-tool-result",
      ingressRequestId: "resp-tool-result",
      sessionKey: "sdk-session",
      trajectorySessionId: "trajectory-session"
    })).toEqual([expect.objectContaining({
      callId: "call-read",
      output,
      content,
      contentSha256: createHash("sha256").update(content).digest("hex"),
      contentChars: content.length,
      source: "tool_result"
    })]);
  });

  it("treats malformed trajectory input metadata as observation-only", () => {
    const content = "keep the request running";
    expect(parseTrajectoryInputs([{
      source: "user",
      content,
      contentSha256: "invalid",
      contentChars: 1,
      contextCheckpointHash: "invalid"
    }], {
      requestId: "request-current",
      ingressRequestId: "response-current",
      sessionKey: "sdk-session-current",
      trajectorySessionId: "trajectory-session-current"
    })).toEqual([expect.objectContaining({
      source: "user",
      content,
      contentSha256: createHash("sha256").update(content).digest("hex"),
      contentChars: content.length,
      contextCheckpointHash: undefined,
      trajectoryRequestId: "request-current",
      trajectoryIngressRequestId: "response-current",
      trajectorySdkSessionKey: "sdk-session-current",
      trajectorySessionId: "trajectory-session-current"
    })]);
    expect(parseTrajectoryInputs({ source: "user" })).toEqual([]);
  });

  it("accepts prompt-free tool-result resumes without marking them as full replays", () => {
    expect(parseBridgePromptFields({}, [{ callId: "call-read", output: "contents" }])).toEqual({
      prompt: "",
      incrementalPrompt: "",
      promptAlreadyPrepared: true,
      hasIncrementalPrompt: false,
      fullReplay: false
    });
    expect(() => parseBridgePromptFields({}, [])).toThrowError(expect.objectContaining({
      status: 400,
      code: "invalid_request"
    }));
  });

  it("accepts full and incremental prompts for a superseding Responses turn", () => {
    expect(parseBridgePromptFields({
      prompt: "full transcript",
      incrementalPrompt: "new user turn",
      promptAlreadyPrepared: true,
      supersedePendingRun: true
    }, [{ callId: "call-aborted", output: "aborted" }])).toEqual({
      prompt: "full transcript",
      incrementalPrompt: "new user turn",
      promptAlreadyPrepared: true,
      hasIncrementalPrompt: true,
      fullReplay: false
    });
  });

  it("recovers structured client calls from Composer marker text", () => {
    expect(composerToolCallFromText([
      "<|tool_calls_begin|><|tool_call_begin|>",
      "Bash",
      "<|tool_sep|>command",
      'powershell -NoProfile -Command "Get-Location"',
      "<|tool_call_end|><|tool_calls_end|>"
    ].join("\n"))).toEqual({
      type: "Bash",
      args: { command: 'powershell -NoProfile -Command "Get-Location"' }
    });
  });

  it("classifies retryable Cursor SDK upstream capacity errors", () => {
    expect(isRetryableSDKRunError(new Error("Server at capacity"))).toBe(true);
    expect(isRetryableSDKRunError({ cause: { isRetryable: true } })).toBe(true);
    expect(isRetryableSDKRunError({ rawMessage: "temporarily unavailable" })).toBe(true);
    expect(isRetryableSDKRunError(new TypeError("The socket connection was closed unexpectedly."))).toBe(true);
    expect(isRetryableSDKRunError({ cause: { code: "UND_ERR_SOCKET" } })).toBe(true);
    expect(isRetryableSDKRunError({ status: 429 })).toBe(true);
    expect(isRetryableSDKRunError(new Error("Missing or invalid authorization"))).toBe(false);
    expect(isRetryableSDKRunError({ status: 401, message: "Unauthorized" })).toBe(false);
  });

  it("recognizes SDK authentication failures that must terminate without transparent retry", () => {
    expect(isAuthenticationSDKError(new Error("Authentication error If you are logged in, try logging out and back in."))).toBe(true);
    expect(isAuthenticationSDKError(new Error("[unknown] Invalid User API Key"))).toBe(true);
    expect(isAuthenticationSDKError({ status: 401, code: "unauthorized" })).toBe(true);
    expect(isAuthenticationSDKError(new Error("Server at capacity"))).toBe(false);
  });

  it("treats opaque SDK error results as retryable but preserves explicit auth failures", () => {
    expect(sdkRunFailureSummary({ status: "error" })).toMatchObject({
      message: "",
      retryable: true
    });
    expect(sdkRunFailureSummary({ status: "error", error: { message: "Server at capacity", code: "unavailable" } })).toMatchObject({
      message: "Server at capacity",
      code: "unavailable",
      retryable: true
    });
    expect(sdkRunFailureSummary({ status: "error", error: { message: "Missing or invalid authorization", code: "unauthorized" } })).toMatchObject({
      message: "Missing or invalid authorization",
      code: "unauthorized",
      retryable: false
    });
  });

  it("surfaces Cursor SDK authentication failures as unauthorized API errors", () => {
    const error = Object.assign(new Error("Error"), {
      name: "AuthenticationError",
      code: "internal",
      status: "401",
      endpoint: "GET /v1/models"
    });

    expect(statusFromError(error)).toBe(401);
    expect(openAiError(error)).toEqual({
      error: {
        message: "Missing or invalid authorization",
        type: "invalid_request_error",
        code: "unauthorized",
        status: 401
      }
    });

    const semanticError = Object.assign(new Error("[unknown] Invalid User API Key"), {
      code: "cursor_sdk_error",
      status: 502
    });
    expect(statusFromError(semanticError)).toBe(401);
  });

  it("tells the SDK to forward compatible client tools through MCP", () => {
    const prompt = bridgePrompt("USER: create a file", [
      { name: "bash" },
      { name: "write" }
    ]);

    expect(prompt).toContain("outer client tools are: bash, write");
    expect(prompt).toContain("Use SDK mcp with providerIdentifier \"client\" for every local operation");
    expect(prompt).toContain("client_shell");
    expect(prompt).toContain("Prefer exact client tools and dedicated client MCP tools");
    expect(prompt).toContain("TOOL RESULT records are present");
    expect(prompt).toContain("emit exactly one client MCP forwarding tool call and no prose");
  });

  it("uses SDK-compatible local options that do not wedge local runs", () => {
    const input = {
      apiKey: "test-key",
      model: "composer-2.5",
      workingDirectory: "/tmp/project",
      clientTools: []
    };

    const createOptions = localAgentCreateOptions(input);
    const sendOptions = localAgentSendOptions(input);

    expect(createOptions.local).toEqual({
      cwd: "/tmp/project",
      settingSources: []
    });
    expect(createOptions.mode).toBe("agent");
    expect(createOptions).not.toHaveProperty("mcpServers");
    expect(createOptions.local).not.toHaveProperty("sandboxOptions");
    expect(sendOptions.model).toEqual({ id: "composer-2.5" });
    expect(sendOptions.mode).toBe("agent");
    expect(sendOptions).not.toHaveProperty("mcpServers");
    expect(sendOptions).not.toHaveProperty("local");
    expect(localAgentSendOptions(input, { force: true }).local).toEqual({ force: true });
  });

  it("includes a positive CURSOR_TEAM_ID in agent options and omits invalid values", () => {
    const previousTeamId = process.env.CURSOR_TEAM_ID;
    const input = {
      apiKey: "test-key",
      model: "composer-2.5",
      workingDirectory: "/tmp/project",
      clientTools: []
    };

    try {
      delete process.env.CURSOR_TEAM_ID;
      expect(localAgentCreateOptions(input)).not.toHaveProperty("teamId");

      process.env.CURSOR_TEAM_ID = "";
      expect(localAgentCreateOptions(input)).not.toHaveProperty("teamId");

      process.env.CURSOR_TEAM_ID = "not-a-number";
      expect(localAgentCreateOptions(input)).not.toHaveProperty("teamId");

      process.env.CURSOR_TEAM_ID = "0";
      expect(localAgentCreateOptions(input)).not.toHaveProperty("teamId");

      process.env.CURSOR_TEAM_ID = "-1";
      expect(localAgentCreateOptions(input)).not.toHaveProperty("teamId");

      process.env.CURSOR_TEAM_ID = "123456789";
      expect(localAgentCreateOptions(input).teamId).toBe(123456789);
    } finally {
      if (previousTeamId === undefined) {
        delete process.env.CURSOR_TEAM_ID;
      } else {
        process.env.CURSOR_TEAM_ID = previousTeamId;
      }
    }
  });

  it("configures the optional SDK HTTP/1.1 proxy fallback", () => {
    const cursor = { configure: vi.fn() };

    expect(configureCursorSdkNetwork(cursor, {})).toBeUndefined();
    expect(cursor.configure).not.toHaveBeenCalled();

    expect(configureCursorSdkNetwork(cursor, { CURSOR_SDK_USE_HTTP1_FOR_AGENT: "yes" })).toBe(true);
    expect(cursor.configure).toHaveBeenLastCalledWith({ local: { useHttp1ForAgent: true } });

    expect(configureCursorSdkNetwork(cursor, { CURSOR_SDK_USE_HTTP1_FOR_AGENT: "0" })).toBe(false);
    expect(cursor.configure).toHaveBeenLastCalledWith({ local: { useHttp1ForAgent: false } });
    expect(() => configureCursorSdkNetwork(cursor, {
      CURSOR_SDK_USE_HTTP1_FOR_AGENT: "sometimes"
    })).toThrow(/CURSOR_SDK_USE_HTTP1_FOR_AGENT must be one of/);
  });

  it("restricts agent creation to the MCP tool family so built-in tools cannot bypass client tools", () => {
    const input = {
      apiKey: "test-key",
      model: "composer-2.5",
      workingDirectory: "/tmp/project",
      clientTools: []
    };

    expect(localAgentCreateOptions(input).tools).toEqual(["mcp"]);
  });

  it("maps legacy fast aliases and Agent CLI bracket parameters to SDK params", () => {
    const input = {
      apiKey: "test-key",
      model: "composer-2.5-fast",
      workingDirectory: "/tmp/project",
      clientTools: []
    };

    expect(localAgentCreateOptions(input).model).toEqual({
      id: "composer-2.5",
      params: [{ id: "fast", value: "true" }]
    });
    expect(localAgentSendOptions({
      ...input,
      model: "auto-smart[mode=intelligence]"
    }).model).toEqual({
      id: "auto-smart",
      params: [{ id: "optimize_for", value: "intelligence" }]
    });
    expect(localAgentSendOptions({
      ...input,
      model: "claude-opus-4-8[context=1m,reasoning_effort=high,fast=false]"
    }).model).toEqual({
      id: "claude-opus-4-8",
      params: [
        { id: "context", value: "1m" },
        { id: "effort", value: "high" },
        { id: "fast", value: "false" }
      ]
    });
    expect(localAgentSendOptions({
      ...input,
      model: "claude-opus-5[1m]"
    }).model).toEqual({
      id: "claude-opus-5",
      params: [{ id: "context", value: "1m" }]
    });
  });

  it("preserves Grok 4.7 registry parameters when creating and continuing an agent", () => {
    const input = {
      apiKey: "test-key",
      model: "grok-4.7[context=500k,reasoning_effort=high,fast=false]",
      workingDirectory: "/tmp/project",
      clientTools: []
    };
    const model = {
      id: "grok-4.7",
      params: [
        { id: "context", value: "500k" },
        { id: "reasoning_effort", value: "high" },
        { id: "fast", value: "false" }
      ]
    };
    expect(localAgentCreateOptions(input).model).toEqual(model);
    expect(localAgentSendOptions(input).model).toEqual(model);
  });

});
