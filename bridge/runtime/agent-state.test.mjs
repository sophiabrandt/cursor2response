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
} from "../server.mjs";

const bridgeScriptPath = fileURLToPath(new URL("../server.mjs", import.meta.url));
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
describe("Cursor SDK local-agent bridge", () => {
  it("preserves dirty replay attribution without an incremental prompt", async () => {
    const input = {
      apiKey: "cursor-test-key",
      model: "grok-4.6",
      workingDirectory: "/tmp/project",
      sessionKey: `dirty-full-replay-${crypto.randomUUID()}`,
      requestId: "request-dirty-full-replay",
      prompt: "full transcript",
      incrementalPrompt: "full transcript",
      hasIncrementalPrompt: false,
      clientTools: [],
      resumeToolResults: [],
      supersedePendingRun: false,
      supersededToolCallIds: [],
      fullReplay: false
    };
    seedPersistedAgentState(input, { dirty: true });
    const agent = finishedAgent("agent-dirty-full-replay");
    const createAgent = vi.spyOn(Agent, "create").mockResolvedValue(agent);
    const info = vi.spyOn(console, "info").mockImplementation(() => undefined);

    try {
      await expect(runLocalAgentBody(input)).resolves.toMatchObject({ text: "done" });
      const selection = info.mock.calls
        .map(([message]) => {
          try { return JSON.parse(message); } catch { return null; }
        })
        .find((record) => record?.event === "sdk_prompt_selected");
      expect(selection).toMatchObject({
        promptSource: "created-full",
        replayCause: "agent_state_dirty"
      });
    } finally {
      info.mockRestore();
      createAgent.mockRestore();
      agent.close();
    }
  });

  it("does not append the recovery suffix to a first-ever full prompt", async () => {
    const input = {
      apiKey: "cursor-test-key",
      model: "grok-4.6",
      workingDirectory: "/tmp/project",
      sessionKey: `first-turn-${crypto.randomUUID()}`,
      requestId: "request-first-turn",
      prompt: "first full prompt",
      incrementalPrompt: "first full prompt",
      hasIncrementalPrompt: false,
      clientTools: [],
      resumeToolResults: [],
      supersedePendingRun: false,
      supersededToolCallIds: [],
      fullReplay: true
    };
    const agent = finishedAgent("agent-first-turn");
    const resumeAgent = vi.spyOn(Agent, "resume").mockRejectedValue(new Error("must not resume"));
    const createAgent = vi.spyOn(Agent, "create").mockResolvedValue(agent);
    const info = vi.spyOn(console, "info").mockImplementation(() => undefined);

    try {
      await expect(runLocalAgentBody(input)).resolves.toMatchObject({ text: "done" });
      expect(resumeAgent).not.toHaveBeenCalled();
      expect(agent.send).toHaveBeenCalledWith(
        "first full prompt",
        expect.objectContaining({ idempotencyKey: input.requestId })
      );
      expect(info.mock.calls
        .map(([message]) => {
          try { return JSON.parse(message); } catch { return null; }
        })
        .find((record) => record?.event === "sdk_prompt_selected")).toMatchObject({
          promptSource: "created-full",
          replayCause: "first_turn"
        });
    } finally {
      info.mockRestore();
      resumeAgent.mockRestore();
      createAgent.mockRestore();
      agent.close();
    }
  });

  it("leaves a failed run dirty and non-resumable", async () => {
    const input = {
      apiKey: "cursor-test-key",
      model: "grok-4.6",
      workingDirectory: "/tmp/project",
      sessionKey: `failed-run-${crypto.randomUUID()}`,
      requestId: "request-failed-run",
      prompt: "full transcript",
      incrementalPrompt: "latest user turn",
      hasIncrementalPrompt: true,
      clientTools: [],
      resumeToolResults: [],
      supersedePendingRun: false,
      supersededToolCallIds: [],
      fullReplay: false
    };
    const failure = new Error("SDK send failed");
    const agent = {
      agentId: "agent-failed-run",
      close: vi.fn(),
      send: vi.fn().mockRejectedValue(failure)
    };
    const createAgent = vi.spyOn(Agent, "create").mockResolvedValue(agent);

    try {
      await expect(runLocalAgentBody(input)).rejects.toBe(failure);
      expect(JSON.parse(readFileSync(persistedAgentStatePath(input), "utf8"))).toMatchObject({
        sdkAgentId: "agent-failed-run",
        model: input.model,
        dirty: true
      });
      expect(agent.close).toHaveBeenCalledOnce();
    } finally {
      createAgent.mockRestore();
    }
  });

  it("invalidates stale clean state when dirty persistence fails", async () => {
    const input = {
      apiKey: "cursor-test-key",
      model: "model-a",
      workingDirectory: "/tmp/project",
      sessionKey: `failed-state-write-${crypto.randomUUID()}`,
      requestId: "request-failed-state-write",
      clientTools: [],
      resumeToolResults: [],
      supersedePendingRun: false,
      supersededToolCallIds: [],
      fullReplay: false
    };
    const previousContext = agentContextPrompt("STABLE BOOTSTRAP", [messageItem("user", "one")]);
    const currentContext = agentContextPrompt("STABLE BOOTSTRAP", [
      messageItem("user", "one"),
      messageItem("user", "two")
    ]);
    seedPersistedAgentState(input, {
      version: 3,
      bootstrapFingerprint: previousContext.agentContext.bootstrapFingerprint,
      transcriptItemHashes: previousContext.agentContext.transcriptItemHashes,
      provisionalTranscriptItemHashes: previousContext.agentContext.transcriptItemHashes
    });
    const pending = createPendingAgentRun(
      agentCacheKey(input),
      { agent: { agentId: "agent-failed-state-write", close: vi.fn() } },
      input.requestId,
      input.sessionKey
    );
    pending.model = input.model;
    const failure = new Error("SDK run failed");
    fsPromiseTestHooks.failAgentStateWrites = true;
    try {
      await failPendingAgentRun(pending, failure);
    } finally {
      fsPromiseTestHooks.failAgentStateWrites = false;
    }

    expect(() => statSync(persistedAgentStatePath(input))).toThrow();

    const resumedAgent = vi.spyOn(Agent, "resume").mockRejectedValue(new Error("must not resume"));
    const replacement = finishedAgent("agent-after-failed-state-write");
    const createdAgent = vi.spyOn(Agent, "create").mockResolvedValue(replacement);
    try {
      await runLocalAgentBody({
        ...input,
        requestId: "request-after-failed-state-write",
        ...currentContext,
        incrementalPrompt: "USER: two",
        hasIncrementalPrompt: true
      });
      expect(resumedAgent).not.toHaveBeenCalled();
      expect(createdAgent).toHaveBeenCalledOnce();
    } finally {
      resumedAgent.mockRestore();
      createdAgent.mockRestore();
      replacement.close();
    }
  });

  it("does not let a failed run's late completion overwrite replacement state", async () => {
    const input = {
      apiKey: "cursor-test-key",
      model: "grok-4.6",
      workingDirectory: "/tmp/project",
      sessionKey: `late-completion-${crypto.randomUUID()}`,
      requestId: "request-late-completion",
      prompt: "full transcript",
      incrementalPrompt: "latest user turn",
      hasIncrementalPrompt: true,
      clientTools: [],
      resumeToolResults: [],
      supersedePendingRun: false,
      supersededToolCallIds: [],
      fullReplay: false
    };
    const agent = { agentId: "agent-old", close: vi.fn() };
    const pending = createPendingAgentRun(
      agentCacheKey(input),
      { agent },
      input.requestId,
      input.sessionKey
    );
    pending.model = input.model;
    let markStreamStarted;
    const streamStarted = new Promise((resolve) => {
      markStreamStarted = resolve;
    });
    let releaseStream;
    const streamRelease = new Promise((resolve) => {
      releaseStream = resolve;
    });
    const run = {
      id: "run-old",
      async *stream() {
        markStreamStarted();
        await streamRelease;
      },
      wait: vi.fn().mockResolvedValue({ status: "finished", result: "old result" }),
      cancel: vi.fn()
    };
    seedPersistedAgentState(input, { sdkAgentId: agent.agentId, dirty: true });
    const completion = consumePendingAgentRun(pending, run);
    await streamStarted;

    await failPendingAgentRun(pending, new Error("request cancelled"));
    seedPersistedAgentState(input, { sdkAgentId: "agent-replacement", dirty: true });
    releaseStream();
    await completion;

    expect(JSON.parse(readFileSync(persistedAgentStatePath(input), "utf8"))).toMatchObject({
      sdkAgentId: "agent-replacement",
      dirty: true
    });
  });

  it("keeps the cached agent when a supersede candidate has no pending owner", async () => {
    const run = (id, text) => ({
      id,
      async *stream() {
        yield { type: "assistant", message: { content: [{ type: "text", text }] } };
      },
      wait: vi.fn().mockResolvedValue({ status: "finished", result: "" }),
      cancel: vi.fn()
    });
    const firstAgent = {
      agentId: "agent-completed-history",
      close: vi.fn(),
      send: vi.fn()
        .mockResolvedValueOnce(run("run-completed-history", "Earlier final"))
        .mockResolvedValueOnce(run("run-incremental-follow-up", "New final"))
    };
    const createAgent = vi.spyOn(Agent, "create").mockResolvedValue(firstAgent);
    const sessionKey = `completed-history-${crypto.randomUUID()}`;
    const baseInput = {
      apiKey: "cursor-test-key",
      model: "grok-4.6",
      workingDirectory: "/tmp/project",
      sessionKey,
      requestId: "request-completed-history",
      prompt: "Earlier full transcript",
      incrementalPrompt: "",
      clientTools: [],
      resumeToolResults: [],
      supersedePendingRun: false,
      supersededToolCallIds: [],
      fullReplay: false
    };

    try {
      await expect(runLocalAgentBody(baseInput)).resolves.toMatchObject({ text: "Earlier final" });
      await expect(runLocalAgentBody({
        ...baseInput,
        requestId: "request-new-user",
        prompt: "Completed transcript followed by a new user turn",
        incrementalPrompt: "ASSISTANT: Earlier final\nUSER: New turn",
        resumeToolResults: [{ callId: "call-already-completed", output: "done" }],
        supersedePendingRun: true,
        supersededToolCallIds: ["call-already-completed"]
      })).resolves.toMatchObject({ text: "New final" });

      expect(firstAgent.close).not.toHaveBeenCalled();
      expect(createAgent).toHaveBeenCalledOnce();
      expect(firstAgent.send).toHaveBeenNthCalledWith(
        2,
        "ASSISTANT: Earlier final\nUSER: New turn",
        expect.objectContaining({ idempotencyKey: "request-new-user" })
      );
    } finally {
      createAgent.mockRestore();
      firstAgent.close();
    }
  });

  it("annotates a shape-A steer on the final result while preserving supplied siblings", async () => {
    const order = [];
    const oldUsage = {
      inputTokens: 10,
      outputTokens: 3,
      cacheReadTokens: 1,
      cacheWriteTokens: 0,
      totalTokens: 13
    };
    const agent = {
      agentId: "agent-two-phase",
      close: vi.fn(),
      send: vi.fn()
    };
    const input = {
      apiKey: "cursor-test-key",
      model: "grok-4.6",
      workingDirectory: "/tmp/project",
      sessionKey: `two-phase-${crypto.randomUUID()}`,
      requestId: "request-two-phase",
      prompt: "full transcript",
      incrementalPrompt: "New user turn",
      clientTools: [],
      resumeToolResults: [],
      supersedePendingRun: true,
      supersededToolCallIds: [],
      fullReplay: false
    };
    const pending = createPendingAgentRun(
      agentCacheKey(input),
      { agent },
      "request-initial",
      input.sessionKey
    );
    const suppliedToolResult = parkPendingToolCall(pending, {
      callId: "sdk-call-supplied",
      toolCall: { type: "read", args: { path: "README.md" } }
    });
    const missingToolResult = parkPendingToolCall(pending, {
      callId: "sdk-call-missing",
      toolCall: { type: "read", args: { path: "TODO.md" } }
    });
    const toolEvent = await waitForPendingAgentEvent(pending);
    input.supersededToolCallIds = toolEvent.toolCalls.map((call) => call.callId);
    input.resumeToolResults = [{ callId: toolEvent.toolCalls[0].callId, output: "README contents" }];
    const oldRun = {
      id: "run-initial",
      async *stream() {
        const [supplied, missing] = await Promise.all([suppliedToolResult, missingToolResult]);
        order.push(`supplied:${supplied}`);
        order.push(`missing:${missing.isError}:${missing.content[0].text}`);
        yield { type: "usage", usage: oldUsage };
        yield { type: "assistant", message: { content: [{ type: "text", text: "Old turn complete" }] } };
      },
      wait: vi.fn().mockResolvedValue({ status: "finished", result: "" }),
      cancel: vi.fn()
    };
    await attachPendingAgentRun(pending, oldRun);
    pending.completionPromise = consumePendingAgentRun(pending, oldRun);

    const output = await runLocalAgentBody(input);

    expect(output).toMatchObject({
      text: "Old turn complete",
      status: "finished",
      usage: oldUsage
    });
    expect(order[0]).toBe("supplied:README contents");
    expect(order[1]).toContain(`missing:true:${ABORTED_TOOL_RESULT_MESSAGE}`);
    expect(order[1]).toContain("<user_interjection>\nNew user turn\n</user_interjection>");
    expect(order.join("\n").match(/<user_interjection>/g)).toHaveLength(1);
    expect(agent.send).not.toHaveBeenCalled();
  });

  it("recovers a dead client turn by annotating the actual batch", async () => {
    let settledResult;
    const agent = {
      agentId: "agent-dead-turn",
      close: vi.fn(),
      send: vi.fn()
    };
    const input = {
      apiKey: "cursor-test-key",
      model: "grok-4.6",
      workingDirectory: "/tmp/project",
      sessionKey: `dead-turn-${crypto.randomUUID()}`,
      requestId: "request-dead-turn",
      prompt: "full transcript with new user turn",
      incrementalPrompt: "USER: Recover this turn",
      hasIncrementalPrompt: true,
      clientTools: [],
      resumeToolResults: [],
      supersedePendingRun: false,
      supersededToolCallIds: [],
      fullReplay: false
    };
    const pending = createPendingAgentRun(
      agentCacheKey(input),
      { agent },
      "request-initial",
      input.sessionKey
    );
    pending.model = input.model;
    const result = parkPendingToolCall(pending, {
      callId: "sdk-call-dead-turn",
      toolCall: { type: "read", args: { path: "README.md" } }
    });
    await waitForPendingAgentEvent(pending);
    const oldRun = {
      id: "run-dead-turn",
      async *stream() {
        settledResult = await result;
        yield { type: "assistant", message: { content: [{ type: "text", text: "Recovered in place" }] } };
      },
      wait: vi.fn().mockResolvedValue({ status: "finished", result: "" }),
      cancel: vi.fn()
    };
    await attachPendingAgentRun(pending, oldRun);
    pending.completionPromise = consumePendingAgentRun(pending, oldRun);

    await expect(runLocalAgentBody(input)).resolves.toMatchObject({
      text: "Recovered in place",
      status: "finished"
    });
    expect(settledResult).toMatchObject({
      isError: true,
      content: [{ type: "text", text: expect.stringContaining(
        "<user_interjection>\nUSER: Recover this turn\n</user_interjection>"
      ) }]
    });
    expect(oldRun.cancel).not.toHaveBeenCalled();
    expect(agent.send).not.toHaveBeenCalled();
    expect(agent.close).not.toHaveBeenCalled();
  });

  it("creates a fresh Agent with the authoritative full prompt after subscriber abort", async () => {
    let releaseCancelledRun;
    const cancelledRunGate = new Promise((resolve) => {
      releaseCancelledRun = resolve;
    });
    const cancel = vi.fn(async () => releaseCancelledRun());
    const agent = {
      agentId: "agent-stop-resume",
      close: vi.fn(),
      send: vi.fn()
        .mockResolvedValueOnce({
          id: "run-before-stop",
          async *stream() {
            yield { type: "assistant", message: { content: [{ type: "text", text: "partial" }] } };
            await cancelledRunGate;
          },
          wait: vi.fn().mockResolvedValue({ status: "cancelled", result: "" }),
          cancel
        })
    };
    const replacementAgent = finishedAgent("agent-stop-resume-replacement", "resumed");
    const createAgent = vi.spyOn(Agent, "create")
      .mockResolvedValueOnce(agent)
      .mockResolvedValueOnce(replacementAgent);
    const info = vi.spyOn(console, "info").mockImplementation(() => undefined);
    const controller = new AbortController();
    const sessionKey = `stop-resume-${crypto.randomUUID()}`;
    const input = {
      apiKey: "cursor-test-key",
      model: "grok-4.6",
      workingDirectory: "/tmp/project",
      sessionKey,
      requestId: "request-before-stop",
      prompt: "full transcript",
      incrementalPrompt: "full transcript",
      hasIncrementalPrompt: false,
      clientTools: [],
      resumeToolResults: [],
      supersedePendingRun: false,
      supersededToolCallIds: [],
      fullReplay: true
    };
    const cancellation = new Error("client stopped the turn");

    try {
      const stopped = runLocalAgentBody(input, undefined, controller.signal);
      await vi.waitFor(() => expect(agent.send).toHaveBeenCalledOnce());
      controller.abort(cancellation);
      await expect(stopped).rejects.toBe(cancellation);

      await expect(runLocalAgentBody({
        ...input,
        requestId: "request-after-stop",
        prompt: "full transcript with follow-up",
        incrementalPrompt: "USER: Continue from here",
        hasIncrementalPrompt: true,
        fullReplay: false
      })).resolves.toMatchObject({ text: "resumed", status: "finished" });

      expect(createAgent).toHaveBeenCalledTimes(2);
      expect(cancel).toHaveBeenCalledOnce();
      expect(agent.close).toHaveBeenCalledOnce();
      expect(agent.send).toHaveBeenCalledOnce();
      expect(replacementAgent.send).toHaveBeenCalledWith(
        expect.stringMatching(/^full transcript with follow-up\n\n\[cursor2response recovery\]/),
        expect.objectContaining({ idempotencyKey: "request-after-stop" })
      );
      const selections = info.mock.calls
        .map(([message]) => {
          try { return JSON.parse(message); } catch { return null; }
        })
        .filter((record) => record?.event === "sdk_prompt_selected");
      expect(selections.at(-1)).toMatchObject({
        promptSource: "created-full",
        replayCause: "agent_state_dirty"
      });
    } finally {
      info.mockRestore();
      createAgent.mockRestore();
      agent.close();
      replacementAgent.close();
    }
  });

  it("allows healthy independent Agent acquisitions in one executor group to overlap", async () => {
    const identity = `executor-concurrent-${crypto.randomUUID()}`;
    let releaseFirstAgent;
    const firstAgentGate = new Promise((resolve) => {
      releaseFirstAgent = resolve;
    });
    const firstAgent = finishedAgent("agent-concurrent-first", "first");
    const secondAgent = finishedAgent("agent-concurrent-second", "second");
    const createAgent = vi.spyOn(Agent, "create").mockImplementation(async (options) => {
      if (options.model.id === "model-first") {
        await firstAgentGate;
        return firstAgent;
      }
      if (options.model.id === "model-second") return secondAgent;
      throw new Error(`unexpected Agent.create for ${options.model.id}`);
    });
    const first = runLocalAgentBody(localAgentInput(identity, { model: "model-first" }));

    try {
      await vi.waitFor(() => expect(createAgent).toHaveBeenCalledOnce());
      const second = runLocalAgentBody(localAgentInput(identity, {
        model: "model-second",
        sessionKey: `session-${identity}-second`,
        requestId: `request-${identity}-second`
      }));
      await expect(second).resolves.toMatchObject({ text: "second" });
      expect(createAgent).toHaveBeenCalledTimes(2);
      expect(firstAgent.send).not.toHaveBeenCalled();

      releaseFirstAgent();
      await expect(first).resolves.toMatchObject({ text: "first" });
    } finally {
      releaseFirstAgent();
      createAgent.mockRestore();
      firstAgent.close();
      secondAgent.close();
    }
  });

  it("reuses an idle Agent across credential refresh intervals without full replay", async () => {
    const identity = `executor-native-refresh-idle-${crypto.randomUUID()}`;
    let now = 1_800_000_000_000;
    const cachedAgent = {
      ...finishedAgent("agent-native-refresh-idle", "continued"),
      [Symbol.asyncDispose]: vi.fn()
    };
    const createAgent = vi.spyOn(Agent, "create").mockResolvedValue(cachedAgent);
    const resumeAgent = vi.spyOn(Agent, "resume");
    const dateNow = vi.spyOn(Date, "now").mockImplementation(() => now);
    const info = vi.spyOn(console, "info").mockImplementation(() => undefined);
    const input = localAgentInput(identity);

    try {
      await expect(runLocalAgentBody(input)).resolves.toMatchObject({ text: "continued" });
      now += 4 * 60 * 60 * 1000;
      await expect(runLocalAgentBody({
        ...input,
        requestId: `${input.requestId}-follow-up`,
        prompt: "FULL TRANSCRIPT\nUSER: continue",
        incrementalPrompt: "USER: continue",
        hasIncrementalPrompt: true,
        fullReplay: false
      })).resolves.toMatchObject({ text: "continued" });

      expect(createAgent).toHaveBeenCalledOnce();
      expect(resumeAgent).not.toHaveBeenCalled();
      expect(cachedAgent.send).toHaveBeenCalledTimes(2);
      expect(cachedAgent.send).toHaveBeenLastCalledWith("USER: continue", expect.objectContaining({
        idempotencyKey: `${input.requestId}-follow-up`
      }));
      expect(cachedAgent[Symbol.asyncDispose]).not.toHaveBeenCalled();
      expect(cachedAgent.close).not.toHaveBeenCalled();
    } finally {
      info.mockRestore();
      dateNow.mockRestore();
      resumeAgent.mockRestore();
      createAgent.mockRestore();
      cachedAgent.close();
    }
  });

  it("allows tool continuation and a parallel session across a credential refresh boundary within the lease", async () => {
    const identity = `executor-native-refresh-active-${crypto.randomUUID()}`;
    let now = 1_800_000_000_000;
    let toolResult;
    const activeAgent = {
      agentId: "agent-native-refresh-active",
      close: vi.fn(),
      [Symbol.asyncDispose]: vi.fn(),
      send: vi.fn(async (_prompt, options) => {
        const result = options.local.customTools.read.execute(
          { path: "README.md" },
          { toolCallId: "sdk-call-native-refresh-active" }
        );
        return {
          id: "run-native-refresh-active",
          async *stream() {
            yield {
              type: "tool_call",
              call_id: "sdk-call-native-refresh-active",
              name: "read",
              status: "running",
              args: { path: "README.md" }
            };
            toolResult = await result;
            yield { type: "assistant", message: { content: [{ type: "text", text: "continued" }] } };
          },
          wait: vi.fn().mockResolvedValue({ status: "finished", result: "" }),
          cancel: vi.fn()
        };
      })
    };
    const parallelAgent = finishedAgent("agent-native-refresh-parallel", "parallel");
    const createAgent = vi.spyOn(Agent, "create")
      .mockResolvedValueOnce(activeAgent)
      .mockResolvedValueOnce(parallelAgent);
    const dateNow = vi.spyOn(Date, "now").mockImplementation(() => now);
    const info = vi.spyOn(console, "info").mockImplementation(() => undefined);
    const activeInput = localAgentInput(identity, {
      model: "model-active",
      clientTools: [{ name: "read", parameters: { type: "object" } }]
    });

    try {
      const toolOutput = await runLocalAgentBody(activeInput);
      now += 63 * 60 * 1000;
      await expect(runLocalAgentBody(localAgentInput(identity, {
        model: "model-parallel",
        sessionKey: `${activeInput.sessionKey}-parallel`,
        requestId: `${activeInput.requestId}-parallel`
      }))).resolves.toMatchObject({ text: "parallel" });

      expect(activeAgent[Symbol.asyncDispose]).not.toHaveBeenCalled();
      await expect(runLocalAgentBody({
        ...activeInput,
        requestId: `${activeInput.requestId}-result`,
        prompt: "FULL TRANSCRIPT\nTOOL RESULT: contents",
        incrementalPrompt: "TOOL RESULT: contents",
        hasIncrementalPrompt: true,
        fullReplay: false,
        resumeToolResults: [{
          callId: toolOutput.toolCalls[0].callId,
          output: "contents",
          isError: false
        }]
      })).resolves.toMatchObject({ text: "continued" });

      expect(toolResult).toBe("contents");
      expect(createAgent).toHaveBeenCalledTimes(2);
      expect(activeAgent.send).toHaveBeenCalledOnce();
      expect(parallelAgent.send).toHaveBeenCalledOnce();
      expect(activeAgent[Symbol.asyncDispose]).not.toHaveBeenCalled();
      expect(activeAgent.close).not.toHaveBeenCalled();
    } finally {
      info.mockRestore();
      dateNow.mockRestore();
      createAgent.mockRestore();
      activeAgent.close();
      parallelAgent.close();
    }
  });

  it("keeps a pending session independent from another session authentication failure and new admission", async () => {
    const identity = `executor-auth-isolation-${crypto.randomUUID()}`;
    let activeToolResult;
    const activeAgent = {
      agentId: "agent-auth-isolation-active",
      close: vi.fn(),
      [Symbol.asyncDispose]: vi.fn().mockResolvedValue(undefined),
      send: vi.fn(async (_prompt, options) => {
        const result = options.local.customTools.read.execute(
          { path: "README.md" },
          { toolCallId: "sdk-call-auth-isolation-active" }
        );
        return {
          id: "run-auth-isolation-active",
          async *stream() {
            yield {
              type: "tool_call",
              call_id: "sdk-call-auth-isolation-active",
              name: "read",
              status: "running",
              args: { path: "README.md" }
            };
            activeToolResult = await result;
            yield { type: "assistant", message: { content: [{ type: "text", text: "active done" }] } };
          },
          wait: vi.fn().mockResolvedValue({ status: "finished", result: "" }),
          cancel: vi.fn()
        };
      })
    };
    const authAgent = {
      agentId: "agent-auth-isolation-failed",
      close: vi.fn(),
      [Symbol.asyncDispose]: vi.fn().mockResolvedValue(undefined),
      send: vi.fn(async () => ({
        id: "run-auth-isolation-failed",
        async *stream() {
          yield { type: "status", status: "ERROR" };
        },
        wait: vi.fn().mockResolvedValue({
          status: "error",
          error: { message: "[unknown] Invalid User API Key", code: "cursor_sdk_error" }
        }),
        cancel: vi.fn().mockResolvedValue(undefined)
      }))
    };
    const parallelAgent = finishedAgent("agent-auth-isolation-parallel", "parallel");
    const agentsByModel = new Map([
      ["model-active", activeAgent],
      ["model-auth", authAgent],
      ["model-parallel", parallelAgent]
    ]);
    const createAgent = vi.spyOn(Agent, "create").mockImplementation(async (options) => {
      const agent = agentsByModel.get(options.model.id);
      if (!agent) throw new Error(`unexpected Agent.create for ${options.model.id}`);
      return agent;
    });
    const resumeAgent = vi.spyOn(Agent, "resume");
    const info = vi.spyOn(console, "info").mockImplementation(() => undefined);
    const warn = vi.spyOn(console, "warn").mockImplementation(() => undefined);
    const activeInput = localAgentInput(identity, {
      model: "model-active",
      clientTools: [{ name: "read", parameters: { type: "object" } }]
    });
    const authInput = localAgentInput(identity, {
      model: "model-auth",
      sessionKey: `${activeInput.sessionKey}-auth`,
      requestId: `${activeInput.requestId}-auth`
    });

    try {
      const toolOutput = await runLocalAgentBody(activeInput);
      const error = await runLocalAgentUnlocked(authInput).catch((failure) => failure);
      expect(error).toMatchObject({ message: "[unknown] Invalid User API Key" });
      expect(statusFromError(error)).toBe(401);
      expect(authAgent[Symbol.asyncDispose]).toHaveBeenCalledOnce();
      expect(authAgent.send).toHaveBeenCalledOnce();

      await expect(runLocalAgentUnlocked(localAgentInput(identity, {
        model: "model-parallel",
        sessionKey: `${activeInput.sessionKey}-parallel`,
        requestId: `${activeInput.requestId}-parallel`
      }))).resolves.toMatchObject({ text: "parallel" });
      expect(activeToolResult).toBeUndefined();
      expect(activeAgent[Symbol.asyncDispose]).not.toHaveBeenCalled();
      expect(activeAgent.close).not.toHaveBeenCalled();

      await expect(runLocalAgentBody({
        ...activeInput,
        requestId: `${activeInput.requestId}-result`,
        prompt: "FULL TRANSCRIPT\nTOOL RESULT: contents",
        incrementalPrompt: "TOOL RESULT: contents",
        hasIncrementalPrompt: true,
        fullReplay: false,
        resumeToolResults: [{
          callId: toolOutput.toolCalls[0].callId,
          output: "contents",
          isError: false
        }]
      })).resolves.toMatchObject({ text: "active done" });
      expect(activeToolResult).toBe("contents");
      expect(activeAgent.send).toHaveBeenCalledOnce();
      expect(activeAgent[Symbol.asyncDispose]).not.toHaveBeenCalled();
      expect(activeAgent.close).not.toHaveBeenCalled();
      expect(createAgent).toHaveBeenCalledTimes(3);
      expect(resumeAgent).not.toHaveBeenCalled();
    } finally {
      warn.mockRestore();
      info.mockRestore();
      resumeAgent.mockRestore();
      createAgent.mockRestore();
      activeAgent.close();
      parallelAgent.close();
    }
  });

  it.each(["send", "semantic run"])("awaits failed-Agent disposal and returns %s authentication failure without replay", async (failureSource) => {
    const identity = `executor-auth-terminal-${crypto.randomUUID()}`;
    let releaseDisposal;
    const disposalGate = new Promise((resolve) => {
      releaseDisposal = resolve;
    });
    const authAgent = {
      agentId: "agent-auth-terminal-failed",
      close: vi.fn(),
      [Symbol.asyncDispose]: vi.fn(() => disposalGate),
      send: vi.fn(async () => {
        if (failureSource === "send") {
          throw Object.assign(new Error("Missing or invalid authorization"), {
            name: "AuthenticationError",
            status: 401,
            isRetryable: false
          });
        }
        return {
          id: "run-auth-terminal-failed",
          async *stream() {
            yield { type: "status", status: "ERROR" };
          },
          wait: vi.fn().mockResolvedValue({
            status: "error",
            error: { message: "Missing or invalid authorization", code: "unauthorized" }
          }),
          cancel: vi.fn().mockResolvedValue(undefined)
        };
      })
    };
    const resumeAgent = vi.spyOn(Agent, "resume").mockResolvedValue(authAgent);
    const createAgent = vi.spyOn(Agent, "create").mockRejectedValue(new Error("Unexpected authentication replay"));
    const info = vi.spyOn(console, "info").mockImplementation(() => undefined);
    const warn = vi.spyOn(console, "warn").mockImplementation(() => undefined);
    const input = localAgentInput(identity, {
      prompt: "FULL TRANSCRIPT\nUSER: continue",
      incrementalPrompt: "USER: continue",
      hasIncrementalPrompt: true,
      fullReplay: false
    });
    seedPersistedAgentState(input, { sdkAgentId: authAgent.agentId });

    try {
      let settled = false;
      const failure = runLocalAgentUnlocked(input).then(
        (output) => {
          settled = true;
          return output;
        },
        (error) => {
          settled = true;
          return error;
        }
      );
      await vi.waitFor(() => expect(authAgent[Symbol.asyncDispose]).toHaveBeenCalledOnce());
      expect(settled).toBe(false);
      expect(resumeAgent).toHaveBeenCalledOnce();
      expect(createAgent).not.toHaveBeenCalled();
      releaseDisposal();
      const error = await failure;
      expect(error).toMatchObject({ message: "Missing or invalid authorization" });
      expect(statusFromError(error)).toBe(401);
      expect(resumeAgent).toHaveBeenCalledOnce();
      expect(createAgent).not.toHaveBeenCalled();
      expect(authAgent.send).toHaveBeenCalledOnce();
      expect(authAgent.send).toHaveBeenCalledWith("USER: continue", expect.objectContaining({
        idempotencyKey: input.requestId
      }));
      expect(authAgent.close).not.toHaveBeenCalled();
    } finally {
      releaseDisposal();
      warn.mockRestore();
      info.mockRestore();
      resumeAgent.mockRestore();
      createAgent.mockRestore();
    }
  });

  it("keeps public Composer aliases distinct before SDK model selection", () => {
    expect(normalizeModel("composer-2.5")).toBe("composer-2.5");
    expect(normalizeModel("composer-2.5-fast")).toBe("composer-2.5-fast");
    expect(normalizeModel("cursorapi/composer-2.5-fast")).toBe("composer-2.5-fast");
    expect(normalizeModel("composer-latest")).toBe("composer-2.5");
    expect(normalizeModel("auto")).toBe("auto");
    expect(normalizeModel("gpt-5.5")).toBe("gpt-5.5");
    expect(normalizeModel("cursor/claude-opus-4-8[context=1m,effort=high,fast=false]"))
      .toBe("claude-opus-4-8[context=1m,effort=high,fast=false]");
  });

});
