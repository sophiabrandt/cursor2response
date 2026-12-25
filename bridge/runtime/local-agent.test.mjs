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
  it("settles the pending run before a full replay with no incremental prompt", async () => {
    let settledResult;
    const oldAgent = {
      agentId: "agent-full-replay-old",
      close: vi.fn(),
      send: vi.fn()
    };
    const newAgent = finishedAgent("agent-full-replay-new", "Replayed answer");
    const createAgent = vi.spyOn(Agent, "create").mockResolvedValue(newAgent);
    const info = vi.spyOn(console, "info").mockImplementation(() => undefined);
    const warn = vi.spyOn(console, "warn").mockImplementation(() => undefined);
    const input = {
      apiKey: "cursor-test-key",
      model: "grok-4.6",
      workingDirectory: "/tmp/project",
      sessionKey: `full-replay-fallback-${crypto.randomUUID()}`,
      requestId: "request-full-replay-fallback",
      prompt: "complete transcript",
      incrementalPrompt: "complete transcript",
      hasIncrementalPrompt: false,
      clientTools: [],
      resumeToolResults: [],
      supersedePendingRun: false,
      supersededToolCallIds: [],
      fullReplay: true
    };
    const pending = createPendingAgentRun(
      agentCacheKey(input),
      { agent: oldAgent },
      "request-initial",
      input.sessionKey
    );
    pending.model = input.model;
    const result = parkPendingToolCall(pending, {
      callId: "sdk-call-full-replay",
      toolCall: { type: "read", args: { path: "README.md" } }
    });
    await waitForPendingAgentEvent(pending);
    const oldRun = {
      id: "run-full-replay-old",
      async *stream() {
        settledResult = await result;
      },
      wait: vi.fn().mockResolvedValue({ status: "cancelled", result: "" }),
      cancel: vi.fn().mockResolvedValue(undefined)
    };
    await attachPendingAgentRun(pending, oldRun);
    pending.completionPromise = consumePendingAgentRun(pending, oldRun);

    try {
      await expect(runLocalAgentBody(input)).resolves.toMatchObject({ text: "Replayed answer" });
      expect(settledResult).toMatchObject({
        isError: true,
        content: [{ type: "text", text: ABORTED_TOOL_RESULT_MESSAGE }]
      });
      expect(oldRun.cancel).toHaveBeenCalledOnce();
      expect(oldAgent.close).toHaveBeenCalledOnce();
      expect(newAgent.send).toHaveBeenCalledWith(
        "complete transcript",
        expect.objectContaining({ idempotencyKey: input.requestId })
      );
      const selection = info.mock.calls
        .map(([message]) => {
          try { return JSON.parse(message); } catch { return null; }
        })
        .find((record) => record?.event === "sdk_prompt_selected");
      expect(selection).toMatchObject({
        promptSource: "created-full",
        replayCause: "missing_incremental_prompt"
      });
      const settled = warn.mock.calls
        .map(([message]) => {
          try { return JSON.parse(message); } catch { return null; }
        })
        .find((record) => record?.event === "sdk_pending_run_settled_for_full_replay");
      expect(settled).toMatchObject({
        requestId: "request-full-replay-fallback",
        pendingRequestId: "request-initial",
        agentId: "agent-full-replay-old",
        runId: "run-full-replay-old"
      });
    } finally {
      warn.mockRestore();
      info.mockRestore();
      createAgent.mockRestore();
      newAgent.close();
    }
  });

  it("settles and annotates an aborted turn on the active Run", async () => {
    let settledResult;
    const agent = {
      agentId: "agent-interrupt-steer",
      close: vi.fn(),
      send: vi.fn()
    };
    const createAgent = vi.spyOn(Agent, "create").mockRejectedValue(new Error("must not create"));
    const bootstrap = "STABLE RESPONSES INSTRUCTIONS";
    const user = messageItem("user", "Inspect the service");
    const original = agentContextPrompt(bootstrap, [user]);
    const marker = messageItem("developer", "<turn_aborted>");
    const nextUser = messageItem("user", "Change direction");
    const current = agentContextPrompt(bootstrap, [user, marker, nextUser]);
    const input = {
      apiKey: "cursor-test-key",
      model: "grok-4.6",
      workingDirectory: "/tmp/project",
      sessionKey: `interrupt-steer-${crypto.randomUUID()}`,
      requestId: "request-interrupt-steer",
      ...current,
      incrementalPrompt: `${marker.prompt}\n${nextUser.prompt}`,
      clientTools: [],
      resumeToolResults: [],
      supersedePendingRun: true,
      supersedingTurnAborted: true,
      supersededToolCallIds: [],
      fullReplay: false
    };
    const pending = createPendingAgentRun(
      agentCacheKey(input),
      { agent },
      "request-initial",
      input.sessionKey,
      original.agentContext
    );
    pending.model = input.model;
    pending.transcriptItemHashes.push(transcriptHash(messageItem("assistant", "partial").value));
    const result = parkPendingToolCall(pending, {
      callId: "sdk-call-interrupted",
      toolCall: { type: "exec", args: { command: "old command" } }
    });
    const event = await waitForPendingAgentEvent(pending);
    input.supersededToolCallIds = [event.toolCalls[0].callId];
    const oldRun = {
      id: "run-interrupted",
      async *stream() {
        settledResult = await result;
      },
      wait: vi.fn().mockResolvedValue({ status: "finished", result: "" }),
      cancel: vi.fn().mockResolvedValue(undefined)
    };
    await attachPendingAgentRun(pending, oldRun);
    pending.completionPromise = consumePendingAgentRun(pending, oldRun);

    try {
      await expect(runLocalAgentBody(input)).resolves.toMatchObject({ status: "finished" });

      expect(settledResult).toMatchObject({
        isError: true,
        content: [{ type: "text", text: expect.stringContaining(ABORTED_TOOL_RESULT_MESSAGE) }]
      });
      expect(settledResult.content[0].text).toContain(
        `<user_interjection>\nINPUT:\n${input.incrementalPrompt}\n</user_interjection>`
      );
      expect(oldRun.cancel).not.toHaveBeenCalled();
      expect(agent.send).not.toHaveBeenCalled();
      expect(agent.close).not.toHaveBeenCalled();
      expect(createAgent).not.toHaveBeenCalled();
    } finally {
      createAgent.mockRestore();
      agent.close();
    }
  });

  it("accepts successive shape-A steers and annotates each actual batch once", async () => {
    const oldUsage = {
      inputTokens: 11,
      outputTokens: 2,
      cacheReadTokens: 1,
      cacheWriteTokens: 0,
      totalTokens: 13,
      reasoningTokens: 1
    };
    const agent = {
      agentId: "agent-drain-tool",
      close: vi.fn(),
      send: vi.fn()
    };
    const input = {
      apiKey: "cursor-test-key",
      model: "grok-4.6",
      workingDirectory: "/tmp/project",
      sessionKey: `drain-tool-${crypto.randomUUID()}`,
      requestId: "request-drain-tool",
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
    const firstResult = parkPendingToolCall(pending, {
      callId: "sdk-call-first",
      toolCall: { type: "read", args: { path: "README.md" } }
    });
    const firstEvent = await waitForPendingAgentEvent(pending);
    input.supersededToolCallIds = [firstEvent.toolCalls[0].callId];
    input.resumeToolResults = [{ callId: firstEvent.toolCalls[0].callId, output: "aborted" }];
    let settledFirst;
    let settledSecond;
    const oldRun = {
      id: "run-initial",
      async *stream() {
        settledFirst = await firstResult;
        const secondResult = parkPendingToolCall(pending, {
          callId: "sdk-call-second",
          toolCall: { type: "read", args: { path: "TODO.md" } }
        });
        settledSecond = await secondResult;
        yield { type: "usage", usage: oldUsage };
        yield { type: "assistant", message: { content: [{ type: "text", text: "Steered terminal" }] } };
      },
      wait: vi.fn().mockResolvedValue({ status: "finished", result: "" }),
      cancel: vi.fn()
    };
    await attachPendingAgentRun(pending, oldRun);
    pending.completionPromise = consumePendingAgentRun(pending, oldRun);

    const secondBatch = await runLocalAgentBody(input);

    expect(secondBatch).toMatchObject({
      status: "tool_call",
      toolCalls: [{ name: "read", arguments: { path: "TODO.md" } }]
    });
    expect(secondBatch.text).toBe("");
    expect(agent.send).not.toHaveBeenCalled();

    const finalOutput = await runLocalAgentBody({
      ...input,
      requestId: "request-newer-turn",
      incrementalPrompt: "A newer user turn",
      resumeToolResults: [],
      supersedePendingRun: true,
      supersededToolCallIds: [secondBatch.toolCalls[0].callId]
    });
    expect(agent.send).not.toHaveBeenCalled();
    expect(settledFirst).toContain("<user_interjection>\nNew user turn\n</user_interjection>");
    expect(settledSecond).toMatchObject({
      isError: true,
      content: [{ type: "text", text: expect.stringContaining(
        "<user_interjection>\nA newer user turn\n</user_interjection>"
      ) }]
    });
    expect(`${settledFirst}\n${settledSecond.content[0].text}`.match(/<user_interjection>/g)).toHaveLength(2);
    expect(finalOutput).toMatchObject({ text: "Steered terminal", usage: oldUsage });
  });

  it("annotates the actual synthetic batch when a shape-A steer names a stale batch", async () => {
    let settledCurrentResult;
    const agent = {
      agentId: "agent-mismatch",
      close: vi.fn(),
      send: vi.fn(async () => ({
        id: "run-follow-up",
        async *stream() {
          yield { type: "assistant", message: { content: [{ type: "text", text: "Follow-up complete" }] } };
        },
        wait: vi.fn().mockResolvedValue({ status: "finished", result: "" }),
        cancel: vi.fn()
      }))
    };
    const input = {
      apiKey: "cursor-test-key",
      model: "grok-4.6",
      workingDirectory: "/tmp/project",
      sessionKey: `mismatch-${crypto.randomUUID()}`,
      requestId: "request-mismatch",
      prompt: "full transcript",
      incrementalPrompt: "New user turn",
      clientTools: [],
      resumeToolResults: [{ callId: "call-from-another-run", output: "stale output" }],
      supersedePendingRun: true,
      supersededToolCallIds: ["call-from-another-run"],
      fullReplay: false
    };
    const pending = createPendingAgentRun(
      agentCacheKey(input),
      { agent },
      "request-initial",
      input.sessionKey
    );
    const result = parkPendingToolCall(pending, {
      callId: "sdk-call-current",
      toolCall: { type: "read", args: { path: "README.md" } }
    });
    await waitForPendingAgentEvent(pending);
    const oldRun = {
      id: "run-initial",
      async *stream() {
        settledCurrentResult = await result;
        yield { type: "assistant", message: { content: [{ type: "text", text: "Old turn complete" }] } };
      },
      wait: vi.fn().mockResolvedValue({ status: "finished", result: "" }),
      cancel: vi.fn()
    };
    await attachPendingAgentRun(pending, oldRun);
    pending.completionPromise = consumePendingAgentRun(pending, oldRun);
    const warn = vi.spyOn(console, "warn").mockImplementation(() => undefined);

    try {
      await expect(runLocalAgentBody(input)).resolves.toMatchObject({
        text: "Old turn complete",
        status: "finished"
      });
      expect(settledCurrentResult).toMatchObject({
        isError: true,
        content: [{ type: "text", text: expect.stringContaining(ABORTED_TOOL_RESULT_MESSAGE) }]
      });
      expect(settledCurrentResult.content[0].text).toContain(
        "<user_interjection>\nNew user turn\n</user_interjection>"
      );
      expect(settledCurrentResult).not.toEqual("stale output");
      expect(agent.send).not.toHaveBeenCalled();
      const recovery = warn.mock.calls
        .map(([message]) => {
          try { return JSON.parse(message); } catch { return null; }
        })
        .find((record) => record?.event === "sdk_superseding_turn_recovered_mismatched_pending");
      expect(recovery).toMatchObject({
        declaredCallIds: ["call-from-another-run"],
        suppliedResultCallIds: ["call-from-another-run"]
      });
      expect(recovery.pendingCallIds).toHaveLength(1);
    } finally {
      warn.mockRestore();
    }
  });

  it("rejects an empty declared superseding batch without settling the current batch", async () => {
    const agent = {
      agentId: "agent-empty-declared",
      close: vi.fn(),
      send: vi.fn()
    };
    const input = {
      apiKey: "cursor-test-key",
      model: "grok-4.6",
      workingDirectory: "/tmp/project",
      sessionKey: `empty-declared-${crypto.randomUUID()}`,
      requestId: "request-empty-declared",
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
    const result = parkPendingToolCall(pending, {
      callId: "sdk-call-current",
      toolCall: { type: "read", args: { path: "README.md" } }
    });
    const resultHandled = result.catch(() => undefined);
    await waitForPendingAgentEvent(pending);

    let observedError;
    try {
      await runLocalAgentBody(input);
    } catch (error) {
      observedError = error;
    }
    try {
      expect(observedError).toMatchObject({
        status: 409,
        code: "cursor_sdk_superseding_turn_mismatch"
      });
      expect(agent.send).not.toHaveBeenCalled();
      expect(pending.emitted.size).toBe(1);
    } finally {
      const cleanup = new Error("test cleanup");
      await failPendingAgentRun(pending, cleanup);
      await resultHandled;
    }
  });

  it("delivers queued shape-A turns with one merged send when the run ends before a barrier", async () => {
    const agent = {
      agentId: "agent-no-emitted",
      close: vi.fn(),
      send: vi.fn(async () => ({
        id: "run-follow-up",
        async *stream() {
          yield { type: "assistant", message: { content: [{ type: "text", text: "Follow-up complete" }] } };
        },
        wait: vi.fn().mockResolvedValue({ status: "finished", result: "" }),
        cancel: vi.fn()
      }))
    };
    const input = {
      apiKey: "cursor-test-key",
      model: "grok-4.6",
      workingDirectory: "/tmp/project",
      sessionKey: `no-emitted-${crypto.randomUUID()}`,
      requestId: "request-no-emitted",
      prompt: "full transcript",
      incrementalPrompt: "New user turn",
      clientTools: [],
      resumeToolResults: [],
      supersedePendingRun: true,
      supersededToolCallIds: ["call-stale"],
      fullReplay: false
    };
    const pending = createPendingAgentRun(
      agentCacheKey(input),
      { agent },
      "request-initial",
      input.sessionKey
    );
    pending.model = input.model;
    const oldRun = {
      id: "run-initial",
      async *stream() {
        yield { type: "assistant", message: { content: [{ type: "text", text: "Old terminal" }] } };
      },
      wait: vi.fn().mockResolvedValue({ status: "finished", result: "" }),
      cancel: vi.fn()
    };
    await attachPendingAgentRun(pending, oldRun);
    pending.completionPromise = consumePendingAgentRun(pending, oldRun);

    await expect(runLocalAgentBody(input)).resolves.toMatchObject({
      text: "Follow-up complete",
      status: "finished"
    });
    expect(agent.send).toHaveBeenCalledOnce();
    expect(agent.send).toHaveBeenCalledWith(
      "New user turn",
      expect.objectContaining({ idempotencyKey: input.requestId })
    );
    expect(oldRun.cancel).not.toHaveBeenCalled();
  });

  it("installs a terminal fallback run before admitting another send", async () => {
    const firstInput = {
      apiKey: "cursor-test-key",
      model: "grok-4.6",
      workingDirectory: "/tmp/project",
      sessionKey: `terminal-handoff-${crypto.randomUUID()}`,
      requestId: "request-first-terminal-steer",
      prompt: "full transcript",
      incrementalPrompt: "USER: First steer",
      clientTools: [],
      resumeToolResults: [],
      supersedePendingRun: true,
      supersedingTurnAborted: false,
      supersededToolCallIds: ["call-stale"],
      fullReplay: false
    };
    const secondInput = {
      ...firstInput,
      requestId: "request-second-terminal-steer",
      incrementalPrompt: "USER: Second steer"
    };
    let releaseOldRun;
    const oldRunGate = new Promise((resolve) => {
      releaseOldRun = resolve;
    });
    let releaseFirstSend;
    const firstSendGate = new Promise((resolve) => {
      releaseFirstSend = resolve;
    });
    let markFirstSendStarted;
    const firstSendStarted = new Promise((resolve) => {
      markFirstSendStarted = resolve;
    });
    let sendCount = 0;
    const finishedRun = (id, text) => ({
      id,
      async *stream() {
        yield { type: "assistant", message: { content: [{ type: "text", text }] } };
      },
      wait: vi.fn().mockResolvedValue({ status: "finished", result: "" }),
      cancel: vi.fn()
    });
    const agent = {
      agentId: "agent-terminal-handoff",
      close: vi.fn(),
      send: vi.fn(async () => {
        sendCount += 1;
        if (sendCount === 1) {
          markFirstSendStarted();
          await firstSendGate;
          return finishedRun("run-first-follow-up", "First follow-up complete");
        }
        return finishedRun("run-second-follow-up", "Second follow-up complete");
      })
    };
    const pending = createPendingAgentRun(
      agentCacheKey(firstInput),
      { agent },
      "request-initial",
      firstInput.sessionKey
    );
    pending.model = firstInput.model;
    const oldRun = {
      id: "run-initial",
      async *stream() {
        await oldRunGate;
        yield { type: "assistant", message: { content: [{ type: "text", text: "Old terminal" }] } };
      },
      wait: vi.fn().mockResolvedValue({ status: "finished", result: "" }),
      cancel: vi.fn()
    };
    await attachPendingAgentRun(pending, oldRun);
    pending.completionPromise = consumePendingAgentRun(pending, oldRun);

    const requestSignal = new AbortController().signal;
    let admitConcurrentRequest = false;
    let second;
    const signal = {
      get aborted() { return requestSignal.aborted; },
      get reason() { return requestSignal.reason; },
      addEventListener: (...args) => requestSignal.addEventListener(...args),
      removeEventListener: (...args) => requestSignal.removeEventListener(...args),
      throwIfAborted() {
        requestSignal.throwIfAborted();
        if (!admitConcurrentRequest) return;
        admitConcurrentRequest = false;
        second = runLocalAgentBody(secondInput);
      }
    };
    const first = runLocalAgentBody(firstInput, undefined, signal);
    const firstOutcome = first.catch((error) => error);
    await new Promise((resolve) => setImmediate(resolve));
    admitConcurrentRequest = true;
    releaseOldRun();
    await firstSendStarted;
    await new Promise((resolve) => setImmediate(resolve));

    expect(second).toBeDefined();
    expect(agent.send).toHaveBeenCalledOnce();
    releaseFirstSend();

    await expect(firstOutcome).resolves.toMatchObject({ code: "cursor_sdk_subscriber_replaced" });
    await expect(second).resolves.toMatchObject({
      text: "Second follow-up complete",
      status: "finished"
    });
    expect(agent.send).toHaveBeenCalledTimes(2);
    expect(agent.send.mock.calls.map(([prompt]) => prompt)).toEqual([
      "USER: First steer",
      "USER: Second steer"
    ]);
  });

  it("holds ordered inbox turns without a subscriber and deduplicates a content retry", async () => {
    let releaseOldRun;
    const oldRunGate = new Promise((resolve) => {
      releaseOldRun = resolve;
    });
    const agent = {
      agentId: "agent-held-inbox",
      close: vi.fn(),
      send: vi.fn(async () => ({
        id: "run-held-follow-up",
        async *stream() {
          yield { type: "assistant", message: { content: [{ type: "text", text: "Merged follow-up" }] } };
        },
        wait: vi.fn().mockResolvedValue({ status: "finished", result: "" }),
        cancel: vi.fn()
      }))
    };
    const baseInput = {
      apiKey: "cursor-test-key",
      model: "grok-4.6",
      workingDirectory: "/tmp/project",
      sessionKey: `held-inbox-${crypto.randomUUID()}`,
      requestId: "request-first-steer",
      prompt: "full transcript",
      incrementalPrompt: "USER: First steer",
      clientTools: [],
      resumeToolResults: [],
      supersedePendingRun: true,
      supersedingTurnAborted: false,
      supersededToolCallIds: ["call-stale"],
      fullReplay: false
    };
    const pending = createPendingAgentRun(
      agentCacheKey(baseInput),
      { agent },
      "request-initial",
      baseInput.sessionKey
    );
    pending.model = baseInput.model;
    const oldRun = {
      id: "run-held-old",
      async *stream() {
        await oldRunGate;
        yield { type: "assistant", message: { content: [{ type: "text", text: "Old terminal" }] } };
      },
      wait: vi.fn().mockResolvedValue({ status: "finished", result: "" }),
      cancel: vi.fn()
    };
    await attachPendingAgentRun(pending, oldRun);
    pending.completionPromise = consumePendingAgentRun(pending, oldRun);

    const first = runLocalAgentBody(baseInput);
    await new Promise((resolve) => setImmediate(resolve));
    const secondInput = {
      ...baseInput,
      requestId: "request-second-steer",
      incrementalPrompt: "USER: Second steer"
    };
    const second = runLocalAgentBody(secondInput);
    await expect(first).rejects.toMatchObject({ code: "cursor_sdk_subscriber_replaced" });
    await new Promise((resolve) => setImmediate(resolve));
    const detacher = attachPendingAgentSubscriber(pending, { requestId: "detacher" });
    detachPendingAgentSubscriber(detacher);
    releaseOldRun();
    await expect(second).rejects.toMatchObject({ code: "cursor_sdk_subscriber_replaced" });
    await pending.completionPromise;

    await expect(runLocalAgentBody({
      ...secondInput,
      requestId: "request-second-steer-retry"
    })).resolves.toMatchObject({ text: "Merged follow-up" });

    expect(agent.send).toHaveBeenCalledOnce();
    expect(agent.send).toHaveBeenCalledWith(
      "USER: First steer\n\nUSER: Second steer",
      expect.objectContaining({ idempotencyKey: "request-second-steer-retry" })
    );
    expect(oldRun.cancel).not.toHaveBeenCalled();
  });

  it.each([
    [
      "duplicate declared tool calls",
      (callId) => [callId, callId],
      (callId) => [{ callId, output: "aborted" }],
      "cursor_sdk_superseding_turn_mismatch"
    ],
    [
      "a supplied result for an unknown tool call",
      (callId) => [callId],
      () => [{ callId: "call-from-another-run", output: "wrong result" }],
      "cursor_sdk_tool_result_batch_mismatch"
    ],
    [
      "duplicate supplied tool results",
      (callId) => [callId],
      (callId) => [
        { callId, output: "first result" },
        { callId, output: "second result" }
      ],
      "cursor_sdk_tool_result_batch_mismatch"
    ]
  ])("rejects %s", async (_name, declaredCallIds, suppliedResults, expectedCode) => {
    const agent = {
      agentId: "agent-extra-call",
      close: vi.fn(),
      send: vi.fn(async () => ({
        id: "run-follow-up",
        async *stream() {
          yield { type: "assistant", message: { content: [{ type: "text", text: "unexpected" }] } };
        },
        wait: vi.fn().mockResolvedValue({ status: "finished", result: "" }),
        cancel: vi.fn()
      }))
    };
    const input = {
      apiKey: "cursor-test-key",
      model: "grok-4.6",
      workingDirectory: "/tmp/project",
      sessionKey: `extra-call-${crypto.randomUUID()}`,
      requestId: "request-extra-call",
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
    const result = parkPendingToolCall(pending, {
      callId: "sdk-call-current",
      toolCall: { type: "read", args: { path: "README.md" } }
    });
    const event = await waitForPendingAgentEvent(pending);
    const currentCallId = event.toolCalls[0].callId;
    input.supersededToolCallIds = declaredCallIds(currentCallId);
    input.resumeToolResults = suppliedResults(currentCallId);
    const oldRun = {
      id: "run-initial",
      async *stream() {
        await result;
        yield { type: "assistant", message: { content: [{ type: "text", text: "old" }] } };
      },
      wait: vi.fn().mockResolvedValue({ status: "finished", result: "" }),
      cancel: vi.fn()
    };
    await attachPendingAgentRun(pending, oldRun);
    pending.completionPromise = consumePendingAgentRun(pending, oldRun);
    pending.completionPromise.catch(() => undefined);

    await expect(runLocalAgentBody(input)).rejects.toMatchObject({
      status: 409,
      code: expectedCode
    });
    expect(agent.send).not.toHaveBeenCalled();

    const cleanup = new Error("test cleanup");
    await failPendingAgentRun(pending, cleanup);
    await expect(result).rejects.toBe(cleanup);
  });

  it("fails compacted runs and cancels an already attached SDK run once", async () => {
    const close = vi.fn();
    const cancel = vi.fn().mockResolvedValue(undefined);
    const pending = createPendingAgentRun(
      agentCacheKey({
        apiKey: "cursor-test-key",
        model: "grok-4.6",
        workingDirectory: "/tmp/project",
        sessionKey: "session-compact-attached"
      }),
      { agent: { agentId: "agent-compact-attached", close } },
      "request-compact-attached",
      "session-compact-attached"
    );
    pending.model = "grok-4.6";
    await attachPendingAgentRun(pending, { id: "run-compact-attached", cancel });

    await handleCursorSdkDelta(pending, { update: { type: "summary-started" } });
    await handleCursorSdkDelta(pending, { update: { type: "summary", summary: "compacted context" } });
    await handleCursorSdkDelta(pending, { update: { type: "summary-completed" } });
    await handleCursorSdkDelta(pending, { update: { type: "summary-started" } });

    expect(pending.terminalError).toMatchObject({
      status: 413,
      code: "cursor_sdk_context_compacted",
      contextRetrySafe: true
    });
    expect(cancel).toHaveBeenCalledOnce();
    expect(close).toHaveBeenCalledOnce();
    await expect(waitForPendingAgentEvent(pending)).rejects.toBe(pending.terminalError);
  });

  it("preserves compact failure when summary-started arrives before run attachment", async () => {
    const close = vi.fn();
    const cancel = vi.fn().mockResolvedValue(undefined);
    const pending = createPendingAgentRun(
      agentCacheKey({
        apiKey: "cursor-test-key",
        model: "grok-4.6",
        workingDirectory: "/tmp/project",
        sessionKey: "session-compact-before-attach"
      }),
      { agent: { agentId: "agent-compact-before-attach", close } },
      "request-compact-before-attach",
      "session-compact-before-attach"
    );
    pending.model = "grok-4.6";

    await handleCursorSdkDelta(pending, { update: { type: "summary-started" } });
    const compactError = pending.terminalError;
    await handleCursorSdkDelta(pending, { update: { type: "summary-completed" } });

    await expect(attachPendingAgentRun(pending, {
      id: "run-compact-before-attach",
      cancel
    })).rejects.toBe(compactError);
    expect(compactError).toMatchObject({
      status: 413,
      code: "cursor_sdk_context_compacted",
      contextRetrySafe: false
    });
    expect(cancel).toHaveBeenCalledOnce();
    expect(close).toHaveBeenCalledOnce();
  });

  it.each(["cancel", "dispose"])("does not authorize context retry when %s fails", async (phase) => {
    const failure = () => Promise.reject(new Error("cleanup failure"));
    const agent = { agentId: `agent-cleanup-${phase}`, close: vi.fn(),
      [Symbol.asyncDispose]: phase === "dispose" ? failure : vi.fn().mockResolvedValue(undefined) };
    const pending = createPendingAgentRun(agentCacheKey({ apiKey: "key", model: "grok-4.6",
      workingDirectory: "/tmp/project", sessionKey: `cleanup-${phase}` }), { agent },
      `request-cleanup-${phase}`, `cleanup-${phase}`);
    pending.model = "grok-4.6";
    await attachPendingAgentRun(pending, { id: `run-cleanup-${phase}`,
      cancel: phase === "cancel" ? failure : vi.fn().mockResolvedValue(undefined) });
    await handleCursorSdkDelta(pending, { update: { type: "summary-started" } });
    await pending.terminalError.contextRecoveryBarrier;
    expect(openAiError(pending.terminalError).error).toMatchObject({ code: "cursor_sdk_context_compacted", contextRetrySafe: false });
  });

  it("passes a per-send SDK delta callback only when one is provided", () => {
    const input = {
      model: "grok-4.6",
      clientTools: []
    };
    const onDelta = vi.fn();

    expect(localAgentSendOptions(input)).not.toHaveProperty("onDelta");
    expect(localAgentSendOptions(input, { onDelta }).onDelta).toBe(onDelta);
  });

  it("refreshes the idle deadline on progress without extending the hard deadline", async () => {
    vi.useFakeTimers();
    const requestId = `request-deadline-${crypto.randomUUID()}`;
    const lifecycle = openAgentRequestLifecycle(requestId, undefined, undefined, {
      idleTimeoutMs: 100,
      maxTimeoutMs: 250
    });
    try {
      await vi.advanceTimersByTimeAsync(90);
      lifecycle.touch();
      await vi.advanceTimersByTimeAsync(90);
      lifecycle.touch();
      await vi.advanceTimersByTimeAsync(69);
      expect(lifecycle.signal.aborted).toBe(false);

      await vi.advanceTimersByTimeAsync(1);

      expect(lifecycle.signal.aborted).toBe(true);
      expect(lifecycle.signal.reason).toMatchObject({
        status: 504,
        code: "cursor_sdk_timeout"
      });
    } finally {
      lifecycle.close();
      vi.useRealTimers();
    }
  });

  it("aborts a request that produces no SDK progress before the idle deadline", async () => {
    vi.useFakeTimers();
    const requestId = `request-idle-${crypto.randomUUID()}`;
    const lifecycle = openAgentRequestLifecycle(requestId, undefined, undefined, {
      idleTimeoutMs: 100,
      maxTimeoutMs: 250
    });
    try {
      await vi.advanceTimersByTimeAsync(100);

      expect(lifecycle.signal.aborted).toBe(true);
      expect(lifecycle.signal.reason).toMatchObject({
        status: 504,
        code: "cursor_sdk_idle_timeout"
      });
    } finally {
      lifecycle.close();
      vi.useRealTimers();
    }
  });

  it("does not cancel another request that shares the same agent session", async () => {
    const cancel = vi.fn().mockResolvedValue(undefined);
    const close = vi.fn();
    const input = {
      apiKey: "cursor-test-key",
      model: "grok-4.6",
      workingDirectory: "/tmp/project",
      sessionKey: "shared-session",
      requestId: "request-a"
    };
    const pending = createPendingAgentRun(
      agentCacheKey(input),
      { agent: { agentId: "agent-shared", close } },
      input.requestId,
      input.sessionKey
    );
    pending.run = { id: "run-a", cancel };
    const lifecycleA = openAgentRequestLifecycle(input.requestId);
    const unbindAbort = bindPendingAgentRunAbort(pending, lifecycleA.signal);

    expect(await cancelAgentRequest("request-b", new Error("cancel B"))).toBe(false);
    expect(pending.terminalError).toBeNull();
    expect(cancel).not.toHaveBeenCalled();
    expect(close).not.toHaveBeenCalled();

    const lifecycleB = openAgentRequestLifecycle("request-b");
    expect(lifecycleB.signal.aborted).toBe(true);
    lifecycleB.close();

    const cleanupError = new Error("test cleanup");
    await failPendingAgentRun(pending, cleanupError, { cancelRun: true });
    unbindAbort();
    lifecycleA.close();
  });

});
