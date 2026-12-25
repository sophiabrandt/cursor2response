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
describe("Cursor SDK local-agent bridge", () => {
  it("rejects tool results when their pending SDK run no longer exists", () => {
    expect(() => requirePendingAgentRunForToolResults(undefined, [
      { callId: "call-missing", output: "done" }
    ])).toThrowError(expect.objectContaining({
      status: 409,
      code: "cursor_sdk_tool_result_unmatched"
    }));
    expect(() => requirePendingAgentRunForToolResults(undefined, [])).not.toThrow();
  });

  it("routes resumed SDK text events to the current request sink", async () => {
    let releaseResume;
    const resume = new Promise((resolve) => {
      releaseResume = resolve;
    });
    let markInitialTextReceived;
    const initialTextReceived = new Promise((resolve) => {
      markInitialTextReceived = resolve;
    });
    const run = {
      id: "run-stream-resume",
      async *stream() {
        yield {
          type: "assistant",
          message: { content: [{ type: "text", text: "before tool" }] }
        };
        markInitialTextReceived();
        await resume;
        yield {
          type: "assistant",
          message: { content: [{ type: "text", text: "after tool 1" }] }
        };
        yield {
          type: "assistant",
          message: { content: [{ type: "text", text: "after tool 2" }] }
        };
      },
      wait: vi.fn().mockResolvedValue({ status: "finished", result: "" })
    };
    const pending = createPendingAgentRun(
      `test-${crypto.randomUUID()}`,
      { agent: { agentId: "agent-test" } },
      "request-initial",
      "session-test"
    );
    const initialSink = vi.fn();
    const resumedSink = vi.fn();
    const initialSubscriber = attachPendingAgentSubscriber(pending, { eventSink: initialSink });

    const completion = consumePendingAgentRun(pending, run);
    await initialTextReceived;
    const resumedSubscriber = attachPendingAgentSubscriber(pending, { eventSink: resumedSink });
    releaseResume();
    await completion;

    expect(initialSink).toHaveBeenCalledTimes(1);
    expect(initialSink).toHaveBeenCalledWith(expect.objectContaining({ type: "text", text: "before tool" }));
    expect(resumedSink.mock.calls).toEqual([
      [expect.objectContaining({ type: "text", text: "after tool 1" })],
      [expect.objectContaining({ type: "text", text: "after tool 2" })]
    ]);
    detachPendingAgentSubscriber(initialSubscriber);
    detachPendingAgentSubscriber(resumedSubscriber);
    await waitForPendingAgentEvent(pending);
  });

  it("emits one reasoning item boundary per SDK thinking segment", async () => {
    const run = {
      id: "run-reasoning-segments",
      async *stream() {
        yield { type: "thinking", text: "Inspecting " };
        yield { type: "thinking", text: "the code" };
        yield { type: "thinking", text: "", thinking_duration_ms: 120 };
        yield { type: "assistant", message: { content: [{ type: "text", text: "First answer." }] } };
        yield { type: "thinking", text: "Checking again" };
        yield { type: "assistant", message: { content: [{ type: "text", text: " Final answer." }] } };
      },
      wait: vi.fn().mockResolvedValue({ status: "finished", result: "" })
    };
    const pending = createPendingAgentRun(
      `test-${crypto.randomUUID()}`,
      { agent: { agentId: "agent-reasoning-segments" } },
      "request-reasoning-segments",
      "session-reasoning-segments"
    );
    pending.emitReasoning = true;
    const eventSink = vi.fn();
    const subscriber = attachPendingAgentSubscriber(pending, { eventSink });

    await consumePendingAgentRun(pending, run);

    expect(eventSink.mock.calls).toEqual([
      [{ type: "reasoning", text: "Inspecting ", done: false }],
      [{ type: "reasoning", text: "the code", done: false }],
      [{ type: "reasoning", text: "", done: true, thinkingDurationMs: 120 }],
      [expect.objectContaining({ type: "text", text: "First answer." })],
      [{ type: "reasoning", text: "Checking again", done: false }],
      [{ type: "reasoning", text: "", done: true }],
      [expect.objectContaining({ type: "text", text: " Final answer." })]
    ]);
    detachPendingAgentSubscriber(subscriber);
  });

  it("does not expose SDK thinking when reasoning projection is disabled", async () => {
    const run = {
      id: "run-reasoning-disabled",
      async *stream() {
        yield { type: "thinking", text: "Private trace" };
        yield { type: "thinking", text: "", thinking_duration_ms: 20 };
        yield { type: "assistant", message: { content: [{ type: "text", text: "Answer" }] } };
      },
      wait: vi.fn().mockResolvedValue({ status: "finished", result: "" })
    };
    const pending = createPendingAgentRun(
      `test-${crypto.randomUUID()}`,
      { agent: { agentId: "agent-reasoning-disabled" } },
      "request-reasoning-disabled",
      "session-reasoning-disabled"
    );
    const eventSink = vi.fn();
    const subscriber = attachPendingAgentSubscriber(pending, { eventSink });

    await consumePendingAgentRun(pending, run);

    expect(eventSink).toHaveBeenCalledOnce();
    expect(eventSink).toHaveBeenCalledWith(expect.objectContaining({ type: "text", text: "Answer" }));
    detachPendingAgentSubscriber(subscriber);
  });

  it("treats every SDK stream event as request progress", async () => {
    const progressSink = vi.fn();
    const run = {
      id: "run-progress",
      async *stream() {
        yield { type: "thinking", text: "working" };
        yield {
          type: "assistant",
          message: { content: [{ type: "text", text: "still working" }] }
        };
      },
      wait: vi.fn().mockResolvedValue({ status: "finished", result: "done" })
    };
    const pending = createPendingAgentRun(
      `test-${crypto.randomUUID()}`,
      { agent: { agentId: "agent-progress" } },
      "request-progress",
      "session-progress"
    );
    const subscriber = attachPendingAgentSubscriber(pending, { progressSink });

    await consumePendingAgentRun(pending, run);

    expect(progressSink).toHaveBeenCalledTimes(2);
    detachPendingAgentSubscriber(subscriber);
  });

  it("fails closed when the SDK emits an unknown semantic event", async () => {
    const cancel = vi.fn().mockResolvedValue(undefined);
    const eventSink = vi.fn();
    const run = {
      id: "run-semantic-unknown",
      async *stream() {
        yield {
          type: "assistant",
          message: {
            content: [
              { type: "text", text: "must not escape" },
              { type: "future_semantic_block", value: "unknown" }
            ]
          }
        };
      },
      wait: vi.fn(),
      cancel
    };
    const pending = createPendingAgentRun(
      `test-${crypto.randomUUID()}`,
      { agent: { agentId: "agent-semantic-unknown", close: vi.fn() } },
      "request-semantic-unknown",
      "session-semantic-unknown"
    );
    pending.run = run;
    attachPendingAgentSubscriber(pending, { eventSink });

    await expect(consumePendingAgentRun(pending, run)).rejects.toMatchObject({
      status: 502,
      code: "sdk_semantic_unknown"
    });

    expect(eventSink).not.toHaveBeenCalled();
    expect(run.wait).not.toHaveBeenCalled();
    expect(cancel).toHaveBeenCalledTimes(1);
  });

  it("fails closed when terminal SDK status disagrees with Run.wait", async () => {
    const cancel = vi.fn().mockResolvedValue(undefined);
    const run = {
      id: "run-terminal-mismatch",
      async *stream() {
        yield { type: "status", status: "FINISHED" };
      },
      wait: vi.fn().mockResolvedValue({ status: "cancelled", result: "" }),
      cancel
    };
    const pending = createPendingAgentRun(
      `test-${crypto.randomUUID()}`,
      { agent: { agentId: "agent-terminal-mismatch", close: vi.fn() } },
      "request-terminal-mismatch",
      "session-terminal-mismatch"
    );
    pending.run = run;

    await expect(consumePendingAgentRun(pending, run)).rejects.toMatchObject({
      status: 502,
      code: "sdk_semantic_unknown"
    });

    expect(cancel).toHaveBeenCalledTimes(1);
  });

  it("fails closed when Run.wait returns malformed usage", async () => {
    const cancel = vi.fn().mockResolvedValue(undefined);
    const run = {
      id: "run-invalid-result-usage",
      async *stream() {},
      wait: vi.fn().mockResolvedValue({
        status: "finished",
        result: "done",
        usage: { inputTokens: 1 }
      }),
      cancel
    };
    const pending = createPendingAgentRun(
      `test-${crypto.randomUUID()}`,
      { agent: { agentId: "agent-invalid-result-usage", close: vi.fn() } },
      "request-invalid-result-usage",
      "session-invalid-result-usage"
    );
    pending.run = run;

    await expect(consumePendingAgentRun(pending, run)).rejects.toMatchObject({
      status: 502,
      code: "sdk_semantic_unknown"
    });

    expect(cancel).toHaveBeenCalledTimes(1);
  });

  it("coalesces the interleaved tool-call timing observed from the live SDK", async () => {
    vi.useFakeTimers();
    try {
      const pending = createPendingAgentRun(
        `test-${crypto.randomUUID()}`,
        { agent: { agentId: "agent-test" } },
        "request-test",
        "session-test"
      );
      pending.toolBatchDiscoveryMs = 500;
      pending.toolBatchGraceMs = 1000;
      const results = [];

      const park = (index) => {
        const callId = `sdk-call-${index}`;
        recordPendingToolCallStatus(pending, callId, "running");
        results.push(parkPendingToolCall(pending, {
          callId,
          toolCall: { type: "read", args: { path: `file-${index}.txt` } }
        }));
      };

      park(1);
      await vi.advanceTimersByTimeAsync(2);
      park(2);
      await vi.advanceTimersByTimeAsync(91);
      park(3);
      await vi.advanceTimersByTimeAsync(765);
      park(4);
      park(5);

      expect(pending.readyBatch).toBeNull();
      const eventPromise = waitForPendingAgentEvent(pending);
      await vi.advanceTimersByTimeAsync(999);
      expect(pending.readyBatch).toBeNull();
      await vi.advanceTimersByTimeAsync(1);

      const event = await eventPromise;
      expect(event.toolCalls).toHaveLength(5);
      resolvePendingToolResults(pending, event.toolCalls.map((toolCall, index) => ({
        callId: toolCall.callId,
        output: `result-${index + 1}`
      })));
      await expect(Promise.all(results)).resolves.toEqual([
        "result-1",
        "result-2",
        "result-3",
        "result-4",
        "result-5"
      ]);
    } finally {
      vi.useRealTimers();
    }
  });

  it("emits a single SDK callback after the discovery window", async () => {
    vi.useFakeTimers();
    try {
      const pending = createPendingAgentRun(
        `test-${crypto.randomUUID()}`,
        { agent: { agentId: "agent-test" } },
        "request-test",
        "session-test"
      );
      pending.toolBatchDiscoveryMs = 500;
      pending.toolBatchGraceMs = 1000;
      recordPendingToolCallStatus(pending, "sdk-call-1", "running");
      const result = parkPendingToolCall(pending, {
        callId: "sdk-call-1",
        toolCall: { type: "read", args: { path: "README.md" } }
      });
      const eventPromise = waitForPendingAgentEvent(pending);

      await vi.advanceTimersByTimeAsync(499);
      expect(pending.readyBatch).toBeNull();
      await vi.advanceTimersByTimeAsync(1);

      const event = await eventPromise;
      expect(event.toolCalls).toHaveLength(1);
      resolvePendingToolResults(pending, [{ callId: event.toolCalls[0].callId, output: "readme" }]);
      await expect(result).resolves.toBe("readme");
    } finally {
      vi.useRealTimers();
    }
  });

  it("switches to the multi-call quiet window when a second callback arrives", async () => {
    vi.useFakeTimers();
    try {
      const pending = createPendingAgentRun(
        `test-${crypto.randomUUID()}`,
        { agent: { agentId: "agent-test" } },
        "request-test",
        "session-test"
      );
      pending.toolBatchDiscoveryMs = 500;
      pending.toolBatchGraceMs = 1000;
      const results = [];
      const park = (index) => {
        const callId = `sdk-call-${index}`;
        recordPendingToolCallStatus(pending, callId, "running");
        results.push(parkPendingToolCall(pending, {
          callId,
          toolCall: { type: "read", args: { path: `file-${index}.txt` } }
        }));
      };

      park(1);
      await vi.advanceTimersByTimeAsync(365);
      park(2);
      const eventPromise = waitForPendingAgentEvent(pending);
      await vi.advanceTimersByTimeAsync(999);
      expect(pending.readyBatch).toBeNull();
      await vi.advanceTimersByTimeAsync(1);

      const event = await eventPromise;
      expect(event.toolCalls).toHaveLength(2);
      resolvePendingToolResults(pending, event.toolCalls.map((toolCall) => ({
        callId: toolCall.callId,
        output: toolCall.name
      })));
      await expect(Promise.all(results)).resolves.toEqual(["read", "read"]);
    } finally {
      vi.useRealTimers();
    }
  });

  it.each([false, true])("emits all expected concurrent SDK callbacks as one batch (trace failure: %s)", async (traceFailure) => {
    const info = vi.spyOn(console, "info").mockImplementation((message) => {
      const record = JSON.parse(message);
      if (traceFailure && record.event === "trajectory_output_content_chunk" && record.outputType === "commentary") {
        throw new Error("injected commentary trace write failure");
      }
    });
    try {
      const pending = createPendingAgentRun(
        `test-${crypto.randomUUID()}`,
        { agent: { agentId: "agent-test" } },
        "request-test",
        "session-test"
      );
      pending.segmentText = "I will inspect both files.";
      pending.expected.add("sdk-call-1");
      pending.expected.add("sdk-call-2");

      const firstResult = parkPendingToolCall(pending, {
        callId: "sdk-call-1",
        toolCall: { type: "read", args: { path: "README.md" } }
      });
      const secondResult = parkPendingToolCall(pending, {
        callId: "sdk-call-2",
        toolCall: { type: "read", args: { path: "package.json" } }
      });
      expect(pending.batchTimer).not.toBeNull();
      expect(pending.readyBatch).toBeNull();

      const event = await waitForPendingAgentEvent(pending);
      expect(event).toMatchObject({
        text: "I will inspect both files.",
        outputType: "commentary",
        toolCalls: [
          { name: "read", arguments: { path: "README.md" } },
          { name: "read", arguments: { path: "package.json" } }
        ]
      });
      if (traceFailure) {
        expect(event.outputID).toBeUndefined();
        expect(jsonLogRecords(info, "trajectory_observation_error")).toContainEqual(expect.objectContaining({
          scope: "output_recording",
          errorCode: "trace_output_record_failed"
        }));
      } else {
        expect(event.outputID).toMatch(/^output_[a-f0-9]{32}$/);
      }
      const firstCallId = event.toolCalls[0].callId;
      const secondCallId = event.toolCalls[1].callId;
      expect(firstCallId).toMatch(/^call_sdk_[a-f0-9]{32}_read$/);
      expect(firstCallId.length).toBeLessThanOrEqual(64);
      expect(secondCallId).not.toBe(firstCallId);
      resolvePendingToolResults(pending, [
        { callId: secondCallId, output: "package" },
        { callId: firstCallId, output: "readme" }
      ]);
      await expect(Promise.all([firstResult, secondResult])).resolves.toEqual(["readme", "package"]);
    } finally {
      info.mockRestore();
    }
  });

  it("replaces the active subscriber and re-delivers its unacknowledged tool batch", async () => {
    const cancel = vi.fn();
    const pending = createPendingAgentRun(
      `test-${crypto.randomUUID()}`,
      { agent: { agentId: "agent-test" } },
      "request-test",
      "session-test"
    );
    pending.run = { id: "run-subscriber-replacement", cancel };
    pending.expected.add("sdk-call-1");
    const firstWaiter = waitForPendingAgentEvent(pending);
    const firstOutcome = firstWaiter.catch((error) => error);
    const replacementWaiter = waitForPendingAgentEvent(pending);

    await expect(firstOutcome).resolves.toMatchObject({
      status: 499,
      code: "cursor_sdk_subscriber_replaced"
    });

    const result = parkPendingToolCall(pending, {
      callId: "sdk-call-1",
      toolCall: { type: "read", args: { path: "README.md" } }
    });
    expect(pending.batchTimer).not.toBeNull();
    const event = await replacementWaiter;
    expect(event).toMatchObject({
      toolCalls: [{ name: "read" }]
    });
    await expect(waitForPendingAgentEvent(pending)).resolves.toEqual(event);
    expect(cancel).not.toHaveBeenCalled();
    resolvePendingToolResults(pending, [{ callId: event.toolCalls[0].callId, output: "readme" }]);
    await expect(result).resolves.toBe("readme");
  });

  it("re-delivers terminal output until the subscriber acknowledges it", async () => {
    const pending = createPendingAgentRun(
      `test-${crypto.randomUUID()}`,
      { agent: { agentId: "agent-terminal-redelivery" } },
      "request-terminal-redelivery",
      "session-terminal-redelivery"
    );
    const run = {
      id: "run-terminal-redelivery",
      async *stream() {
        yield { type: "assistant", message: { content: [{ type: "text", text: "terminal answer" }] } };
      },
      wait: vi.fn().mockResolvedValue({ status: "finished", result: "" })
    };
    await attachPendingAgentRun(pending, run);
    await consumePendingAgentRun(pending, run);

    const first = await waitForPendingAgentEvent(pending);
    const reconnected = await waitForPendingAgentEvent(pending);

    expect(reconnected).toEqual(first);
    expect(acknowledgePendingAgentOutput(reconnected)).toBe(true);
    expect(acknowledgePendingAgentOutput(first)).toBe(false);
  });

  it("keeps anonymous parked callbacks distinct", async () => {
    const pending = createPendingAgentRun(
      `test-${crypto.randomUUID()}`,
      { agent: { agentId: "agent-test" } },
      "request-test",
      "session-test"
    );
    pending.toolBatchGraceMs = 0;
    const firstResult = parkPendingToolCall(pending, {
      toolCall: { type: "read", args: { path: "README.md" } }
    });
    const secondResult = parkPendingToolCall(pending, {
      toolCall: { type: "read", args: { path: "package.json" } }
    });

    expect(pending.parked).toHaveLength(2);
    await waitForPendingAgentEvent(pending);
    resolvePendingToolResults(pending, [{ output: "readme" }]);
    await waitForPendingAgentEvent(pending);
    resolvePendingToolResults(pending, [{ output: "package" }]);
    await expect(Promise.all([firstResult, secondResult])).resolves.toEqual(["readme", "package"]);
  });

  it("rejects result batches that do not match the emitted callback count", async () => {
    const pending = createPendingAgentRun(
      `test-${crypto.randomUUID()}`,
      { agent: { agentId: "agent-test" } },
      "request-test",
      "session-test"
    );
    expect(() => resolvePendingToolResults(pending, [{ output: "early" }])).toThrowError(
      expect.objectContaining({ code: "cursor_sdk_tool_result_unmatched" })
    );

    pending.expected.add("sdk-call-1");
    const result = parkPendingToolCall(pending, {
      callId: "sdk-call-1",
      toolCall: { type: "read", args: { path: "README.md" } }
    });
    const event = await waitForPendingAgentEvent(pending);
    expect(() => resolvePendingToolResults(pending, [
      { output: "first" },
      { output: "extra" }
    ])).toThrowError(expect.objectContaining({ code: "cursor_sdk_tool_result_batch_mismatch" }));

    resolvePendingToolResults(pending, [{ callId: event.toolCalls[0].callId, output: "readme" }]);
    await expect(result).resolves.toBe("readme");
  });

  it("routes an emitted result batch by external call ID instead of result order", async () => {
    const pending = createPendingAgentRun(
      `test-${crypto.randomUUID()}`,
      { agent: { agentId: "agent-test" } },
      "request-test",
      "session-test"
    );
    const firstResult = parkPendingToolCall(pending, {
      callId: "sdk-call-1",
      toolCall: { type: "read", args: { path: "README.md" } }
    });
    const secondResult = parkPendingToolCall(pending, {
      callId: "sdk-call-2",
      toolCall: { type: "read", args: { path: "package.json" } }
    });
    const entries = [...pending.parked.entries()];
    pending.emitted = new Set(entries.map(([key]) => key));

    expect(() => resolvePendingToolResults(pending, [
      { callId: entries[0][1].externalCallId, output: "readme" }
    ])).toThrowError(expect.objectContaining({ code: "cursor_sdk_tool_result_batch_mismatch" }));
    expect(pending.emitted).toHaveLength(2);
    expect(pending.parked).toHaveLength(2);

    resolvePendingToolResults(pending, [
      { callId: entries[1][1].externalCallId, output: "package" },
      { callId: entries[0][1].externalCallId, output: "readme" }
    ]);

    await expect(Promise.all([firstResult, secondResult])).resolves.toEqual(["readme", "package"]);
  });

  it("ignores unknown and replayed result IDs when the emitted batch is complete", async () => {
    const pending = createPendingAgentRun(
      `test-${crypto.randomUUID()}`,
      { agent: { agentId: "agent-test" } },
      "request-test",
      "session-test"
    );
    pending.expected.add("sdk-call-1");
    const result = parkPendingToolCall(pending, {
      callId: "sdk-call-1",
      toolCall: { type: "read", args: { path: "README.md" } }
    });
    const event = await waitForPendingAgentEvent(pending);
    const callId = event.toolCalls[0].callId;
    const warn = vi.spyOn(console, "warn").mockImplementation(() => undefined);

    try {
      resolvePendingToolResults(pending, [
        { callId: "call_sdk_ffffffffffffffffffffffffffffffff_unknown", output: "ignored" },
        { callId, output: "readme" },
        { callId, output: "replayed" }
      ]);
      await expect(result).resolves.toBe("readme");
      expect(warn).toHaveBeenCalledTimes(2);
      expect(warn.mock.calls.map(([record]) => JSON.parse(record).reason)).toEqual(["unknown", "replayed"]);
    } finally {
      warn.mockRestore();
    }
  });

  it("emits a partial batch after the quiet window and keeps late callbacks for the next batch", async () => {
    vi.useFakeTimers();
    try {
      const pending = createPendingAgentRun(
        `test-${crypto.randomUUID()}`,
        { agent: { agentId: "agent-test" } },
        "request-test",
        "session-test"
      );
      pending.toolBatchDiscoveryMs = 300;
      pending.toolBatchGraceMs = 300;
      pending.expected.add("sdk-call-1");
      pending.expected.add("sdk-call-2");
      pending.expected.add("sdk-call-3");
      const firstResult = parkPendingToolCall(pending, {
        callId: "sdk-call-1",
        toolCall: { type: "read", args: { path: "README.md" } }
      });
      await vi.advanceTimersByTimeAsync(200);
      const secondResult = parkPendingToolCall(pending, {
        callId: "sdk-call-2",
        toolCall: { type: "read", args: { path: "package.json" } }
      });
      const firstBatchPromise = waitForPendingAgentEvent(pending);

      await vi.advanceTimersByTimeAsync(299);
      expect(pending.emitted).toHaveLength(0);
      await vi.advanceTimersByTimeAsync(1);
      const firstBatch = await firstBatchPromise;
      expect(firstBatch.toolCalls).toHaveLength(2);
      resolvePendingToolResults(pending, firstBatch.toolCalls.map((toolCall) => ({
        callId: toolCall.callId,
        output: toolCall.name
      })));
      await expect(Promise.all([firstResult, secondResult])).resolves.toEqual(["read", "read"]);

      const thirdResult = parkPendingToolCall(pending, {
        callId: "sdk-call-3",
        toolCall: { type: "read", args: { path: "TODO.md" } }
      });
      const secondBatchPromise = waitForPendingAgentEvent(pending);
      await vi.advanceTimersByTimeAsync(300);
      const secondBatch = await secondBatchPromise;
      expect(secondBatch.toolCalls).toMatchObject([{ name: "read", arguments: { path: "TODO.md" } }]);
      resolvePendingToolResults(pending, [{ callId: secondBatch.toolCalls[0].callId, output: "todo" }]);
      await expect(thirdResult).resolves.toBe("todo");
    } finally {
      vi.useRealTimers();
    }
  });

  it("coalesces callbacks accumulated across an active batch boundary", async () => {
    vi.useFakeTimers();
    try {
      const pending = createPendingAgentRun(
        `test-${crypto.randomUUID()}`,
        { agent: { agentId: "agent-test" } },
        "request-test",
        "session-test"
      );
      pending.toolBatchDiscoveryMs = 10;
      pending.toolBatchGraceMs = 10;

      recordPendingToolCallStatus(pending, "sdk-call-1", "running");
      const firstResult = parkPendingToolCall(pending, {
        callId: "sdk-call-1",
        toolCall: { type: "read", args: { path: "README.md" } }
      });
      const firstBatchPromise = waitForPendingAgentEvent(pending);
      await vi.advanceTimersByTimeAsync(10);
      const firstBatch = await firstBatchPromise;
      expect(firstBatch.toolCalls).toHaveLength(1);

      recordPendingToolCallStatus(pending, "sdk-call-2", "running");
      const secondResult = parkPendingToolCall(pending, {
        callId: "sdk-call-2",
        toolCall: { type: "read", args: { path: "package.json" } }
      });

      resolvePendingToolResults(pending, [{
        callId: firstBatch.toolCalls[0].callId,
        output: "readme"
      }]);
      await expect(firstResult).resolves.toBe("readme");
      expect(pending.readyBatch).toBeNull();
      expect(pending.batchTimer).not.toBeNull();

      const secondBatchPromise = waitForPendingAgentEvent(pending);
      await vi.advanceTimersByTimeAsync(5);
      recordPendingToolCallStatus(pending, "sdk-call-3", "running");
      const thirdResult = parkPendingToolCall(pending, {
        callId: "sdk-call-3",
        toolCall: { type: "read", args: { path: "TODO.md" } }
      });
      await vi.advanceTimersByTimeAsync(9);
      expect(pending.readyBatch).toBeNull();
      await vi.advanceTimersByTimeAsync(1);
      const secondBatch = await secondBatchPromise;
      expect(secondBatch.toolCalls).toMatchObject([
        { arguments: { path: "package.json" } },
        { arguments: { path: "TODO.md" } }
      ]);
      resolvePendingToolResults(pending, secondBatch.toolCalls.map((toolCall) => ({
        callId: toolCall.callId,
        output: toolCall.name
      })));
      await expect(Promise.all([secondResult, thirdResult])).resolves.toEqual(["read", "read"]);
    } finally {
      vi.useRealTimers();
    }
  });

  it("does not postpone a parked call for duplicate running events", async () => {
    vi.useFakeTimers();
    try {
      const pending = createPendingAgentRun(
        `test-${crypto.randomUUID()}`,
        { agent: { agentId: "agent-test" } },
        "request-test",
        "session-test"
      );
      pending.toolBatchDiscoveryMs = 30;
      pending.toolBatchGraceMs = 30;

      recordPendingToolCallStatus(pending, "sdk-call-1", "running");
      const result = parkPendingToolCall(pending, {
        callId: "sdk-call-1",
        toolCall: { type: "read", args: { path: "README.md" } }
      });
      const eventPromise = waitForPendingAgentEvent(pending);

      await vi.advanceTimersByTimeAsync(20);
      recordPendingToolCallStatus(pending, "sdk-call-1", "running");
      await vi.advanceTimersByTimeAsync(9);
      expect(pending.readyBatch).toBeNull();
      await vi.advanceTimersByTimeAsync(1);

      const event = await eventPromise;
      expect(event.toolCalls).toHaveLength(1);
      resolvePendingToolResults(pending, [{ callId: event.toolCalls[0].callId, output: "readme" }]);
      await expect(result).resolves.toBe("readme");
    } finally {
      vi.useRealTimers();
    }
  });

  it("uses the grace fallback when stream_running never identifies the callback", async () => {
    vi.useFakeTimers();
    try {
      const pending = createPendingAgentRun(
        `test-${crypto.randomUUID()}`,
        { agent: { agentId: "agent-test" } },
        "request-test",
        "session-test"
      );
      pending.toolBatchDiscoveryMs = 300;
      pending.toolBatchGraceMs = 300;
      const result = parkPendingToolCall(pending, {
        callId: "sdk-call-1",
        toolCall: { type: "read", args: { path: "README.md" } }
      });
      const eventPromise = waitForPendingAgentEvent(pending);

      await vi.advanceTimersByTimeAsync(300);
      const event = await eventPromise;
      expect(event.toolCalls).toMatchObject([{ name: "read" }]);
      resolvePendingToolResults(pending, [{ callId: event.toolCalls[0].callId, output: "readme" }]);
      await expect(result).resolves.toBe("readme");
    } finally {
      vi.useRealTimers();
    }
  });

  it("freezes the grace-window batch before a late callback can join it", async () => {
    vi.useFakeTimers();
    try {
      const pending = createPendingAgentRun(
        `test-${crypto.randomUUID()}`,
        { agent: { agentId: "agent-test" } },
        "request-test",
        "session-test"
      );
      pending.toolBatchDiscoveryMs = 300;
      pending.toolBatchGraceMs = 300;
      pending.expected.add("sdk-call-1");
      pending.expected.add("sdk-call-2");
      const firstResult = parkPendingToolCall(pending, {
        callId: "sdk-call-1",
        toolCall: { type: "read", args: { path: "README.md" } }
      });

      await vi.advanceTimersByTimeAsync(300);
      expect(pending.readyBatch).toHaveLength(1);
      const secondResult = parkPendingToolCall(pending, {
        callId: "sdk-call-2",
        toolCall: { type: "read", args: { path: "package.json" } }
      });
      const firstBatch = await waitForPendingAgentEvent(pending);
      expect(firstBatch.toolCalls).toHaveLength(1);
      resolvePendingToolResults(pending, [{ callId: firstBatch.toolCalls[0].callId, output: "readme" }]);
      await expect(firstResult).resolves.toBe("readme");

      const secondBatchPromise = waitForPendingAgentEvent(pending);
      await vi.advanceTimersByTimeAsync(300);
      const secondBatch = await secondBatchPromise;
      expect(secondBatch.toolCalls).toMatchObject([{ arguments: { path: "package.json" } }]);
      resolvePendingToolResults(pending, [{ callId: secondBatch.toolCalls[0].callId, output: "package" }]);
      await expect(secondResult).resolves.toBe("package");
    } finally {
      vi.useRealTimers();
    }
  });

  it("reuses a settled result for an identical SDK replay and rejects mismatched args", async () => {
    const pending = createPendingAgentRun(
      `test-${crypto.randomUUID()}`,
      { agent: { agentId: "agent-test" } },
      "request-test",
      "session-test"
    );
    recordPendingToolCallStatus(pending, "sdk-call-1", "running");
    const result = parkPendingToolCall(pending, {
      callId: "sdk-call-1",
      toolCall: { type: "read", args: { path: "README.md" } }
    });
    const event = await waitForPendingAgentEvent(pending);
    resolvePendingToolResults(pending, [{ callId: event.toolCalls[0].callId, output: "readme" }]);
    await expect(result).resolves.toBe("readme");

    const warn = vi.spyOn(console, "warn").mockImplementation(() => undefined);
    try {
      recordPendingToolCallStatus(pending, "sdk-call-1", "running");
      expect(pending.expected).toHaveLength(0);
      await expect(parkPendingToolCall(pending, {
        callId: "sdk-call-1",
        toolCall: { type: "read", args: { path: "README.md" } }
      })).resolves.toBe("readme");

      await expect(parkPendingToolCall(pending, {
        callId: "sdk-call-1",
        toolCall: { type: "read", args: { path: "package.json" } }
      })).rejects.toMatchObject({ code: "cursor_sdk_tool_call_duplicate" });
      const duplicates = warn.mock.calls
        .map(([record]) => JSON.parse(record))
        .filter((record) => record.event === "sdk_tool_call_duplicate");
      expect(duplicates).toMatchObject([
        { action: "reuse_settled_result", argsMatch: true },
        { action: "reject_mismatched_duplicate", argsMatch: false }
      ]);
    } finally {
      warn.mockRestore();
    }
  });

  it("reuses a parked callback when the SDK replays the same call", async () => {
    const pending = createPendingAgentRun(
      `test-${crypto.randomUUID()}`,
      { agent: { agentId: "agent-test" } },
      "request-test",
      "session-test"
    );
    const first = parkPendingToolCall(pending, {
      callId: "sdk-call-1",
      toolCall: { type: "read", args: { path: "README.md" } }
    });
    const replay = parkPendingToolCall(pending, {
      callId: "sdk-call-1",
      toolCall: { type: "read", args: { path: "README.md" } }
    });
    expect(replay).toBe(first);

    const event = await waitForPendingAgentEvent(pending);
    resolvePendingToolResults(pending, [{ callId: event.toolCalls[0].callId, output: "readme" }]);
    await expect(Promise.all([first, replay])).resolves.toEqual(["readme", "readme"]);
  });

  it("reuses every settled result after a split two-plus-one batch", async () => {
    const pending = createPendingAgentRun(
      `test-${crypto.randomUUID()}`,
      { agent: { agentId: "agent-test" } },
      "request-test",
      "session-test"
    );
    recordPendingToolCallStatus(pending, "sdk-call-3", "running");
    const firstResults = [
      parkPendingToolCall(pending, {
        callId: "sdk-call-1",
        toolCall: { type: "read", args: { path: "README.md" } }
      }),
      parkPendingToolCall(pending, {
        callId: "sdk-call-2",
        toolCall: { type: "read", args: { path: "package.json" } }
      })
    ];
    const firstBatch = await waitForPendingAgentEvent(pending);
    expect(firstBatch.toolCalls).toHaveLength(2);

    const lateResult = parkPendingToolCall(pending, {
      callId: "sdk-call-3",
      toolCall: { type: "read", args: { path: "TODO.md" } }
    });
    resolvePendingToolResults(pending, firstBatch.toolCalls.map((call, index) => ({
      callId: call.callId,
      output: [`README contents`, `package contents`][index]
    })));
    const secondBatch = await waitForPendingAgentEvent(pending);
    expect(secondBatch.toolCalls).toHaveLength(1);
    resolvePendingToolResults(pending, [{ callId: secondBatch.toolCalls[0].callId, output: "TODO contents" }]);
    await expect(Promise.all([...firstResults, lateResult])).resolves.toEqual([
      "README contents",
      "package contents",
      "TODO contents"
    ]);

    const replays = [
      parkPendingToolCall(pending, {
        callId: "sdk-call-1",
        toolCall: { type: "read", args: { path: "README.md" } }
      }),
      parkPendingToolCall(pending, {
        callId: "sdk-call-2",
        toolCall: { type: "read", args: { path: "package.json" } }
      }),
      parkPendingToolCall(pending, {
        callId: "sdk-call-3",
        toolCall: { type: "read", args: { path: "TODO.md" } }
      })
    ];
    await expect(Promise.all(replays)).resolves.toEqual([
      "README contents",
      "package contents",
      "TODO contents"
    ]);
  });

  it("reuses a settled SDK error result during callback replay", async () => {
    const pending = createPendingAgentRun(
      `test-${crypto.randomUUID()}`,
      { agent: { agentId: "agent-test" } },
      "request-test",
      "session-test"
    );
    const result = parkPendingToolCall(pending, {
      callId: "sdk-call-error",
      toolCall: { type: "read", args: { path: "missing.txt" } }
    });
    const event = await waitForPendingAgentEvent(pending);
    resolvePendingToolResults(pending, [{
      callId: event.toolCalls[0].callId,
      output: { message: "missing" },
      isError: true
    }]);
    const expected = { content: [{ type: "text", text: '{"message":"missing"}' }], isError: true };
    await expect(result).resolves.toEqual(expected);
    await expect(parkPendingToolCall(pending, {
      callId: "sdk-call-error",
      toolCall: { type: "read", args: { path: "missing.txt" } }
    })).resolves.toEqual(expected);
  });

  it("rejects callback replay after a terminal pending-run error", async () => {
    const pending = createPendingAgentRun(
      `test-${crypto.randomUUID()}`,
      { agent: { agentId: "agent-test", close: vi.fn() } },
      "request-test",
      "session-test"
    );
    const result = parkPendingToolCall(pending, {
      callId: "sdk-call-terminal",
      toolCall: { type: "read", args: { path: "README.md" } }
    });
    const event = await waitForPendingAgentEvent(pending);
    resolvePendingToolResults(pending, [{ callId: event.toolCalls[0].callId, output: "readme" }]);
    await expect(result).resolves.toBe("readme");

    const terminalError = new Error("run failed");
    await failPendingAgentRun(pending, terminalError);
    await expect(parkPendingToolCall(pending, {
      callId: "sdk-call-terminal",
      toolCall: { type: "read", args: { path: "README.md" } }
    })).rejects.toBe(terminalError);
  });

  it("reuses a supersede synthetic abort result during callback replay", async () => {
    const pending = createPendingAgentRun(
      `test-${crypto.randomUUID()}`,
      { agent: { agentId: "agent-test" } },
      "request-test",
      "session-test"
    );
    const result = parkPendingToolCall(pending, {
      callId: "sdk-call-aborted",
      toolCall: { type: "read", args: { path: "README.md" } }
    });
    const event = await waitForPendingAgentEvent(pending);
    const abort = {
      callId: event.toolCalls[0].callId,
      output: ABORTED_TOOL_RESULT_MESSAGE,
      isError: true
    };
    resolvePendingToolResults(pending, [abort]);
    const expected = {
      content: [{ type: "text", text: ABORTED_TOOL_RESULT_MESSAGE }],
      isError: true
    };
    await expect(result).resolves.toEqual(expected);
    await expect(parkPendingToolCall(pending, {
      callId: "sdk-call-aborted",
      toolCall: { type: "read", args: { path: "README.md" } }
    })).resolves.toEqual(expected);
  });

  it("rejects every parked callback when the SDK run fails", async () => {
    const pending = createPendingAgentRun(
      `test-${crypto.randomUUID()}`,
      { agent: { agentId: "agent-test", close() {} } },
      "request-test",
      "session-test"
    );
    const firstResult = parkPendingToolCall(pending, {
      callId: "sdk-call-1",
      toolCall: { type: "read", args: { path: "README.md" } }
    });
    const secondResult = parkPendingToolCall(pending, {
      callId: "sdk-call-2",
      toolCall: { type: "read", args: { path: "package.json" } }
    });
    const settled = Promise.allSettled([firstResult, secondResult]);
    const failure = new Error("run failed");
    pending.carriedUsage = {
      inputTokens: 1,
      outputTokens: 1,
      cacheReadTokens: 0,
      cacheWriteTokens: 0,
      totalTokens: 2
    };

    expect(pending.batchTimer).not.toBeNull();

    failPendingAgentRun(pending, failure);

    await expect(settled).resolves.toEqual([
      expect.objectContaining({ status: "rejected", reason: failure }),
      expect.objectContaining({ status: "rejected", reason: failure })
    ]);
    expect(pending.parked).toHaveLength(0);
    expect(pending.emitted).toHaveLength(0);
    expect(pending.batchTimer).toBeNull();
    expect(pending.carriedUsage).toBeNull();
    await expect(waitForPendingAgentEvent(pending)).rejects.toBe(failure);
  });

  it("keeps a replacement pending run active after the previous run fails late", async () => {
    const input = {
      apiKey: "cursor-test-key",
      model: "grok-4.6",
      workingDirectory: "/tmp/project",
      sessionKey: "replacement-session",
      clientTools: [{
        name: "read",
        parameters: { type: "object", properties: { path: { type: "string" } } }
      }]
    };
    const cacheKey = agentCacheKey(input);
    const cancel = vi.fn().mockResolvedValue(undefined);
    const closePrevious = vi.fn();
    const previous = createPendingAgentRun(
      cacheKey,
      { agent: { agentId: "agent-previous", close: closePrevious } },
      "request-previous",
      input.sessionKey
    );
    previous.run = { id: "run-previous", cancel };
    const previousSendOptions = localAgentSendOptions(input, { pending: previous });
    const parkedResult = parkPendingToolCall(previous, {
      callId: "sdk-call-previous",
      toolCall: { type: "read", args: { path: "README.md" } }
    });
    const replacementError = new Error("run replaced by full transcript replay");
    void parkedResult.catch(() => undefined);

    await failPendingAgentRun(previous, replacementError, { cancelRun: true });

    await expect(parkedResult).rejects.toBe(replacementError);
    expect(cancel).toHaveBeenCalledOnce();
    expect(closePrevious).toHaveBeenCalledOnce();

    const replacement = createPendingAgentRun(
      cacheKey,
      { agent: { agentId: "agent-replacement", close: vi.fn() } },
      "request-replacement",
      input.sessionKey
    );
    failPendingAgentRun(previous, new Error("late failure from previous run"));

    await expect(previousSendOptions.local.customTools.read.execute(
      { path: "STALE.md" },
      { toolCallId: "sdk-call-stale" }
    )).rejects.toThrow("No pending outer client session");
    expect(replacement.parked).toHaveLength(0);

    const sendOptions = localAgentSendOptions(input, { pending: replacement });
    const replacementResult = sendOptions.local.customTools.read.execute(
      { path: "TOOLS.md" },
      { toolCallId: "sdk-call-replacement" }
    );
    void replacementResult.catch(() => undefined);
    expect(replacement.parked).toHaveLength(1);

    const cleanupError = new Error("test cleanup");
    failPendingAgentRun(replacement, cleanupError);
    await expect(replacementResult).rejects.toBe(cleanupError);
  });

  it("cancels a late SDK run after its pending request was already aborted", async () => {
    const close = vi.fn();
    const pending = createPendingAgentRun(
      agentCacheKey({
        apiKey: "cursor-test-key",
        model: "grok-4.6",
        workingDirectory: "/tmp/project",
        sessionKey: "session-aborted"
      }),
      { agent: { agentId: "agent-aborted", close } },
      "request-aborted",
      "session-aborted"
    );
    const cancellation = new Error("request deadline reached");

    const input = {
      apiKey: "cursor-test-key",
      model: "grok-4.6",
      workingDirectory: "/tmp/project",
      sessionKey: "session-aborted",
      requestId: "request-aborted"
    };
    const lifecycle = openAgentRequestLifecycle(input.requestId);
    const unbindAbort = bindPendingAgentRunAbort(pending, lifecycle.signal);
    expect(await cancelAgentRequest(input.requestId, cancellation)).toBe(true);
    expect(await cancelAgentRequest(input.requestId, cancellation)).toBe(false);
    await new Promise((resolve) => setImmediate(resolve));
    expect(close).not.toHaveBeenCalled();

    const cancel = vi.fn().mockResolvedValue(undefined);
    await expect(attachPendingAgentRun(pending, { id: "run-late", cancel })).rejects.toBe(cancellation);
    expect(cancel).toHaveBeenCalledOnce();
    await vi.waitFor(() => expect(close).toHaveBeenCalledOnce());
    unbindAbort();
    lifecycle.close();
  });

  it("normalizes every documented SDK message category", () => {
    expect(normalizeSdkEvent({
      type: "assistant",
      message: {
        content: [
          { type: "text", text: "answer" },
          { type: "tool_use", id: "call-1", name: "read", input: { path: "README.md" } }
        ]
      }
    })).toEqual([
      { kind: "text", sdkType: "assistant", text: "answer" },
      {
        kind: "diagnostic",
        sdkType: "assistant",
        name: "assistant_tool_use",
        block: { id: "call-1", name: "read", input: { path: "README.md" } }
      }
    ]);
    for (const status of ["running", "completed", "error"]) {
      expect(normalizeSdkEvent({
        type: "tool_call",
        call_id: "call-1",
        name: "mcp",
        status,
        args: { toolName: "read", args: { path: "README.md" } }
      })).toEqual([{
        kind: "tool_call",
        sdkType: "tool_call",
        callId: "call-1",
        sdkName: "mcp",
        toolName: "read",
        status,
        args: { path: "README.md" }
      }]);
    }
    expect(normalizeSdkEvent({
      type: "thinking",
      text: "planning",
      thinking_duration_ms: 120
    })).toEqual([{
      kind: "reasoning",
      sdkType: "thinking",
      text: "planning",
      thinkingDurationMs: 120
    }]);
    expect(normalizeSdkEvent({
      type: "usage",
      usage: {
        inputTokens: 12,
        outputTokens: 3,
        cacheReadTokens: 4,
        cacheWriteTokens: 0,
        totalTokens: 15
      }
    })).toEqual([{
      kind: "usage",
      sdkType: "usage",
      usage: {
        inputTokens: 12,
        outputTokens: 3,
        cacheReadTokens: 4,
        cacheWriteTokens: 0,
        totalTokens: 15
      }
    }]);
    expect(normalizeSdkEvent({ type: "status", status: "RUNNING" })).toEqual([{
      kind: "progress",
      sdkType: "status",
      status: "RUNNING"
    }]);
    expect(normalizeSdkEvent({ type: "status", status: "FINISHED" })).toEqual([{
      kind: "terminal-impacting",
      sdkType: "status",
      status: "FINISHED"
    }]);

    for (const event of [
      { type: "system", subtype: "init" },
      { type: "user", message: { content: [{ type: "text", text: "hello" }] } },
      { type: "request", request_id: "request-1" },
      { type: "task", status: "running", text: "task" }
    ]) {
      expect(normalizeSdkEvent(event)).toEqual([expect.objectContaining({
        kind: "diagnostic",
        sdkType: event.type
      })]);
    }
  });

  it("classifies invalid semantic SDK shapes without partial normalization", () => {
    const invalidEvents = [
      { type: "future_event" },
      { type: "assistant", message: { content: [{ type: "future_block" }] } },
      { type: "tool_call", call_id: "call-1", name: "read", status: "paused" },
      {
        type: "usage",
        usage: {
          inputTokens: 1,
          outputTokens: 1,
          cacheReadTokens: -1,
          cacheWriteTokens: 0,
          totalTokens: 2
        }
      },
      { type: "status", status: "PAUSED" },
      { type: "thinking", text: "bad duration", thinking_duration_ms: -1 }
    ];

    for (const event of invalidEvents) {
      const normalized = normalizeSdkEvent(event);
      expect(normalized).toHaveLength(1);
      expect(normalized[0]).toMatchObject({ kind: "semantic-unknown" });
    }
  });

  it("preserves SDK cache usage counters", () => {
    expect(normalizeSdkUsage({
      inputTokens: 12000,
      outputTokens: 80,
      cacheReadTokens: 10000,
      cacheWriteTokens: 1500,
      totalTokens: 12080,
      reasoningTokens: 20
    })).toEqual({
      inputTokens: 12000,
      outputTokens: 80,
      cacheReadTokens: 10000,
      cacheWriteTokens: 1500,
      totalTokens: 12080,
      reasoningTokens: 20
    });
    expect(normalizeSdkUsage({ inputTokens: 1 })).toBeNull();
    expect(normalizeSdkUsage({
      inputTokens: 1,
      outputTokens: 1,
      cacheReadTokens: 0,
      cacheWriteTokens: 0,
      totalTokens: 2,
      reasoningTokens: -1
    })).toBeNull();
  });

});
