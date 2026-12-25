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
  it("takes one pending narration segment without clearing the full transcript", () => {
    const pending = {
      segmentText: "Before this tool.",
      fullText: "Earlier. Before this tool."
    };
    expect(takePendingNarration(pending)).toBe("Before this tool.");
    expect(pending.segmentText).toBe("");
    expect(pending.fullText).toBe("Earlier. Before this tool.");
  });

  it("keeps short trace input intact and preserves both ends when truncating", () => {
    expect(truncateTraceText("short", 10)).toBe("short");
    const text = `${"head ".repeat(20)}MIDDLE${" tail".repeat(20)}`;
    const truncated = truncateTraceText(text, 80);
    expect(truncated.length).toBeLessThanOrEqual(80);
    expect(truncated).toContain("trace truncated");
    expect(truncated).toContain("head head");
    expect(truncated).toContain("tail tail");
    expect(truncated).toContain("chars omitted");
  });

  it("chunks complete trace input into journal-safe, hash-addressed records", () => {
    const text = `${"中文和\\\"\n".repeat(2_000)}tail 🧪`;
    const records = traceChunkRecords({
      requestId: "run-trace",
      sessionKey: "session-trace-long",
      reason: "error",
      field: "prompt",
      text
    }, 6 * 1024);

    expect(records.length).toBeGreaterThan(1);
    expect(records.map((record) => record.content).join("")).toBe(text);
    expect(new Set(records.map((record) => record.sha256)).size).toBe(1);
    expect(records.map((record) => record.chunkIndex)).toEqual(records.map((_, index) => index));
    expect(records.every((record) => record.chunkCount === records.length)).toBe(true);
    expect(records.every((record) => record.totalChars === text.length)).toBe(true);
    expect(records.every((record) => Buffer.byteLength(JSON.stringify(record)) < 48 * 1024)).toBe(true);
  });

  it("preserves semantic output identity on chunk records", () => {
    const records = traceChunkRecords({
      event: "sdk_trace_output_chunk",
      requestId: "request-output",
      sessionKey: "session-output-long",
      reason: "final",
      field: "output",
      agentId: "agent-output",
      runId: "run-output",
      text: "final answer"
    });

    expect(records).toEqual([
      expect.objectContaining({
        event: "sdk_trace_output_chunk",
        requestId: "request-output",
        sessionKey: "session-output-long",
        agentId: "agent-output",
        runId: "run-output",
        field: "output",
        content: "final answer"
      })
    ]);
  });

  it("summarizes and chunks complete tool arguments without losing newline distinctions", () => {
    const args = {
      path: "/tmp/example.py",
      content: `line 1\nline 2 with literal \\n\n${"中文\n".repeat(3_000)}`
    };
    const summary = summarizeToolTraceValue(args);
    const records = toolArgsTraceChunkRecords({
      requestId: "run-tool-trace",
      sessionKey: "session-tool-trace-long",
      phase: "custom_callback",
      runId: "cursor-run",
      callId: "call-1",
      toolName: "write",
      summary
    }, 6 * 1024);

    expect(summary.realNewlines).toBe(3_002);
    expect(summary.literalBackslashN).toBe(1);
    expect(records.length).toBeGreaterThan(1);
    expect(records.map((record) => record.content).join("")).toBe(summary.text);
    expect(records.every((record) => record.event === "sdk_trace_tool_args_chunk")).toBe(true);
    expect(records.every((record) => record.phase === "custom_callback")).toBe(true);
    expect(records.every((record) => record.callId === "call-1")).toBe(true);
    expect(records.every((record) => record.sha256 === summary.sha256)).toBe(true);
    expect(records.every((record) => Buffer.byteLength(JSON.stringify(record)) < 48 * 1024)).toBe(true);
  });

  it("uses stable key ordering for tool argument fingerprints", () => {
    const first = summarizeToolTraceValue({ path: "README.md", line: 1 });
    const reordered = summarizeToolTraceValue({ line: 1, path: "README.md" });
    expect(reordered.text).not.toBe(first.text);
    expect(reordered.sha256).toBe(first.sha256);
  });

  it("traces assistant, thinking, and tool input without tool results", () => {
    expect(traceSdkPayload({
      type: "assistant",
      message: {
        content: [
          { type: "text", text: "I will inspect the repo first." },
          { type: "tool_use", id: "call-1", name: "read", input: { path: "README.md" } }
        ]
      }
    })).toEqual({
      type: "assistant",
      content: [
        { type: "text", text: "I will inspect the repo first." },
        { type: "tool_use", id: "call-1", name: "read", input: { path: "README.md" } }
      ]
    });
    expect(traceSdkPayload({
      type: "thinking",
      text: "planning",
      thinking_duration_ms: 120
    })).toEqual({ type: "thinking", text: "planning", thinkingDurationMs: 120 });
    expect(traceSdkPayload({
      type: "tool_call",
      call_id: "call-1",
      name: "read",
      status: "completed",
      args: { path: "README.md" },
      result: "do not log this"
    })).toEqual({
      type: "tool_call",
      callId: "call-1",
      name: "read",
      status: "completed",
      args: { path: "README.md" }
    });
  });

  it("records accepted trajectory input and final output around one attached execution", async () => {
    const identity = `trajectory-${crypto.randomUUID()}`;
    const agent = finishedAgent(`agent-${identity}`, "trajectory final");
    const createAgent = vi.spyOn(Agent, "create").mockResolvedValue(agent);
    const log = vi.spyOn(console, "info").mockImplementation(() => {});
    const content = "inspect this session";
    const contentSha256 = createHash("sha256").update(content).digest("hex");
    const input = localAgentInput(identity, {
      ingressRequestId: `resp-${identity}`,
      trajectorySessionId: `session-trajectory-${identity}`,
      trajectoryInputs: [{
        source: "user",
        content,
        contentSha256,
        contentChars: content.length,
        itemIndex: 0
      }]
    });

    try {
      const output = await runLocalAgentBody(input);
      const started = jsonLogRecords(log, "trajectory_execution_started");
      const attached = jsonLogRecords(log, "trajectory_execution_attached");
      const accepted = jsonLogRecords(log, "trajectory_input_accepted");
      const inputChunks = jsonLogRecords(log, "trajectory_input_content_chunk");
      const outputChunks = jsonLogRecords(log, "trajectory_output_content_chunk");
      const terminal = jsonLogRecords(log, "trajectory_execution_terminal");

      expect(started).toHaveLength(1);
      expect(attached).toEqual([
        expect.objectContaining({
          executionId: started[0].executionId,
          agentId: agent.agentId,
          runId: `run-${agent.agentId}`
        })
      ]);
      expect(inputChunks).toEqual([
        expect.objectContaining({ source: "user", content, contentSha256, itemIndex: 0 })
      ]);
      expect(accepted).toEqual([
        expect.objectContaining({
          inputId: inputChunks[0].inputId,
          itemIndex: 0,
          executionId: started[0].executionId,
          runId: `run-${agent.agentId}`
        })
      ]);
      expect(outputChunks).toEqual([
        expect.objectContaining({
          outputId: output.outputID,
          outputType: "final",
          content: "trajectory final"
        })
      ]);
      expect(terminal).toEqual([
        expect.objectContaining({ executionId: started[0].executionId, status: "finished" })
      ]);
    } finally {
      log.mockRestore();
      createAgent.mockRestore();
      agent.close();
    }
  });

});
