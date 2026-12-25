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
  it("reuses a model Agent after another model and sends the exact missing transcript suffix", async () => {
    const sessionKey = `context-prefix-${crypto.randomUUID()}`;
    const bootstrap = "STABLE RESPONSES INSTRUCTIONS";
    const userOne = messageItem("user", "one");
    const assistantA = messageItem("assistant", "answer-a");
    const userTwo = messageItem("user", "two");
    const assistantB = messageItem("assistant", "answer-b");
    const userThree = messageItem("user", "three");
    const first = agentContextPrompt(bootstrap, [userOne]);
    const switched = agentContextPrompt(bootstrap, [userOne, assistantA, userTwo]);
    const returned = agentContextPrompt(bootstrap, [userOne, assistantA, userTwo, assistantB, userThree]);
    const run = (id, text) => ({
      id,
      async *stream() {
        yield { type: "assistant", message: { content: [{ type: "text", text }] } };
      },
      wait: vi.fn().mockResolvedValue({ status: "finished", result: "" }),
      cancel: vi.fn()
    });
    const agentA = {
      agentId: "agent-context-a",
      close: vi.fn(),
      send: vi.fn()
        .mockResolvedValueOnce(run("run-context-a-1", "answer-a"))
        .mockResolvedValueOnce(run("run-context-a-2", "answer-a-2"))
    };
    const agentB = {
      agentId: "agent-context-b",
      close: vi.fn(),
      send: vi.fn().mockResolvedValueOnce(run("run-context-b-1", "answer-b"))
    };
    const createAgent = vi.spyOn(Agent, "create")
      .mockResolvedValueOnce(agentA)
      .mockResolvedValueOnce(agentB);
    const log = vi.spyOn(console, "info").mockImplementation(() => {});
    const baseInput = {
      apiKey: "cursor-test-key",
      workingDirectory: "/tmp/project",
      sessionKey,
      clientTools: [],
      resumeToolResults: [],
      supersedePendingRun: false,
      supersededToolCallIds: []
    };

    try {
      await runLocalAgentBody({
        ...baseInput,
        model: "model-a",
        requestId: "context-a-1",
        ...first,
        incrementalPrompt: first.prompt,
        hasIncrementalPrompt: false,
        fullReplay: true
      });
      await runLocalAgentBody({
        ...baseInput,
        model: "model-b",
        requestId: "context-b-1",
        ...switched,
        incrementalPrompt: switched.prompt,
        hasIncrementalPrompt: true,
        fullReplay: false
      });
      await runLocalAgentBody({
        ...baseInput,
        model: "model-a",
        requestId: "context-a-2",
        ...returned,
        incrementalPrompt: `${bootstrap}\nINPUT:\nUSER: three`,
        hasIncrementalPrompt: true,
        fullReplay: false
      });

      expect(createAgent).toHaveBeenCalledTimes(2);
      expect(agentA.send).toHaveBeenNthCalledWith(
        2,
        "INPUT:\nUSER: two\nASSISTANT: answer-b\nUSER: three",
        expect.objectContaining({ idempotencyKey: "context-a-2" })
      );
      expect(agentA.close).not.toHaveBeenCalled();
      expect(jsonLogRecords(log, "trajectory_agent_transition")).toEqual([
        expect.objectContaining({ toAgentId: agentA.agentId, transitionKind: "created" }),
        expect.objectContaining({
          fromAgentId: agentA.agentId,
          toAgentId: agentB.agentId,
          transitionKind: "replaced"
        }),
        expect.objectContaining({
          fromAgentId: agentB.agentId,
          toAgentId: agentA.agentId,
          transitionKind: "replaced"
        })
      ]);
    } finally {
      log.mockRestore();
      createAgent.mockRestore();
      agentA.close();
      agentB.close();
    }
  });

  it("creates a fresh Agent when the authoritative transcript omits acknowledged provisional output", async () => {
    const sessionKey = `context-aborted-terminal-${crypto.randomUUID()}`;
    const bootstrap = "STABLE TOOL RESPONSES INSTRUCTIONS";
    const user = messageItem("user", "inspect");
    const first = agentContextPrompt(bootstrap, [user]);
    const agent = {
      agentId: "agent-context-aborted-terminal",
      close: vi.fn(),
      send: vi.fn()
        .mockImplementationOnce(async (_prompt, options) => {
          const result = options.local.customTools.update_plan.execute(
            { plan: [{ step: "inspect", status: "in_progress" }] },
            { toolCallId: "sdk-call-update-plan" }
          );
          return {
            id: "run-context-aborted-terminal",
            async *stream() {
              yield {
                type: "tool_call",
                call_id: "sdk-call-update-plan",
                name: "update_plan",
                status: "running",
                args: { plan: [{ step: "inspect", status: "in_progress" }] }
              };
              await result;
              yield { type: "assistant", message: { content: [{ type: "text", text: "late answer" }] } };
            },
            wait: vi.fn().mockResolvedValue({ status: "finished", result: "" }),
            cancel: vi.fn()
          };
        })
    };
    const replayAgent = finishedAgent("agent-context-aborted-terminal-replay", "replayed");
    const createAgent = vi.spyOn(Agent, "create")
      .mockResolvedValueOnce(agent)
      .mockResolvedValueOnce(replayAgent);
    const baseInput = {
      apiKey: "cursor-test-key",
      model: "model-a",
      workingDirectory: "/tmp/project",
      sessionKey,
      clientTools: [{ name: "update_plan", parameters: { type: "object" } }]
    };

    try {
      const toolOutput = await runLocalAgentBody({
        ...baseInput,
        requestId: "context-aborted-terminal-call",
        ...first,
        incrementalPrompt: first.prompt,
        hasIncrementalPrompt: false,
        fullReplay: true,
        resumeToolResults: [],
        supersedePendingRun: false,
        supersededToolCallIds: []
      });
      const callId = toolOutput.toolCalls[0].callId;
      const toolCall = {
        value: {
          type: "tool_call",
          callId,
          name: "update_plan",
          arguments: { plan: [{ step: "inspect", status: "in_progress" }] }
        },
        prompt: "ASSISTANT TOOL_CALLS: update_plan"
      };
      const toolResult = {
        value: {
          type: "tool_output",
          callId,
          output: "updated",
          imageCount: 0,
          isError: false
        },
        prompt: "TOOL RESULT: updated"
      };
      const interjection = messageItem("user", "stop testing");
      const shapeAContext = agentContextPrompt(bootstrap, [user, toolCall, toolResult, interjection]);

      await expect(runLocalAgentBody({
        ...baseInput,
        requestId: "context-aborted-terminal-shape-a",
        ...shapeAContext,
        incrementalPrompt: interjection.prompt,
        hasIncrementalPrompt: true,
        fullReplay: false,
        resumeToolResults: [{ callId, output: "updated", isError: false }],
        supersedePendingRun: true,
        supersedingTurnAborted: false,
        supersededToolCallIds: [callId]
      })).resolves.toMatchObject({ text: "late answer" });

      const marker = messageItem("developer", "<turn_aborted>");
      const nextUser = messageItem("user", "continue");
      const nextContext = agentContextPrompt(
        bootstrap,
        [user, toolCall, toolResult, interjection, marker, nextUser]
      );
      await expect(runLocalAgentBody({
        ...baseInput,
        requestId: "context-aborted-terminal-continue",
        ...nextContext,
        incrementalPrompt: `${marker.prompt}\n${nextUser.prompt}`,
        hasIncrementalPrompt: true,
        fullReplay: false,
        resumeToolResults: [{ callId, output: "updated", isError: false }],
        supersedePendingRun: true,
        supersedingTurnAborted: false,
        supersededToolCallIds: [callId]
      })).resolves.toMatchObject({ text: "replayed" });

      expect(createAgent).toHaveBeenCalledTimes(2);
      expect(agent.close).toHaveBeenCalledOnce();
      expect(agent.send).toHaveBeenCalledOnce();
      expect(replayAgent.send).toHaveBeenCalledWith(
        expect.stringMatching(/^STABLE TOOL RESPONSES INSTRUCTIONS\nINPUT:\n[\s\S]+\n\n\[cursor2response recovery\]/),
        expect.objectContaining({ idempotencyKey: "context-aborted-terminal-continue" })
      );
    } finally {
      createAgent.mockRestore();
      agent.close();
      replayAgent.close();
    }
  });

  it.each([
    ["bootstrap change", true],
    ["transcript edit", false]
  ])("creates a fresh Agent after %s", async (_name, changeBootstrap) => {
    const sessionKey = `context-divergence-${crypto.randomUUID()}`;
    const firstUser = messageItem("user", "original");
    const firstAssistant = messageItem("assistant", "first answer");
    const nextUser = messageItem("user", "continue");
    const first = agentContextPrompt("BOOTSTRAP V1", [firstUser]);
    const changed = agentContextPrompt(
      changeBootstrap ? "BOOTSTRAP V2" : "BOOTSTRAP V1",
      [changeBootstrap ? firstUser : messageItem("user", "edited"), firstAssistant, nextUser]
    );
    const oldAgent = finishedAgent(`agent-old-${crypto.randomUUID()}`, "first answer");
    const newAgent = finishedAgent(`agent-new-${crypto.randomUUID()}`, "replacement answer");
    const createAgent = vi.spyOn(Agent, "create")
      .mockResolvedValueOnce(oldAgent)
      .mockResolvedValueOnce(newAgent);
    const info = vi.spyOn(console, "info").mockImplementation(() => undefined);
    const baseInput = {
      apiKey: "cursor-test-key",
      model: "model-a",
      workingDirectory: "/tmp/project",
      sessionKey,
      clientTools: [],
      resumeToolResults: [],
      supersedePendingRun: false,
      supersededToolCallIds: []
    };

    try {
      await runLocalAgentBody({
        ...baseInput,
        requestId: "context-original",
        ...first,
        incrementalPrompt: first.prompt,
        hasIncrementalPrompt: false,
        fullReplay: true
      });
      await runLocalAgentBody({
        ...baseInput,
        requestId: "context-changed",
        ...changed,
        incrementalPrompt: "BOOTSTRAP V1\nINPUT:\nUSER: continue",
        hasIncrementalPrompt: true,
        fullReplay: false
      });

      expect(createAgent).toHaveBeenCalledTimes(2);
      expect(oldAgent.close).toHaveBeenCalledOnce();
      expect(newAgent.send.mock.calls[0][0]).toMatch(new RegExp(`^${changed.prompt}`));
      const selection = info.mock.calls
        .map(([message]) => {
          try { return JSON.parse(message); } catch { return null; }
        })
        .filter((record) => record?.event === "sdk_prompt_selected")
        .at(-1);
      expect(selection).toMatchObject({
        promptSource: "created-full",
        replayCause: changeBootstrap ? "agent_bootstrap_mismatch" : "agent_transcript_diverged"
      });
      const replay = jsonLogRecords(info, "trajectory_replay").at(-1);
      if (changeBootstrap) {
        expect(replay).toMatchObject({ replayCause: "agent_bootstrap_mismatch" });
        expect(replay.divergedItemIndex).toBeUndefined();
      } else {
        expect(replay).toMatchObject({
          replayCause: "agent_transcript_diverged",
          divergenceKind: "item_mismatch",
          divergedItemIndex: 0,
          knownTranscriptItemCount: expect.any(Number),
          clientTranscriptItemCount: 3,
          divergedItemPreview: "USER: edited",
          knownItemPreview: "USER: original",
          divergedCharOffset: "USER: ".length
        });
      }
    } finally {
      info.mockRestore();
      createAgent.mockRestore();
      oldAgent.close();
      newAgent.close();
    }
  });

  it("does not start another Agent run for an unchanged completed transcript", async () => {
    const sessionKey = `context-equal-${crypto.randomUUID()}`;
    const bootstrap = "STABLE RESPONSES INSTRUCTIONS";
    const user = messageItem("user", "one");
    const first = agentContextPrompt(bootstrap, [user]);
    const agent = finishedAgent("agent-context-equal", "answer");
    const createAgent = vi.spyOn(Agent, "create").mockResolvedValue(agent);
    const baseInput = {
      apiKey: "cursor-test-key",
      model: "model-a",
      workingDirectory: "/tmp/project",
      sessionKey,
      clientTools: [],
      resumeToolResults: [],
      supersedePendingRun: false,
      supersededToolCallIds: []
    };

    try {
      const firstOutput = await runLocalAgentBody({
        ...baseInput,
        requestId: "context-equal-first",
        ...first,
        incrementalPrompt: first.prompt,
        hasIncrementalPrompt: false,
        fullReplay: true
      }, undefined, undefined, undefined, { deferTerminalAck: true });
      expect(JSON.parse(readFileSync(persistedAgentStatePath(baseInput), "utf8"))).toMatchObject({
        dirty: true
      });
      await expect(runLocalAgentBody({
        ...baseInput,
        requestId: "context-equal-reattach",
        ...first,
        incrementalPrompt: first.prompt,
        hasIncrementalPrompt: false,
        fullReplay: true
      })).resolves.toEqual(firstOutput);
      expect(JSON.parse(readFileSync(persistedAgentStatePath(baseInput), "utf8"))).toMatchObject({
        version: 3,
        dirty: false,
        bootstrapFingerprint: first.agentContext.bootstrapFingerprint,
        transcriptItemHashes: first.agentContext.transcriptItemHashes,
        provisionalTranscriptItemHashes: [
          ...first.agentContext.transcriptItemHashes,
          transcriptHash(messageItem("assistant", "answer").value)
        ]
      });
      const repeated = agentContextPrompt(bootstrap, [user, messageItem("assistant", "answer")]);

      await expect(runLocalAgentBody({
        ...baseInput,
        requestId: "context-equal-repeat",
        ...repeated,
        incrementalPrompt: "STALE HEURISTIC PROMPT",
        hasIncrementalPrompt: true,
        fullReplay: false
      })).rejects.toMatchObject({
        status: 409,
        code: "cursor_sdk_transcript_not_extended"
      });
      expect(createAgent).toHaveBeenCalledOnce();
      expect(agent.send).toHaveBeenCalledOnce();
      expect(agent.close).not.toHaveBeenCalled();
    } finally {
      createAgent.mockRestore();
      agent.close();
    }
  });

  it("advances the Agent transcript checkpoint across a forwarded tool round trip", async () => {
    const sessionKey = `context-tool-${crypto.randomUUID()}`;
    const bootstrap = "STABLE TOOL RESPONSES INSTRUCTIONS";
    const user = messageItem("user", "inspect");
    const first = agentContextPrompt(bootstrap, [user]);
    const nextRun = (id, text) => ({
      id,
      async *stream() {
        yield { type: "assistant", message: { content: [{ type: "text", text }] } };
      },
      wait: vi.fn().mockResolvedValue({ status: "finished", result: "" }),
      cancel: vi.fn()
    });
    const agent = {
      agentId: "agent-context-tool",
      close: vi.fn(),
      send: vi.fn()
        .mockImplementationOnce(async (_prompt, options) => {
          const result = options.local.customTools.read.execute(
            { path: "README.md" },
            { toolCallId: "sdk-call-read" }
          );
          return {
            id: "run-context-tool-1",
            async *stream() {
              yield { type: "assistant", message: { content: [{ type: "text", text: "checking" }] } };
              yield {
                type: "tool_call",
                call_id: "sdk-call-read",
                name: "read",
                status: "running",
                args: { path: "README.md" }
              };
              await result;
              yield { type: "assistant", message: { content: [{ type: "text", text: "done" }] } };
            },
            wait: vi.fn().mockResolvedValue({ status: "finished", result: "" }),
            cancel: vi.fn()
          };
        })
        .mockResolvedValueOnce(nextRun("run-context-tool-2", "continued"))
    };
    const createAgent = vi.spyOn(Agent, "create").mockResolvedValue(agent);
    const info = vi.spyOn(console, "info").mockImplementation(() => undefined);
    const baseInput = {
      apiKey: "cursor-test-key",
      model: "model-a",
      workingDirectory: "/tmp/project",
      sessionKey,
      clientTools: [{
        name: "read",
        description: "Read a file",
        parameters: {
          type: "object",
          properties: { path: { type: "string" } },
          required: ["path"]
        }
      }],
      supersedePendingRun: false,
      supersededToolCallIds: []
    };

    try {
      const toolOutput = await runLocalAgentBody({
        ...baseInput,
        requestId: "context-tool-call",
        ...first,
        incrementalPrompt: first.prompt,
        hasIncrementalPrompt: false,
        fullReplay: true,
        resumeToolResults: []
      });
      const callId = toolOutput.toolCalls[0].callId;
      const toolCall = {
        value: {
          type: "tool_call",
          callId,
          name: "read",
          arguments: { path: "README.md" }
        },
        prompt: "ASSISTANT TOOL_CALLS: read README.md"
      };
      await expect(runLocalAgentBody({
        ...baseInput,
        requestId: "context-tool-accepted-input-retry",
        ...first,
        incrementalPrompt: "STALE HEURISTIC PROMPT",
        hasIncrementalPrompt: true,
        fullReplay: false,
        resumeToolResults: []
      })).resolves.toEqual(toolOutput);
      const narration = messageItem("assistant", "checking");
      const latchedContext = agentContextPrompt(bootstrap, [user, narration, toolCall]);
      await expect(runLocalAgentBody({
        ...baseInput,
        requestId: "context-tool-latched-retry",
        ...latchedContext,
        incrementalPrompt: "STALE HEURISTIC PROMPT",
        hasIncrementalPrompt: true,
        fullReplay: false,
        resumeToolResults: []
      })).resolves.toEqual(toolOutput);
      const toolResult = {
        value: {
          type: "tool_output",
          callId,
          output: "contents",
          imageCount: 0,
          isError: false
        },
        prompt: "TOOL RESULT: contents"
      };
      const resultContext = agentContextPrompt(bootstrap, [user, toolCall, narration, toolResult]);

      await expect(runLocalAgentBody({
        ...baseInput,
        requestId: "context-tool-result",
        ...resultContext,
        incrementalPrompt: resultContext.prompt,
        hasIncrementalPrompt: true,
        fullReplay: false,
        resumeToolResults: [{ callId, output: "contents", isError: false }]
      })).resolves.toMatchObject({ text: "done" });
      const matched = info.mock.calls
        .map(([message]) => {
          try { return JSON.parse(message); } catch { return null; }
        })
        .find((record) => record?.event === "sdk_tool_results_matched");
      expect(matched).toMatchObject({
        requestId: "context-tool-result",
        pendingRequestId: "context-tool-call",
        agentId: "agent-context-tool",
        runId: "run-context-tool-1"
      });

      const assistant = messageItem("assistant", "done");
      const nextUser = messageItem("user", "next");
      const nextContext = agentContextPrompt(bootstrap, [user, toolCall, narration, toolResult, assistant, nextUser]);
      await runLocalAgentBody({
        ...baseInput,
        requestId: "context-tool-next",
        ...nextContext,
        incrementalPrompt: "STALE HEURISTIC PROMPT",
        hasIncrementalPrompt: true,
        fullReplay: false,
        resumeToolResults: []
      });

      expect(createAgent).toHaveBeenCalledOnce();
      expect(agent.send).toHaveBeenNthCalledWith(
        2,
        "INPUT:\nUSER: next",
        expect.objectContaining({ idempotencyKey: "context-tool-next" })
      );
    } finally {
      info.mockRestore();
      createAgent.mockRestore();
      agent.close();
    }
  });

  it.each([
    ["context-aware", true],
    ["legacy", false]
  ])("returns an internally rejected tool batch to the same %s run", async (_name, contextAware) => {
    const sessionKey = `context-tool-correction-${crypto.randomUUID()}`;
    const bootstrap = "STABLE TOOL RESPONSES INSTRUCTIONS";
    const user = messageItem("user", "inspect");
    const original = agentContextPrompt(bootstrap, [user]);
    let correctedResult;
    const agent = {
      agentId: "agent-context-tool-correction",
      close: vi.fn(),
      send: vi.fn(async (_prompt, options) => {
        const result = options.local.customTools.read.execute(
          { limit: 100 },
          { toolCallId: "sdk-call-rejected" }
        );
        return {
          id: "run-context-tool-correction",
          async *stream() {
            yield { type: "assistant", message: { content: [{ type: "text", text: "checking" }] } };
            yield {
              type: "tool_call",
              call_id: "sdk-call-rejected",
              name: "read",
              status: "running",
              args: { limit: 100 }
            };
            correctedResult = await result;
            yield { type: "assistant", message: { content: [{ type: "text", text: "corrected" }] } };
          },
          wait: vi.fn().mockResolvedValue({ status: "finished", result: "" }),
          cancel: vi.fn()
        };
      })
    };
    const createAgent = vi.spyOn(Agent, "create")
      .mockResolvedValueOnce(agent)
      .mockRejectedValueOnce(new Error("must not create a replacement Agent"));
    const contextInput = contextAware
      ? { ...original, incrementalPrompt: original.prompt }
      : { prompt: "inspect", incrementalPrompt: "inspect" };
    const input = {
      apiKey: "cursor-test-key",
      model: "model-a",
      workingDirectory: "/tmp/project",
      sessionKey,
      clientTools: [{
        name: "read",
        parameters: { type: "object", properties: { path: { type: "string" } }, required: ["path"] }
      }],
      supersedePendingRun: false,
      supersededToolCallIds: [],
      ...contextInput,
      hasIncrementalPrompt: false,
      fullReplay: true
    };

    try {
      const rejected = await runLocalAgentBody({
        ...input,
        requestId: "context-tool-correction-first",
        resumeToolResults: []
      });
      await expect(runLocalAgentBody({
        ...input,
        requestId: "context-tool-correction-result",
        resumeToolResults: [{
          callId: rejected.toolCalls[0].callId,
          output: "The call did not satisfy the current schema.",
          isError: true
        }],
        internalToolCorrection: true
      })).resolves.toMatchObject({ text: "corrected", status: "finished" });

      expect(correctedResult).toMatchObject({
        isError: true,
        content: [{ type: "text", text: "The call did not satisfy the current schema." }]
      });
      expect(createAgent).toHaveBeenCalledOnce();
      expect(agent.send).toHaveBeenCalledOnce();
      expect(agent.close).not.toHaveBeenCalled();
      if (contextAware) {
        expect(JSON.parse(readFileSync(persistedAgentStatePath(input), "utf8"))).toMatchObject({
          version: 3,
          dirty: false,
          transcriptItemHashes: original.agentContext.transcriptItemHashes,
          provisionalTranscriptItemHashes: [
            ...original.agentContext.transcriptItemHashes,
            transcriptHash(messageItem("assistant", "checking").value),
            transcriptHash(messageItem("assistant", "corrected").value)
          ]
        });
      }
    } finally {
      createAgent.mockRestore();
      agent.close();
    }
  });

  it("creates a fresh Agent for a context-aware empty-turn recovery", async () => {
    const sessionKey = `context-empty-recovery-${crypto.randomUUID()}`;
    const current = agentContextPrompt("STABLE RESPONSES INSTRUCTIONS", [messageItem("user", "answer")]);
    const emptyAgent = finishedAgent("agent-context-empty", "");
    const recoveredAgent = finishedAgent("agent-context-recovered", "recovered");
    const createAgent = vi.spyOn(Agent, "create")
      .mockResolvedValueOnce(emptyAgent)
      .mockResolvedValueOnce(recoveredAgent);
    const input = {
      apiKey: "cursor-test-key",
      model: "model-a",
      workingDirectory: "/tmp/project",
      sessionKey,
      clientTools: [],
      resumeToolResults: [],
      supersedePendingRun: false,
      supersededToolCallIds: [],
      ...current,
      incrementalPrompt: current.prompt,
      hasIncrementalPrompt: false,
      fullReplay: true
    };

    try {
      await expect(runLocalAgentBody({ ...input, requestId: "context-empty-first" }))
        .resolves.toMatchObject({ text: "" });
      await expect(runLocalAgentBody({
        ...input,
        requestId: "context-empty-retry",
        fullReplayCause: "empty_turn_recovery"
      })).resolves.toMatchObject({ text: "recovered" });

      expect(createAgent).toHaveBeenCalledTimes(2);
      expect(emptyAgent.close).toHaveBeenCalledOnce();
      expect(recoveredAgent.send).toHaveBeenCalledWith(
        current.prompt,
        expect.objectContaining({ idempotencyKey: "context-empty-retry" })
      );
    } finally {
      createAgent.mockRestore();
      emptyAgent.close();
      recoveredAgent.close();
    }
  });

  it("does not resume persisted state for an empty-turn recovery", async () => {
    const sessionKey = `context-persisted-empty-recovery-${crypto.randomUUID()}`;
    const current = agentContextPrompt("STABLE RESPONSES INSTRUCTIONS", [messageItem("user", "answer")]);
    const input = {
      apiKey: "cursor-test-key",
      model: "model-a",
      workingDirectory: "/tmp/project",
      sessionKey,
      requestId: "context-persisted-empty-retry",
      clientTools: [],
      resumeToolResults: [],
      supersedePendingRun: false,
      supersededToolCallIds: [],
      ...current,
      incrementalPrompt: current.prompt,
      hasIncrementalPrompt: false,
      fullReplay: true,
      fullReplayCause: "empty_turn_recovery"
    };
    seedPersistedAgentState(input, {
      version: 3,
      sdkAgentId: "agent-context-persisted-empty",
      bootstrapFingerprint: current.agentContext.bootstrapFingerprint,
      transcriptItemHashes: current.agentContext.transcriptItemHashes,
      provisionalTranscriptItemHashes: current.agentContext.transcriptItemHashes
    });
    const agent = finishedAgent("agent-context-persisted-empty-replacement", "recovered");
    const resumeAgent = vi.spyOn(Agent, "resume").mockRejectedValue(new Error("must not resume"));
    const createAgent = vi.spyOn(Agent, "create").mockResolvedValue(agent);

    try {
      await expect(runLocalAgentBody(input)).resolves.toMatchObject({ text: "recovered" });
      expect(resumeAgent).not.toHaveBeenCalled();
      expect(createAgent).toHaveBeenCalledOnce();
      expect(agent.send).toHaveBeenCalledWith(
        current.prompt,
        expect.objectContaining({ idempotencyKey: input.requestId })
      );
    } finally {
      resumeAgent.mockRestore();
      createAgent.mockRestore();
      agent.close();
    }
  });

  it("keeps an anonymous callback public ID stable through a context-aware result", async () => {
    const sessionKey = `context-anonymous-tool-${crypto.randomUUID()}`;
    const bootstrap = "STABLE TOOL RESPONSES INSTRUCTIONS";
    const user = messageItem("user", "inspect");
    const first = agentContextPrompt(bootstrap, [user]);
    const agent = {
      agentId: "agent-context-anonymous-tool",
      close: vi.fn(),
      send: vi.fn(async (_prompt, options) => {
        const result = options.local.customTools.read.execute({ path: "README.md" }, {});
        return {
          id: "run-context-anonymous-tool",
          async *stream() {
            await result;
            yield { type: "assistant", message: { content: [{ type: "text", text: "done" }] } };
          },
          wait: vi.fn().mockResolvedValue({ status: "finished", result: "" }),
          cancel: vi.fn()
        };
      })
    };
    const createAgent = vi.spyOn(Agent, "create").mockResolvedValue(agent);
    const baseInput = {
      apiKey: "cursor-test-key",
      model: "model-a",
      workingDirectory: "/tmp/project",
      sessionKey,
      clientTools: [{ name: "read", parameters: { type: "object" } }],
      supersedePendingRun: false,
      supersededToolCallIds: []
    };

    try {
      const toolOutput = await runLocalAgentBody({
        ...baseInput,
        requestId: "context-anonymous-call",
        ...first,
        incrementalPrompt: first.prompt,
        hasIncrementalPrompt: false,
        fullReplay: true,
        resumeToolResults: []
      });
      const callId = toolOutput.toolCalls[0].callId;
      expect(callId).toMatch(/^call_sdk_[a-f0-9]{32}_read$/);
      const toolCall = {
        value: { type: "tool_call", callId, name: "read", arguments: { path: "README.md" } },
        prompt: "ASSISTANT TOOL_CALLS: read README.md"
      };
      const toolResult = {
        value: { type: "tool_output", callId, output: "contents", imageCount: 0, isError: false },
        prompt: "TOOL RESULT: contents"
      };
      const continuation = agentContextPrompt(bootstrap, [user, toolCall, toolResult]);
      await expect(runLocalAgentBody({
        ...baseInput,
        requestId: "context-anonymous-result",
        ...continuation,
        incrementalPrompt: continuation.prompt,
        hasIncrementalPrompt: true,
        fullReplay: false,
        resumeToolResults: [{ callId, output: "contents", isError: false }]
      })).resolves.toMatchObject({ text: "done" });

      expect(createAgent).toHaveBeenCalledOnce();
      expect(agent.send).toHaveBeenCalledOnce();
    } finally {
      createAgent.mockRestore();
      agent.close();
    }
  });

  it("annotates a context-aware aborted turn on the active Run", async () => {
    const sessionKey = `context-interrupt-steer-${crypto.randomUUID()}`;
    const bootstrap = "STABLE TOOL RESPONSES INSTRUCTIONS";
    const user = messageItem("user", "inspect");
    const original = agentContextPrompt(bootstrap, [user]);
    let settledResult;
    const agent = {
      agentId: "agent-context-interrupt-steer",
      close: vi.fn(),
      send: vi.fn()
    };
    const createAgent = vi.spyOn(Agent, "create").mockRejectedValue(new Error("must not create"));
    const inputBase = {
      apiKey: "cursor-test-key",
      model: "model-a",
      workingDirectory: "/tmp/project",
      sessionKey,
      clientTools: [],
      supersedePendingRun: true,
      supersedingTurnAborted: true
    };
    const pending = createPendingAgentRun(
      agentCacheKey(inputBase),
      { agent },
      "context-interrupt-original",
      sessionKey,
      original.agentContext
    );
    pending.model = inputBase.model;
    const result = parkPendingToolCall(pending, {
      callId: "sdk-call-interrupt",
      toolCall: { type: "exec", args: { command: "old command" } }
    });
    const exposed = await waitForPendingAgentEvent(pending);
    const callId = exposed.toolCalls[0].callId;
    const oldRun = {
      id: "run-context-interrupted",
      async *stream() {
        settledResult = await result;
      },
      wait: vi.fn().mockResolvedValue({ status: "finished", result: "" }),
      cancel: vi.fn().mockResolvedValue(undefined)
    };
    await attachPendingAgentRun(pending, oldRun);
    pending.completionPromise = consumePendingAgentRun(pending, oldRun);
    const toolCall = {
      value: { type: "tool_call", callId, name: "exec", arguments: { command: "old command" } },
      prompt: "ASSISTANT TOOL_CALLS: exec old command"
    };
    const toolResult = {
      value: { type: "tool_output", callId, output: "stopped", imageCount: 0, isError: false },
      prompt: "TOOL RESULT: stopped"
    };
    const aborted = messageItem("assistant", "Reply operation aborted by user.");
    const marker = messageItem("developer", "<turn_aborted>");
    const nextUser = messageItem("user", "Change direction");
    const current = agentContextPrompt(bootstrap, [user, toolCall, toolResult, aborted, marker, nextUser]);
    const followUp = [aborted.prompt, marker.prompt, nextUser.prompt].join("\n");

    try {
      const outputPromise = runLocalAgentBody({
        ...inputBase,
        requestId: "context-interrupt-follow-up",
        ...current,
        incrementalPrompt: followUp,
        hasIncrementalPrompt: true,
        fullReplay: false,
        resumeToolResults: [{ callId, output: "stopped", isError: false }],
        supersededToolCallIds: [callId]
      });
      await expect(outputPromise).resolves.toMatchObject({ status: "finished" });

      expect(settledResult).toContain("stopped");
      expect(settledResult).toContain(`<user_interjection>\nINPUT:\n${followUp}\n</user_interjection>`);
      expect(oldRun.cancel).not.toHaveBeenCalled();
      expect(agent.close).not.toHaveBeenCalled();
      expect(agent.send).not.toHaveBeenCalled();
      expect(createAgent).not.toHaveBeenCalled();
    } finally {
      createAgent.mockRestore();
      agent.close();
    }
  });

  it.each(["active", "cached", "snapshot unavailable", "journal failure"])("retains the accepted continuation snapshot for %s divergence", async (mode) => {
    const sessionKey = `context-snapshot-${crypto.randomUUID()}`;
    const user = messageItem("user", "inspect");
    const original = agentContextPrompt("STABLE BOOTSTRAP", [user]);
    let firstCallback;
    let secondCallback;
    const oldRun = {
      id: "run-snapshot-old",
      cancel: vi.fn(),
      wait: vi.fn().mockResolvedValue({ status: "finished", result: "" })
    };
    const oldAgent = {
      agentId: "agent-snapshot-old",
      close: vi.fn(),
      send: vi.fn(async (_prompt, options) => {
        firstCallback = options.local.customTools.read.execute({ path: "one" }, { toolCallId: "sdk-one" });
        return {
          ...oldRun,
          async *stream() {
            await firstCallback;
            secondCallback = options.local.customTools.read.execute({ path: "two" }, { toolCallId: "sdk-two" });
            await secondCallback;
            yield { type: "assistant", message: { content: [{ type: "text", text: "done" }] } };
          }
        };
      })
    };
    const newAgent = finishedAgent("agent-snapshot-new", "replacement answer");
    const createAgent = vi.spyOn(Agent, "create").mockResolvedValueOnce(oldAgent).mockResolvedValueOnce(newAgent);
    const info = vi.spyOn(console, "info").mockImplementation((message) => {
      if (mode === "journal failure" && ["trajectory_context_replacement", "trajectory_observation_error"].includes(JSON.parse(message).event)) {
        throw new Error("injected journal failure");
      }
    });
    const baseInput = {
      apiKey: "cursor-test-key",
      model: "model-a",
      workingDirectory: "/tmp/project",
      sessionKey,
      clientTools: [{ name: "read", parameters: { type: "object", properties: { path: { type: "string" } } } }],
      resumeToolResults: [],
      hasIncrementalPrompt: true,
      fullReplay: false,
      incrementalPrompt: "STALE HEURISTIC PROMPT"
    };
    const callItem = (callId, path) => ({
      value: { type: "tool_call", callId, name: "read", arguments: { path } },
      prompt: `ASSISTANT TOOL_CALLS: read ${path}`
    });
    const resultItem = (callId, output) => ({
      value: { type: "tool_output", callId, output, imageCount: 0, isError: false },
      prompt: `TOOL RESULT: ${output}`
    });
    const prefix = "x".repeat(400);
    try {
      const first = await runLocalAgentBody({ ...baseInput, ...original, requestId: "snapshot-initial" });
      const firstId = first.toolCalls[0].callId;
      const acceptedItems = [user, callItem(firstId, "one"), resultItem(firstId, `${prefix}original`)];
      const continuation = agentContextPrompt("STABLE BOOTSTRAP", acceptedItems);
      if (mode === "snapshot unavailable") continuation.agentContext.promptTextChars += 1;
      const second = await runLocalAgentBody({
        ...baseInput, ...continuation, requestId: "snapshot-continuation",
        resumeToolResults: [{ callId: firstId, output: `${prefix}original`, isError: false }]
      });
      await expect(firstCallback).resolves.toBe(`${prefix}original`);
      expect(createAgent).toHaveBeenCalledOnce();
      expect(oldRun.cancel).not.toHaveBeenCalled();
      expect(jsonLogRecords(info, "trajectory_context_replacement")).toHaveLength(0);
      const secondId = second.toolCalls[0].callId;
      const completeItems = [...acceptedItems, callItem(secondId, "two"), resultItem(secondId, "second result")];
      if (mode === "cached") {
        await runLocalAgentBody({
          ...baseInput, ...agentContextPrompt("STABLE BOOTSTRAP", completeItems), requestId: "snapshot-terminal",
          resumeToolResults: [{ callId: secondId, output: "second result", isError: false }]
        });
        completeItems.push(messageItem("assistant", "done"), messageItem("user", "next"));
      }
      completeItems[2] = resultItem(firstId, `${prefix}edited`);
      const changed = agentContextPrompt("STABLE BOOTSTRAP", completeItems);
      await expect(runLocalAgentBody({
        ...baseInput, ...changed, requestId: "snapshot-replacement",
        resumeToolResults: mode === "cached" ? [] : [{ callId: secondId, output: "second result", isError: false }]
      })).resolves.toMatchObject({ text: "replacement answer" });
      await expect(secondCallback).resolves.toBe("second result");
      expect(oldAgent.close).toHaveBeenCalledOnce();
      expect(createAgent).toHaveBeenCalledTimes(2);
      expect(newAgent.send.mock.calls[0][0]).toContain(changed.prompt);
      const replay = jsonLogRecords(info, "trajectory_replay").at(-1);
      expect(replay).toMatchObject({
        replayCause: "agent_transcript_diverged",
        divergedItemIndex: 2,
        knownItemHash: continuation.agentContext.transcriptItemHashes[2],
        clientItemHash: changed.agentContext.transcriptItemHashes[2]
      });
      if (mode === "snapshot unavailable") {
        expect(replay.knownItemPreview).toBeUndefined();
        expect(replay.knownRequestId).toBeUndefined();
      } else {
        expect(replay).toMatchObject({
          knownRequestId: mode === "cached" ? "snapshot-terminal" : "snapshot-continuation",
          divergedCharOffset: "TOOL RESULT: ".length + prefix.length
        });
        expect(replay.knownItemPreview).toContain("original");
        expect(replay.divergedItemPreview).toContain("edited");
        expect(replay.knownItemPreview.length).toBeLessThanOrEqual(200);
        expect(replay.divergedItemPreview.length).toBeLessThanOrEqual(200);
      }
      expect(oldRun.cancel).toHaveBeenCalledTimes(mode === "cached" ? 0 : 1);
    } finally {
      info.mockRestore();
      createAgent.mockRestore();
      oldAgent.close();
      newAgent.close();
    }
  });

  it.each(["bootstrap", "transcript", "truncated", "observation failure"])("settles an exposed tool result before replacing a pending Agent: %s", async (change) => {
    const sessionKey = `context-pending-divergence-${crypto.randomUUID()}`;
    const user = messageItem("user", "inspect");
    const original = agentContextPrompt("BOOTSTRAP V1", [user]);
    const inputBase = {
      apiKey: "cursor-test-key",
      model: "model-a",
      workingDirectory: "/tmp/project",
      sessionKey,
      clientTools: [],
      supersedePendingRun: false,
      supersededToolCallIds: []
    };
    const oldAgent = { agentId: "agent-pending-old", close: vi.fn() };
    const pending = createPendingAgentRun(
      agentCacheKey(inputBase),
      { agent: oldAgent },
      "context-pending-original",
      sessionKey,
      original.agentContext
    );
    pending.model = inputBase.model;
    pending.actor.agentEntry.contextSnapshot = {
      requestId: "context-pending-original",
      prompt: original.prompt,
      hashes: original.agentContext.transcriptItemHashes,
      offsets: original.agentContext.transcriptItemOffsets,
      endOffset: original.agentContext.transcriptEndOffset
    };
    const callback = parkPendingToolCall(pending, {
      callId: "sdk-call-read",
      toolCall: { type: "read", args: { path: "README.md" } }
    });
    pending.readyBatch = new Set(pending.parked.keys());
    const oldRun = { id: "run-pending-old", cancel: vi.fn() };
    await attachPendingAgentRun(pending, oldRun);
    pending.completionPromise = Promise.resolve({ usage: null });
    const exposed = await waitForPendingAgentEvent(pending);
    const callId = exposed.toolCalls[0].callId;
    const toolCall = {
      value: {
        type: "tool_call",
        callId,
        name: "read",
        arguments: { path: "README.md" }
      },
      prompt: "ASSISTANT TOOL_CALLS: read README.md"
    };
    const toolResult = {
      value: {
        type: "tool_output",
        callId,
        output: "contents",
        imageCount: 0,
        isError: false
      },
      prompt: "TOOL RESULT: contents"
    };
    const changed = agentContextPrompt(
      change === "bootstrap" ? "BOOTSTRAP V2" : "BOOTSTRAP V1",
      change === "truncated" ? [] : [change === "bootstrap" ? user : messageItem("user", "edited"), toolCall, toolResult]
    );
    if (change === "observation failure") {
      Object.defineProperty(pending.actor.agentEntry.contextSnapshot, "offsets", {
        get() { throw new Error("injected observation failure"); }
      });
    }
    const newAgent = finishedAgent("agent-pending-new", "replacement answer");
    const createAgent = vi.spyOn(Agent, "create").mockResolvedValue(newAgent);
    const info = vi.spyOn(console, "info").mockImplementation(() => undefined);

    try {
      await runLocalAgentBody({
        ...inputBase,
        requestId: "context-pending-replacement",
        ...changed,
        incrementalPrompt: "STALE HEURISTIC PROMPT",
        hasIncrementalPrompt: true,
        fullReplay: false,
        resumeToolResults: [{ callId, output: "contents", isError: false }]
      });

      await expect(callback).resolves.toBe("contents");
      expect(oldRun.cancel).toHaveBeenCalledOnce();
      expect(oldAgent.close).toHaveBeenCalledOnce();
      expect(createAgent).toHaveBeenCalledOnce();
      expect(newAgent.send.mock.calls[0][0]).toMatch(new RegExp(`^${changed.prompt}`));
      const selection = info.mock.calls
        .map(([message]) => {
          try { return JSON.parse(message); } catch { return null; }
        })
        .find((record) => record?.event === "sdk_prompt_selected");
      expect(selection).toMatchObject({
        promptSource: "created-full",
        replayCause: change === "bootstrap" ? "agent_bootstrap_mismatch" : "agent_transcript_diverged"
      });
      const replacement = jsonLogRecords(info, "trajectory_context_replacement").at(-1);
      expect(replacement).toMatchObject({
        requestId: "context-pending-replacement",
        agentId: oldAgent.agentId,
        runId: oldRun.id,
        resumeToolResultsCount: 1,
        supersedePendingRun: false
      });
      const replacementCall = info.mock.calls.findIndex(([message]) => JSON.parse(message).event === "trajectory_context_replacement");
      expect(info.mock.invocationCallOrder[replacementCall]).toBeLessThan(oldRun.cancel.mock.invocationCallOrder[0]);
      if (change === "transcript") {
        const detail = {
          divergenceKind: "item_mismatch",
          divergedItemIndex: 0,
          knownTranscriptItemCount: 1,
          clientTranscriptItemCount: 3,
          knownItemHash: original.agentContext.transcriptItemHashes[0],
          clientItemHash: changed.agentContext.transcriptItemHashes[0],
          knownRequestId: "context-pending-original",
          knownItemPreview: "USER: inspect",
          divergedItemPreview: "USER: edited"
        };
        expect(replacement).toMatchObject(detail);
        expect(jsonLogRecords(info, "trajectory_replay").at(-1)).toMatchObject(detail);
      } else if (change === "truncated") {
        expect(replacement).toMatchObject({
          divergenceKind: "client_history_truncated",
          divergedItemIndex: 0,
          knownTranscriptItemCount: 1,
          clientTranscriptItemCount: 0
        });
        expect(replacement.knownItemPreview).toBeUndefined();
      } else if (change === "observation failure") {
        expect(jsonLogRecords(info, "trajectory_observation_error")).toContainEqual(expect.objectContaining({
          scope: "context_divergence"
        }));
      }
    } finally {
      info.mockRestore();
      createAgent.mockRestore();
      oldAgent.close();
      newAgent.close();
    }
  });

  it("replaces an active Agent when provisional output diverges from a new turn", async () => {
    const sessionKey = `context-active-provisional-divergence-${crypto.randomUUID()}`;
    const bootstrap = "STABLE RESPONSES INSTRUCTIONS";
    const user = messageItem("user", "inspect");
    const original = agentContextPrompt(bootstrap, [user]);
    const oldAgent = { agentId: "agent-active-provisional-old", close: vi.fn() };
    const inputBase = {
      apiKey: "cursor-test-key",
      model: "model-a",
      workingDirectory: "/tmp/project",
      sessionKey,
      clientTools: [],
      resumeToolResults: [],
      supersedePendingRun: false,
      supersededToolCallIds: []
    };
    const pending = createPendingAgentRun(
      agentCacheKey(inputBase),
      { agent: oldAgent },
      "context-active-provisional-original",
      sessionKey,
      original.agentContext
    );
    pending.model = inputBase.model;
    pending.transcriptItemHashes.push(transcriptHash(messageItem("assistant", "partial").value));
    const oldRun = { id: "run-active-provisional-old", cancel: vi.fn() };
    await attachPendingAgentRun(pending, oldRun);
    pending.completionPromise = Promise.resolve({ usage: null });

    const marker = messageItem("developer", "<turn_aborted>");
    const nextUser = messageItem("user", "continue");
    const current = agentContextPrompt(bootstrap, [user, marker, nextUser]);
    const newAgent = finishedAgent("agent-active-provisional-new", "replacement answer");
    const createAgent = vi.spyOn(Agent, "create").mockResolvedValue(newAgent);
    const info = vi.spyOn(console, "info").mockImplementation(() => undefined);

    try {
      await expect(runLocalAgentBody({
        ...inputBase,
        requestId: "context-active-provisional-replacement",
        ...current,
        incrementalPrompt: `${marker.prompt}\n${nextUser.prompt}`,
        hasIncrementalPrompt: true,
        fullReplay: false
      })).resolves.toMatchObject({ text: "replacement answer" });

      expect(oldRun.cancel).toHaveBeenCalledOnce();
      expect(oldAgent.close).toHaveBeenCalledOnce();
      expect(createAgent).toHaveBeenCalledOnce();
      expect(newAgent.send.mock.calls[0][0]).toMatch(new RegExp(`^${current.prompt}`));
      const selection = info.mock.calls
        .map(([message]) => {
          try { return JSON.parse(message); } catch { return null; }
        })
        .find((record) => record?.event === "sdk_prompt_selected");
      expect(selection).toMatchObject({
        promptSource: "created-full",
        replayCause: "agent_provisional_transcript_diverged"
      });
      expect(jsonLogRecords(info, "trajectory_replay").at(-1)).toMatchObject({
        divergenceKind: "item_mismatch",
        divergedItemIndex: 1,
        knownTranscriptItemCount: 2,
        clientTranscriptItemCount: 3,
        knownItemHash: transcriptHash(messageItem("assistant", "partial").value),
        clientItemHash: transcriptHash(marker.value)
      });
    } finally {
      info.mockRestore();
      createAgent.mockRestore();
      oldAgent.close();
      newAgent.close();
    }
  });

  it("resumes persisted context state and renders the missing transcript suffix", async () => {
    const sessionKey = `context-persisted-${crypto.randomUUID()}`;
    const bootstrap = "STABLE PERSISTED RESPONSES INSTRUCTIONS";
    const user = messageItem("user", "one");
    const assistant = messageItem("assistant", "answer");
    const nextUser = messageItem("user", "two");
    const current = agentContextPrompt(bootstrap, [user, assistant, nextUser]);
    const input = {
      apiKey: "cursor-test-key",
      model: "model-a",
      workingDirectory: "/tmp/project",
      sessionKey,
      requestId: "context-persisted-next",
      ...current,
      incrementalPrompt: "STALE HEURISTIC PROMPT",
      hasIncrementalPrompt: false,
      fullReplay: true,
      clientTools: [],
      resumeToolResults: [],
      supersedePendingRun: false,
      supersededToolCallIds: []
    };
    seedPersistedAgentState(input, {
      version: 3,
      sdkAgentId: "agent-context-persisted",
      bootstrapFingerprint: current.agentContext.bootstrapFingerprint,
      transcriptItemHashes: current.agentContext.transcriptItemHashes.slice(0, 1),
      provisionalTranscriptItemHashes: current.agentContext.transcriptItemHashes.slice(0, 2)
    });
    const agent = finishedAgent("agent-context-persisted", "next answer");
    const resumeAgent = vi.spyOn(Agent, "resume").mockResolvedValue(agent);
    const createAgent = vi.spyOn(Agent, "create").mockRejectedValue(new Error("must not create"));

    try {
      await runLocalAgentBody(input);

      expect(resumeAgent).toHaveBeenCalledWith("agent-context-persisted", localAgentCreateOptions(input));
      expect(agent.send).toHaveBeenCalledWith(
        "INPUT:\nUSER: two",
        expect.objectContaining({ idempotencyKey: input.requestId })
      );
      expect(JSON.parse(readFileSync(persistedAgentStatePath(input), "utf8"))).toMatchObject({
        version: 3,
        dirty: false,
        bootstrapFingerprint: current.agentContext.bootstrapFingerprint,
        transcriptItemHashes: current.agentContext.transcriptItemHashes,
        provisionalTranscriptItemHashes: [
          ...current.agentContext.transcriptItemHashes,
          transcriptHash(messageItem("assistant", "next answer").value)
        ]
      });
    } finally {
      resumeAgent.mockRestore();
      createAgent.mockRestore();
      agent.close();
    }
  });

  it("creates a fresh Agent when persisted provisional output diverges", async () => {
    const bootstrap = "STABLE PERSISTED RESPONSES INSTRUCTIONS";
    const user = messageItem("user", "one");
    const marker = messageItem("developer", "<turn_aborted>");
    const nextUser = messageItem("user", "continue");
    const current = agentContextPrompt(bootstrap, [user, marker, nextUser]);
    const input = {
      apiKey: "cursor-test-key",
      model: "model-a",
      workingDirectory: "/tmp/project",
      sessionKey: `context-persisted-aborted-${crypto.randomUUID()}`,
      requestId: "context-persisted-aborted-next",
      ...current,
      incrementalPrompt: "STALE HEURISTIC PROMPT",
      hasIncrementalPrompt: true,
      fullReplay: false,
      clientTools: [],
      resumeToolResults: [],
      supersedePendingRun: false,
      supersededToolCallIds: []
    };
    seedPersistedAgentState(input, {
      version: 3,
      sdkAgentId: "agent-context-persisted-aborted",
      bootstrapFingerprint: current.agentContext.bootstrapFingerprint,
      transcriptItemHashes: current.agentContext.transcriptItemHashes.slice(0, 1),
      provisionalTranscriptItemHashes: [
        current.agentContext.transcriptItemHashes[0],
        transcriptHash(messageItem("assistant", "late answer").value)
      ]
    });
    const agent = finishedAgent("agent-context-persisted-aborted-replacement", "continued");
    const resumeAgent = vi.spyOn(Agent, "resume").mockRejectedValue(new Error("must not resume"));
    const createAgent = vi.spyOn(Agent, "create").mockResolvedValue(agent);
    const info = vi.spyOn(console, "info").mockImplementation(() => undefined);

    try {
      await expect(runLocalAgentBody(input)).resolves.toMatchObject({ text: "continued" });

      expect(resumeAgent).not.toHaveBeenCalled();
      expect(createAgent).toHaveBeenCalledOnce();
      expect(agent.send).toHaveBeenCalledWith(
        expect.stringMatching(/^STABLE PERSISTED RESPONSES INSTRUCTIONS\nINPUT:\n[\s\S]+\n\n\[cursor2response recovery\]/),
        expect.objectContaining({ idempotencyKey: input.requestId })
      );
      const selection = info.mock.calls
        .map(([message]) => {
          try { return JSON.parse(message); } catch { return null; }
        })
        .find((record) => record?.event === "sdk_prompt_selected");
      expect(selection).toMatchObject({
        promptSource: "created-full",
        replayCause: "agent_provisional_transcript_diverged"
      });
    } finally {
      info.mockRestore();
      resumeAgent.mockRestore();
      createAgent.mockRestore();
      agent.close();
    }
  });

  it.each([false, true])(
    "does not resume persisted state for an equal authoritative transcript (provisional extended: %s)",
    async (provisionalExtended) => {
      const sessionKey = `context-persisted-equal-${crypto.randomUUID()}`;
      const current = agentContextPrompt("STABLE RESPONSES INSTRUCTIONS", [
        messageItem("user", "one"),
        messageItem("assistant", "answer")
      ]);
      const input = {
        apiKey: "cursor-test-key",
        model: "model-a",
        workingDirectory: "/tmp/project",
        sessionKey,
        requestId: "context-persisted-equal",
        ...current,
        incrementalPrompt: "STALE HEURISTIC PROMPT",
        hasIncrementalPrompt: true,
        fullReplay: false,
        clientTools: [],
        resumeToolResults: [],
        supersedePendingRun: false,
        supersededToolCallIds: []
      };
      seedPersistedAgentState(input, {
        version: 3,
        sdkAgentId: "agent-context-persisted-equal",
        bootstrapFingerprint: current.agentContext.bootstrapFingerprint,
        transcriptItemHashes: current.agentContext.transcriptItemHashes,
        provisionalTranscriptItemHashes: provisionalExtended
          ? [
              ...current.agentContext.transcriptItemHashes,
              transcriptHash(messageItem("assistant", "late answer").value)
            ]
          : current.agentContext.transcriptItemHashes
      });
      const resumeAgent = vi.spyOn(Agent, "resume").mockRejectedValue(new Error("must not resume"));
      const createAgent = vi.spyOn(Agent, "create").mockRejectedValue(new Error("must not create"));

      try {
        await expect(runLocalAgentBody(input)).rejects.toMatchObject({
          status: 409,
          code: "cursor_sdk_transcript_not_extended"
        });
        expect(resumeAgent).not.toHaveBeenCalled();
        expect(createAgent).not.toHaveBeenCalled();
      } finally {
        resumeAgent.mockRestore();
        createAgent.mockRestore();
      }
    }
  );

  it.each([1, 2])("does not resume persisted state v%s for a context-aware request", async (version) => {
    const sessionKey = `context-legacy-${crypto.randomUUID()}`;
    const current = agentContextPrompt("STABLE RESPONSES INSTRUCTIONS", [messageItem("user", "one")]);
    const input = {
      apiKey: "cursor-test-key",
      model: "model-a",
      workingDirectory: "/tmp/project",
      sessionKey,
      requestId: "context-legacy-next",
      ...current,
      incrementalPrompt: "USER: one",
      hasIncrementalPrompt: true,
      fullReplay: false,
      clientTools: [],
      resumeToolResults: [],
      supersedePendingRun: false,
      supersededToolCallIds: []
    };
    seedPersistedAgentState(input, version === 1
      ? {}
      : {
          version,
          bootstrapFingerprint: current.agentContext.bootstrapFingerprint,
          transcriptItemHashes: current.agentContext.transcriptItemHashes
        });
    const agent = finishedAgent("agent-context-legacy-replacement", "answer");
    const resumeAgent = vi.spyOn(Agent, "resume").mockRejectedValue(new Error("must not resume"));
    const createAgent = vi.spyOn(Agent, "create").mockResolvedValue(agent);
    const info = vi.spyOn(console, "info").mockImplementation(() => undefined);

    try {
      await runLocalAgentBody(input);

      expect(resumeAgent).not.toHaveBeenCalled();
      expect(createAgent).toHaveBeenCalledOnce();
      const selection = info.mock.calls
        .map(([message]) => {
          try { return JSON.parse(message); } catch { return null; }
        })
        .find((record) => record?.event === "sdk_prompt_selected");
      expect(selection).toMatchObject({
        promptSource: "created-full",
        replayCause: "agent_context_missing"
      });
    } finally {
      info.mockRestore();
      resumeAgent.mockRestore();
      createAgent.mockRestore();
      agent.close();
    }
  });

  it.each([
    [1, {}],
    [2, { version: 2, bootstrapFingerprint: null, transcriptItemHashes: null }],
    [3, {
      version: 3,
      bootstrapFingerprint: null,
      transcriptItemHashes: null,
      provisionalTranscriptItemHashes: null
    }]
  ])("resumes a clean persisted v%s Agent for a legacy caller", async (version, stateOverrides) => {
    const input = {
      apiKey: "cursor-test-key",
      model: "grok-4.6",
      workingDirectory: "/tmp/project",
      sessionKey: `persisted-resume-v${version}-${crypto.randomUUID()}`,
      requestId: "request-persisted-resume",
      prompt: "full transcript",
      incrementalPrompt: "latest user turn",
      hasIncrementalPrompt: true,
      clientTools: [],
      resumeToolResults: [{ callId: "stale-call", output: "aborted" }],
      supersedePendingRun: true,
      supersededToolCallIds: ["stale-call"],
      fullReplay: false
    };
    seedPersistedAgentState(input, stateOverrides);
    const agent = finishedAgent("agent-resumed", "resumed answer");
    agent.send.mockImplementationOnce(async (prompt) => {
      expect(JSON.parse(readFileSync(persistedAgentStatePath(input), "utf8"))).toMatchObject({
        sdkAgentId: "agent-resumed",
        model: input.model,
        dirty: true
      });
      return {
        id: "run-agent-resumed",
        async *stream() {
          yield { type: "assistant", message: { content: [{ type: "text", text: "resumed answer" }] } };
        },
        wait: vi.fn().mockResolvedValue({ status: "finished", result: "" }),
        cancel: vi.fn()
      };
    });
    const resumeAgent = vi.spyOn(Agent, "resume").mockResolvedValue(agent);
    const createAgent = vi.spyOn(Agent, "create").mockRejectedValue(new Error("must not create"));
    const info = vi.spyOn(console, "info").mockImplementation(() => undefined);

    try {
      await expect(runLocalAgentBody(input)).resolves.toMatchObject({ text: "resumed answer" });

      expect(resumeAgent).toHaveBeenCalledWith("agent-persisted", localAgentCreateOptions(input));
      expect(createAgent).not.toHaveBeenCalled();
      expect(agent.send).toHaveBeenCalledWith(
        "latest user turn",
        expect.objectContaining({ idempotencyKey: input.requestId })
      );
      expect(JSON.parse(readFileSync(persistedAgentStatePath(input), "utf8"))).toMatchObject({
        version: 3,
        sdkAgentId: "agent-resumed",
        model: input.model,
        dirty: false,
        bootstrapFingerprint: null,
        transcriptItemHashes: null,
        provisionalTranscriptItemHashes: null
      });
      expect(statSync(agentStateTestContext.directory).mode & 0o777).toBe(0o700);
      expect(statSync(persistedAgentStatePath(input)).mode & 0o777).toBe(0o600);
      const selection = info.mock.calls
        .map(([message]) => {
          try { return JSON.parse(message); } catch { return null; }
        })
        .find((record) => record?.event === "sdk_prompt_selected");
      expect(selection).toMatchObject({
        agentCacheHit: false,
        agentResumed: true,
        sentPromptChars: "latest user turn".length,
        promptSource: "resumed-incremental",
        recoverySuffixApplied: false
      });
    } finally {
      info.mockRestore();
      resumeAgent.mockRestore();
      createAgent.mockRestore();
      agent.close();
    }
  });

  it.each([
    ["missing state", null, false, "agent_state_missing"],
    ["dirty state", { dirty: true }, false, "agent_state_dirty"],
    ["model-mismatched state", { model: "composer-2.5" }, false, "agent_model_mismatch"],
    ["resume failure", {}, true, "agent_resume_failed"]
  ])("creates a recovery Agent with a suffix for %s", async (_name, stateOverrides, shouldResume, replayCause) => {
    const input = {
      apiKey: "cursor-test-key",
      model: "grok-4.6",
      workingDirectory: "/tmp/project",
      sessionKey: `created-recovery-${crypto.randomUUID()}`,
      requestId: "request-created-recovery",
      prompt: "full transcript",
      incrementalPrompt: "latest user turn",
      hasIncrementalPrompt: true,
      clientTools: [],
      resumeToolResults: [],
      supersedePendingRun: false,
      supersededToolCallIds: [],
      fullReplay: false
    };
    if (stateOverrides !== null) seedPersistedAgentState(input, stateOverrides);
    const agent = finishedAgent(`agent-created-${crypto.randomUUID()}`, "created answer");
    const resumeAgent = vi.spyOn(Agent, "resume").mockRejectedValue(new Error("resume unavailable"));
    const createAgent = vi.spyOn(Agent, "create").mockResolvedValue(agent);
    const info = vi.spyOn(console, "info").mockImplementation(() => undefined);

    try {
      await expect(runLocalAgentBody(input)).resolves.toMatchObject({ text: "created answer" });

      expect(resumeAgent).toHaveBeenCalledTimes(shouldResume ? 1 : 0);
      expect(createAgent).toHaveBeenCalledOnce();
      const sentPrompt = agent.send.mock.calls[0][0];
      expect(sentPrompt).toMatch(/^full transcript\n\n\[cursor2response recovery\]/);
      expect(sentPrompt).toContain("Continue from the latest user message");
      const selection = info.mock.calls
        .map(([message]) => {
          try { return JSON.parse(message); } catch { return null; }
        })
        .find((record) => record?.event === "sdk_prompt_selected");
      expect(selection).toMatchObject({
        agentCacheHit: false,
        agentResumed: false,
        sentPromptChars: sentPrompt.length,
        promptSource: "created-full",
        replayCause,
        recoverySuffixApplied: true
      });
    } finally {
      info.mockRestore();
      resumeAgent.mockRestore();
      createAgent.mockRestore();
      agent.close();
    }
  });

});
