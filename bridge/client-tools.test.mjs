import { afterAll, describe, expect, it, vi } from "vitest";
import { spawn, spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdirSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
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
  it("does not cancel SDK glob calls on directory-only partial arguments", () => {
    const partial = normalizeSDKToolCall({
      type: "glob",
      args: { targetDirectory: "." }
    });

    expect(partial).toEqual({
      name: "glob",
      arguments: { targetDirectory: "." }
    });
    expect(isForwardableSDKToolCall(partial)).toBe(false);
  });

  it("allows SDK glob calls once a real pattern is present", () => {
    expect(isForwardableSDKToolCall({ name: "glob", arguments: { globPattern: "**/*.tsx", targetDirectory: "." } })).toBe(true);
    expect(isForwardableSDKToolCall({ name: "glob", arguments: { glob_pattern: "*.tsx", targeting: "src" } })).toBe(true);
    expect(isForwardableSDKToolCall({ name: "glob", arguments: { targeting: "/tmp/project/src/**/*.tsx" } })).toBe(true);
  });

  it("ignores partial SDK tool calls even when their partial arguments look forwardable", () => {
    const update = {
      type: "partial-tool-call",
      toolCall: {
        type: "shell",
        args: { command: "cat > package.json <<'EOF'\n{\"scripts\"" }
      }
    };

    expect(toolCallFromDelta(update)).toBe(null);
  });

  it("extracts SDK tool-call starts for early bridge-side cancellation", () => {
    const update = {
      type: "tool-call-started",
      toolCall: {
        type: "shell",
        args: { command: "printf OK" }
      }
    };

    const normalized = normalizeSDKToolCall(toolCallFromDelta(update));

    expect(normalized).toEqual({
      name: "shell",
      arguments: { command: "printf OK" }
    });
    expect(isForwardableSDKToolCall(normalized)).toBe(true);
  });

  it("requires both provider and tool names for SDK MCP forwarding", () => {
    expect(isForwardableSDKToolCall({ name: "mcp", arguments: { providerIdentifier: "client" } })).toBe(false);
    expect(isForwardableSDKToolCall({ name: "mcp", arguments: { providerIdentifier: "client", toolName: "glob" } })).toBe(false);
    expect(isForwardableSDKToolCall({ name: "glob", arguments: { globPattern: "**/*" } })).toBe(true);
  });

  it("requires complete non-file SDK builtin tool arguments before forwarding", () => {
    expect(isForwardableSDKToolCall({ name: "readLints", arguments: { cwd: "." } })).toBe(false);
    expect(isForwardableSDKToolCall({ name: "readLints", arguments: { paths: [] } })).toBe(false);
    expect(isForwardableSDKToolCall({ name: "readLints", arguments: { paths: ["src/App.tsx"] } })).toBe(true);
    expect(isForwardableSDKToolCall({ name: "readLints", arguments: { filePath: "src/App.tsx" } })).toBe(true);

    expect(isForwardableSDKToolCall({ name: "semSearch", arguments: { targetDirectories: ["src"] } })).toBe(false);
    expect(isForwardableSDKToolCall({ name: "semSearch", arguments: { query: "submit button" } })).toBe(true);
    expect(isForwardableSDKToolCall({ name: "semSearch", arguments: { search_query: "submit button", targetDirectories: ["src"] } })).toBe(true);

    expect(isForwardableSDKToolCall({ name: "todowrite", arguments: { status: "in_progress" } })).toBe(false);
    expect(isForwardableSDKToolCall({ name: "todowrite", arguments: { todos: [] } })).toBe(true);
    expect(isForwardableSDKToolCall({ name: "todowrite", arguments: { taskList: [{ content: "Build app" }] } })).toBe(true);

    expect(isForwardableSDKToolCall({ name: "task", arguments: { description: "Inspect app" } })).toBe(false);
    expect(isForwardableSDKToolCall({ name: "task", arguments: { description: "Inspect app", prompt: "Find the entrypoint" } })).toBe(true);

    expect(isForwardableSDKToolCall({ name: "createPlan", arguments: { status: "in_progress" } })).toBe(false);
    expect(isForwardableSDKToolCall({ name: "createPlan", arguments: { plan: "Build and verify the app" } })).toBe(true);
    expect(isForwardableSDKToolCall({ name: "createPlan", arguments: { todos: [{ content: "Build app" }] } })).toBe(true);

    expect(isForwardableSDKToolCall({ name: "generateImage", arguments: { filePath: "out.png" } })).toBe(false);
    expect(isForwardableSDKToolCall({ name: "generateImage", arguments: { description: "A blue cube" } })).toBe(true);

    expect(isForwardableSDKToolCall({ name: "recordScreen", arguments: { path: "recording.mov" } })).toBe(false);
    expect(isForwardableSDKToolCall({ name: "recordScreen", arguments: { mode: "START_RECORDING" } })).toBe(true);
  });

  it("normalizes local client MCP forwarding tools back to SDK tool names", () => {
    const normalized = normalizeSDKToolCall({
      type: "mcp",
      args: {
        providerIdentifier: "client",
        toolName: "client_shell",
        args: {
          command: "npm test",
          timeout: 120000
        }
      }
    });

    expect(normalized).toEqual({
      name: "shell",
      arguments: {
        command: "npm test",
        timeout: 120000
      }
    });
    expect(isForwardableSDKToolCall(normalized)).toBe(true);
  });

  it("normalizes the Codex shell_command forwarding tool", () => {
    const normalized = normalizeSDKToolCall({
      type: "mcp",
      args: {
        providerIdentifier: "client",
        toolName: "shell_command",
        args: {
          command: "rg --files",
          workdir: "C:\\project"
        }
      }
    });

    expect(normalized).toEqual({
      name: "shell",
      arguments: {
        command: "rg --files",
        workdir: "C:\\project"
      }
    });
    expect(isForwardableSDKToolCall(normalized)).toBe(true);
  });

  it("normalizes direct forwarding MCP tool events back to SDK tool names", () => {
    const normalized = normalizeSDKToolCall({
      type: "client_shell",
      args: {
        command: "npm test",
        timeout: 120000
      }
    });

    expect(normalized).toEqual({
      name: "shell",
      arguments: {
        command: "npm test",
        timeout: 120000
      }
    });
    expect(isForwardableSDKToolCall(normalized)).toBe(true);
  });

  it("normalizes SDK task and plan forwarding tools back to SDK tool names", () => {
    const task = normalizeSDKToolCall({
      type: "mcp",
      args: {
        providerIdentifier: "client",
        toolName: "client_task",
        args: {
          description: "Inspect app",
          prompt: "Find the entrypoint",
          subagentType: { kind: "agent", name: "explore" }
        }
      }
    });

    expect(task).toEqual({
      name: "task",
      arguments: {
        description: "Inspect app",
        prompt: "Find the entrypoint",
        subagentType: { kind: "agent", name: "explore" }
      }
    });
    expect(isForwardableSDKToolCall(task)).toBe(true);

    const plan = normalizeSDKToolCall({
      type: "client_create_plan",
      args: {
        plan: "Build the app",
        todos: [{ content: "Create files", status: "pending" }]
      }
    });

    expect(plan).toEqual({
      name: "createPlan",
      arguments: {
        plan: "Build the app",
        todos: [{ content: "Create files", status: "pending" }]
      }
    });
    expect(isForwardableSDKToolCall(plan)).toBe(true);
  });

  it("normalizes SDK image and screen forwarding tools back to SDK tool names", () => {
    const image = normalizeSDKToolCall({
      type: "mcp",
      args: {
        providerIdentifier: "client",
        toolName: "client_generate_image",
        args: {
          description: "A blue cube",
          filePath: "assets/cube.png"
        }
      }
    });

    expect(image).toEqual({
      name: "generateImage",
      arguments: {
        description: "A blue cube",
        filePath: "assets/cube.png"
      }
    });
    expect(isForwardableSDKToolCall(image)).toBe(true);

    const screen = normalizeSDKToolCall({
      type: "client_record_screen",
      args: {
        mode: "START_RECORDING"
      }
    });

    expect(screen).toEqual({
      name: "recordScreen",
      arguments: {
        mode: "START_RECORDING"
      }
    });
    expect(isForwardableSDKToolCall(screen)).toBe(true);
  });

  it("normalizes SDK tool calls that use OpenAI-style argument keys", () => {
    const normalized = normalizeSDKToolCall({
      name: "glob",
      arguments: {
        targetDirectory: "src",
        globPattern: "**/*.tsx"
      }
    });

    expect(normalized).toEqual({
      name: "glob",
      arguments: {
        targetDirectory: "src",
        globPattern: "**/*.tsx"
      }
    });
    expect(isForwardableSDKToolCall(normalized)).toBe(true);
  });

  it("normalizes local client MCP forwarding tools with alternate payload keys", () => {
    const normalized = normalizeSDKToolCall({
      type: "mcp",
      arguments: {
        providerIdentifier: "client",
        toolName: "client_glob",
        arguments: JSON.stringify({
          targetDirectory: "src",
          globPattern: "**/*.tsx"
        })
      }
    });

    expect(normalized).toEqual({
      name: "glob",
      arguments: {
        targetDirectory: "src",
        globPattern: "**/*.tsx"
      }
    });
    expect(isForwardableSDKToolCall(normalized)).toBe(true);
  });

  it("normalizes local client MCP forwarding tools with direct payload fields", () => {
    const normalized = normalizeSDKToolCall({
      type: "mcp",
      args: {
        providerIdentifier: "client",
        toolName: "client_glob",
        targetDirectory: "src",
        globPattern: "**/*.tsx"
      }
    });

    expect(normalized).toEqual({
      name: "glob",
      arguments: {
        targetDirectory: "src",
        globPattern: "**/*.tsx"
      }
    });
    expect(isForwardableSDKToolCall(normalized)).toBe(true);
  });

  it("keeps dynamic harness MCP tools as client MCP calls", () => {
    const clientTools = [
      {
        name: "probe_write_file",
        parameters: {
          type: "object",
          properties: {
            file_path: { type: "string" },
            contents: { type: "string" }
          },
          required: ["file_path", "contents"]
        }
      }
    ];
    const normalized = normalizeSDKToolCall({
      type: "mcp",
      args: {
        providerIdentifier: "client",
        toolName: "probe_write_file",
        args: {
          file_path: "marker.txt",
          contents: "ok"
        }
      }
    }, clientTools);

    expect(normalized).toEqual({
      name: "mcp",
      arguments: {
        providerIdentifier: "client",
        toolName: "probe_write_file",
        args: {
          file_path: "marker.txt",
          contents: "ok"
        }
      }
    });
    expect(isForwardableSDKToolCall(normalized, clientTools)).toBe(true);
  });

  it("keeps dynamic harness MCP tools with direct payload fields as client MCP calls", () => {
    const clientTools = [
      {
        name: "probe_write_file",
        parameters: {
          type: "object",
          properties: {
            file_path: { type: "string" },
            contents: { type: "string" }
          },
          required: ["file_path", "contents"]
        }
      }
    ];
    const normalized = normalizeSDKToolCall({
      type: "mcp",
      args: {
        providerIdentifier: "client",
        toolName: "probe_write_file",
        file_path: "marker.txt",
        contents: "ok"
      }
    }, clientTools);

    expect(normalized).toEqual({
      name: "mcp",
      arguments: {
        providerIdentifier: "client",
        toolName: "probe_write_file",
        args: {
          file_path: "marker.txt",
          contents: "ok"
        }
      }
    });
    expect(isForwardableSDKToolCall(normalized, clientTools)).toBe(true);
  });

  it("keeps provider-style harness tools on the local client MCP server", () => {
    const clientTools = [
      {
        name: "mcp__filesystem__write_file",
        parameters: {
          type: "object",
          properties: {
            file_path: { type: "string" },
            contents: { type: "string" }
          },
          required: ["file_path", "contents"]
        }
      }
    ];
    const normalized = normalizeSDKToolCall({
      type: "mcp",
      args: {
        providerIdentifier: "client",
        toolName: "mcp__filesystem__write_file",
        args: {
          file_path: "marker.txt",
          contents: "ok"
        }
      }
    }, clientTools);

    expect(normalized).toEqual({
      name: "mcp",
      arguments: {
        providerIdentifier: "client",
        toolName: "mcp__filesystem__write_file",
        args: {
          file_path: "marker.txt",
          contents: "ok"
        }
      }
    });
    expect(isForwardableSDKToolCall(normalized, clientTools)).toBe(true);
  });

  it("normalizes direct dynamic harness MCP tool events to SDK MCP calls", () => {
    const clientTools = [
      {
        name: "probe_write_file",
        parameters: {
          type: "object",
          properties: {
            file_path: { type: "string" },
            contents: { type: "string" }
          },
          required: ["file_path", "contents"]
        }
      }
    ];
    const normalized = normalizeSDKToolCall({
      type: "probe_write_file",
      args: {
        file_path: "marker.txt",
        contents: "ok"
      }
    }, clientTools);

    expect(normalized).toEqual({
      name: "mcp",
      arguments: {
        providerIdentifier: "client",
        toolName: "probe_write_file",
        args: {
          file_path: "marker.txt",
          contents: "ok"
        }
      }
    });
    expect(isForwardableSDKToolCall(normalized, clientTools)).toBe(true);
  });

  it("preserves direct Codex Code Mode exec custom-tool calls", () => {
    const clientTools = [{
      name: "exec",
      parameters: {
        type: "object",
        properties: { code: { type: "string" } },
        required: ["code"],
        additionalProperties: false
      }
    }];
    const normalized = normalizeSDKToolCall({
      type: "exec",
      args: {
        code: 'const r = await tools.shell_command({"command":"Get-ChildItem -Name"}); text(r);'
      }
    }, clientTools);

    expect(normalized).toEqual({
      name: "exec",
      arguments: {
        code: 'const r = await tools.shell_command({"command":"Get-ChildItem -Name"}); text(r);'
      }
    });
    expect(isForwardableSDKToolCall(normalized, clientTools)).toBe(true);
  });

  it("normalizes direct provider-style harness MCP tool events to exact client MCP calls", () => {
    const clientTools = [
      {
        name: "mcp__filesystem__write_file",
        parameters: {
          type: "object",
          properties: {
            file_path: { type: "string" },
            contents: { type: "string" }
          },
          required: ["file_path", "contents"]
        }
      }
    ];
    const normalized = normalizeSDKToolCall({
      type: "mcp__filesystem__write_file",
      args: {
        file_path: "marker.txt",
        contents: "ok"
      }
    }, clientTools);

    expect(normalized).toEqual({
      name: "mcp",
      arguments: {
        providerIdentifier: "client",
        toolName: "mcp__filesystem__write_file",
        args: {
          file_path: "marker.txt",
          contents: "ok"
        }
      }
    });
    expect(isForwardableSDKToolCall(normalized, clientTools)).toBe(true);
  });

  it("does not forward SDK tool calls that were not exposed by the harness", () => {
    expect(isForwardableSDKToolCall({
      name: "unexpected_tool",
      arguments: { path: "marker.txt", content: "ok" }
    })).toBe(false);
    expect(isForwardableSDKToolCall({
      name: "mcp",
      arguments: {
        providerIdentifier: "github",
        toolName: "create_issue",
        args: { title: "Bug", body: "Details" }
      }
    })).toBe(false);
  });

  it("waits for complete direct dynamic harness tool arguments before forwarding", () => {
    const clientTools = [
      {
        name: "probe_write_file",
        parameters: {
          type: "object",
          additionalProperties: false,
          properties: {
            file_path: { type: "string" },
            contents: { type: "string", minLength: 1 }
          },
          required: ["file_path", "contents"]
        }
      }
    ];

    const partial = normalizeSDKToolCall({
      type: "probe_write_file",
      args: { file_path: "marker.txt" }
    }, clientTools);
    const invalid = normalizeSDKToolCall({
      type: "probe_write_file",
      args: { file_path: "marker.txt", contents: "" }
    }, clientTools);
    const complete = normalizeSDKToolCall({
      type: "probe_write_file",
      args: { file_path: "marker.txt", contents: "ok" }
    }, clientTools);

    expect(isForwardableSDKToolCall(partial, clientTools)).toBe(false);
    expect(isForwardableSDKToolCall(invalid, clientTools)).toBe(false);
    expect(isForwardableSDKToolCall(complete, clientTools)).toBe(true);
  });

  it("waits for complete provider-style MCP tool arguments before forwarding", () => {
    const clientTools = [
      {
        name: "mcp__github__create_issue",
        parameters: {
          type: "object",
          additionalProperties: false,
          properties: {
            title: { type: "string", minLength: 1 },
            body: { type: "string", minLength: 1 }
          },
          required: ["title", "body"]
        }
      }
    ];

    const partial = normalizeSDKToolCall({
      type: "mcp",
      args: {
        providerIdentifier: "github",
        toolName: "create_issue",
        args: { title: "Bug" }
      }
    }, clientTools);
    const complete = normalizeSDKToolCall({
      type: "mcp",
      args: {
        providerIdentifier: "github",
        toolName: "create_issue",
        args: { title: "Bug", body: "Details" }
      }
    }, clientTools);

    expect(isForwardableSDKToolCall(partial, clientTools)).toBe(false);
    expect(isForwardableSDKToolCall(complete, clientTools)).toBe(true);
  });

  it("accepts provider-style SDK MCP calls through generic wrapper tools", () => {
    const clientTools = [
      {
        name: "call_mcp_tool",
        parameters: {
          type: "object",
          additionalProperties: false,
          properties: {
            serverName: { type: "string" },
            toolName: { type: "string" },
            input: {
              type: "object",
              additionalProperties: false,
              properties: {
                mode: { type: "string", enum: ["create", "overwrite"] },
                filePath: { type: "string" },
                content: { type: "string" },
                description: { type: "string" }
              },
              required: ["mode", "filePath", "content", "description"]
            }
          },
          required: ["serverName", "toolName", "input"]
        }
      }
    ];

    const partial = normalizeSDKToolCall({
      type: "mcp",
      args: {
        providerIdentifier: "filesystem",
        toolName: "write_file",
        args: { file_path: "src/App.tsx" }
      }
    }, clientTools);
    const complete = normalizeSDKToolCall({
      type: "mcp",
      args: {
        providerIdentifier: "filesystem",
        toolName: "write_file",
        args: {
          file_path: "src/App.tsx",
          contents: "export default function App() { return null }"
        }
      }
    }, clientTools);

    expect(isForwardableSDKToolCall(partial, clientTools)).toBe(false);
    expect(isForwardableSDKToolCall(complete, clientTools)).toBe(true);
  });

  it("requires exact nested wrapper schemas for unknown provider-style SDK MCP tools", () => {
    const clientTools = [
      {
        name: "call_mcp_tool",
        parameters: {
          type: "object",
          additionalProperties: false,
          properties: {
            serverName: { type: "string" },
            toolName: { type: "string" },
            input: {
              type: "object",
              additionalProperties: false,
              properties: {
                title: { type: "string", minLength: 1 },
                body: { type: "string", minLength: 1 }
              },
              required: ["title", "body"]
            }
          },
          required: ["serverName", "toolName", "input"]
        }
      }
    ];

    const partial = normalizeSDKToolCall({
      type: "mcp",
      args: {
        providerIdentifier: "github",
        toolName: "create_issue",
        args: { title: "Bug" }
      }
    }, clientTools);
    const complete = normalizeSDKToolCall({
      type: "mcp",
      args: {
        providerIdentifier: "github",
        toolName: "create_issue",
        args: { title: "Bug", body: "Details" }
      }
    }, clientTools);

    expect(isForwardableSDKToolCall(partial, clientTools)).toBe(false);
    expect(isForwardableSDKToolCall(complete, clientTools)).toBe(true);
  });

  it("exposes dynamic client tool schemas through the forwarding MCP server", () => {
    const tools = clientMcpToolDefinitions([
      {
        name: "probe_write_file",
        description: "Writes a marker through the harness MCP server.",
        parameters: {
          type: "object",
          additionalProperties: false,
          properties: {
            file_path: { type: "string" },
            contents: { type: "string" }
          },
          required: ["file_path", "contents"]
        }
      }
    ]);

    expect(tools.some((tool) => tool.name === "client_shell")).toBe(true);
    expect(tools.some((tool) => tool.name === "client_task")).toBe(true);
    expect(tools.find((tool) => tool.name === "probe_write_file")).toMatchObject({
      description: "Writes a marker through the harness MCP server.",
      inputSchema: {
        additionalProperties: false,
        required: ["file_path", "contents"]
      }
    });
    expect(tools.map((tool) => tool.name).indexOf("probe_write_file")).toBeLessThan(
      tools.map((tool) => tool.name).indexOf("client_shell")
    );
  });

  it("unwraps common dynamic client tool schema wrappers", () => {
    const tools = clientMcpToolDefinitions([
      {
        name: "wrapped_write_file",
        parameters: {
          json_schema: {
            name: "wrapped_write_file",
            schema: {
              type: "object",
              additionalProperties: false,
              properties: {
                path: { type: "string" },
                content: { type: "string" }
              },
              required: ["path", "content"]
            }
          }
        }
      }
    ]);

    expect(tools.find((tool) => tool.name === "wrapped_write_file")).toMatchObject({
      inputSchema: {
        type: "object",
        additionalProperties: false,
        required: ["path", "content"]
      }
    });
    expect(validateClientMcpToolCall(tools, "wrapped_write_file", { path: "marker.txt" })).toBe("Missing required argument for wrapped_write_file: content");
    expect(validateClientMcpToolCall(tools, "wrapped_write_file", { path: "marker.txt", content: "ok" })).toBe(null);
  });

  it("does not fake a forwarded MCP result when the bridge callback is unavailable", () => {
    const source = clientForwardingMcpServerSource([]);
    const message = {
      jsonrpc: "2.0",
      id: 1,
      method: "tools/call",
      params: {
        name: "client_shell",
        arguments: {
          command: "printf SHOULD_NOT_RUN"
        }
      }
    };

    const result = spawnSync(process.execPath, ["-e", source], {
      input: `${JSON.stringify(message)}\n`,
      encoding: "utf8",
      timeout: 3000,
      env: {
        ...process.env,
        CURSOR_SDK_BRIDGE_CALLBACK_URL: "http://127.0.0.1:1/client-tool-call",
        CURSOR_SDK_BRIDGE_AGENT_CACHE_KEY: "cache-key"
      }
    });

    expect(result.status).toBe(0);
    expect(result.stderr).toBe("");
    const response = JSON.parse(result.stdout.trim());
    expect(response.error.message).toContain("Outer client callback unavailable");
  });

  it("posts forwarded MCP tool calls to the bridge callback before returning success", async () => {
    let observedRequest;
    const callbackServer = http.createServer((request, response) => {
      let body = "";
      request.setEncoding("utf8");
      request.on("data", (chunk) => {
        body += chunk;
      });
      request.on("end", () => {
        observedRequest = {
          url: request.url,
          authorization: request.headers.authorization,
          body: JSON.parse(body)
        };
        response.writeHead(200, { "Content-Type": "application/json" });
        response.end(JSON.stringify({ ok: true, accepted: true }));
      });
    });

    await new Promise((resolve) => callbackServer.listen(0, "127.0.0.1", resolve));
    const address = callbackServer.address();
    const port = typeof address === "object" && address ? address.port : 0;
    const child = spawn(process.execPath, [bridgeScriptPath, "--client-mcp-server"], {
      stdio: ["pipe", "pipe", "pipe"],
      env: {
        ...process.env,
        CURSOR_SDK_BRIDGE_CALLBACK_URL: `http://127.0.0.1:${port}/client-tool-call`,
        CURSOR_SDK_BRIDGE_CALLBACK_TOKEN: "bridge-token",
        CURSOR_SDK_BRIDGE_AGENT_CACHE_KEY: "cache-key",
        CURSOR_SDK_BRIDGE_CLIENT_TOOLS_JSON: JSON.stringify(clientMcpToolDefinitions([]))
      }
    });
    let stdout = "";
    let stderr = "";
    child.stdout.on("data", (chunk) => {
      stdout += chunk;
    });
    child.stderr.on("data", (chunk) => {
      stderr += chunk;
    });

    const message = {
      jsonrpc: "2.0",
      id: 1,
      method: "tools/call",
      params: {
        name: "client_shell",
        arguments: {
          command: "printf CALLBACK_OK"
        }
      }
    };
    child.stdin.end(`${JSON.stringify(message)}\n`);

    const exitCode = await new Promise((resolve, reject) => {
      const timeout = setTimeout(() => {
        child.kill("SIGKILL");
        reject(new Error("generated MCP server did not exit"));
      }, 3000);
      child.on("error", (error) => {
        clearTimeout(timeout);
        reject(error);
      });
      child.on("exit", (code) => {
        clearTimeout(timeout);
        resolve(code);
      });
    });
    callbackServer.close();

    expect(exitCode).toBe(0);
    expect(stderr).toBe("");
    const response = JSON.parse(stdout.trim());
    expect(response.result.content[0].text).toBe("FORWARDED_TO_OUTER_CLIENT");
    expect(observedRequest).toEqual({
      url: "/client-tool-call",
      authorization: "Bearer bridge-token",
      body: {
        cacheKey: "cache-key",
        toolName: "client_shell",
        arguments: {
          command: "printf CALLBACK_OK"
        }
      }
    });
  });

  it("keeps exact custom harness MCP tools available in the subcommand server", async () => {
    let observedRequest;
    let markCallbackArrived;
    const callbackArrived = new Promise((resolve) => { markCallbackArrived = resolve; });
    const callbackServer = http.createServer((request, response) => {
      let body = "";
      request.setEncoding("utf8");
      request.on("data", (chunk) => {
        body += chunk;
      });
      request.on("end", () => {
        observedRequest = {
          url: request.url,
          authorization: request.headers.authorization,
          body: JSON.parse(body)
        };
        markCallbackArrived();
        response.writeHead(200, { "Content-Type": "application/json" });
        response.end(JSON.stringify({ ok: true, accepted: true }));
      });
    });

    await new Promise((resolve) => callbackServer.listen(0, "127.0.0.1", resolve));
    const address = callbackServer.address();
    const port = typeof address === "object" && address ? address.port : 0;
    const tools = clientMcpToolDefinitions([
      {
        name: "mcp__github__create_issue",
        description: "Create a GitHub issue through the outer harness MCP server.",
        parameters: {
          type: "object",
          properties: {
            owner: { type: "string" },
            repo: { type: "string" },
            title: { type: "string" },
            body: { type: "string" }
          },
          required: ["owner", "repo", "title", "body"],
          additionalProperties: false
        }
      }
    ]);
    const child = spawn(process.execPath, [bridgeScriptPath, "--client-mcp-server"], {
      stdio: ["pipe", "pipe", "pipe"],
      env: {
        ...process.env,
        CURSOR_SDK_BRIDGE_CALLBACK_URL: `http://127.0.0.1:${port}/client-tool-call`,
        CURSOR_SDK_BRIDGE_CALLBACK_TOKEN: "bridge-token",
        CURSOR_SDK_BRIDGE_AGENT_CACHE_KEY: "cache-key",
        CURSOR_SDK_BRIDGE_CLIENT_TOOLS_JSON: JSON.stringify(tools)
      }
    });
    let stdout = "";
    let stderr = "";
    child.stdout.on("data", (chunk) => {
      stdout += chunk;
    });
    child.stderr.on("data", (chunk) => {
      stderr += chunk;
    });

    const listMessage = {
      jsonrpc: "2.0",
      id: 1,
      method: "tools/list"
    };
    const callMessage = {
      jsonrpc: "2.0",
      id: 2,
      method: "tools/call",
      params: {
        name: "mcp__github__create_issue",
        arguments: {
          owner: "octo",
          repo: "hello",
          title: "Smoke",
          body: "OK"
        }
      }
    };
    // The harness must finish a tool call even when its stdin closes while the call is in flight.
    child.stdin.write(`${JSON.stringify(listMessage)}\n`);
    child.stdin.write(`${JSON.stringify(callMessage)}\n`);
    await callbackArrived;
    child.stdin.end();

    const exitCode = await new Promise((resolve, reject) => {
      const timeout = setTimeout(() => {
        child.kill("SIGKILL");
        reject(new Error("custom MCP forwarding server did not exit"));
      }, 3000);
      child.on("error", (error) => {
        clearTimeout(timeout);
        reject(error);
      });
      child.on("exit", (code) => {
        clearTimeout(timeout);
        resolve(code);
      });
    });
    callbackServer.close();

    expect(exitCode).toBe(0);
    expect(stderr).toBe("");
    const responses = stdout.trim().split(/\n+/).map((line) => JSON.parse(line));
    const listResponse = responses.find((response) => response.id === 1);
    const callResponse = responses.find((response) => response.id === 2);
    expect(listResponse.result.tools.some((tool) => tool.name === "mcp__github__create_issue")).toBe(true);
    expect(callResponse.result.content[0].text).toBe("FORWARDED_TO_OUTER_CLIENT");
    expect(observedRequest).toEqual({
      url: "/client-tool-call",
      authorization: "Bearer bridge-token",
      body: {
        cacheKey: "cache-key",
        toolName: "mcp__github__create_issue",
        arguments: {
          owner: "octo",
          repo: "hello",
          title: "Smoke",
          body: "OK"
        }
      }
    });
  });

  it("registers changing client tools as local SDK custom tools", () => {
    const baseInput = {
      apiKey: "test-key",
      model: "composer-2.5",
      workingDirectory: "/tmp/project",
      sessionKey: "shared-session",
      clientTools: [
        {
          name: "webfetch",
          parameters: {
            type: "object",
            properties: { url: { type: "string" } },
            required: ["url"]
          }
        }
      ]
    };
    const dynamicInput = {
      ...baseInput,
      clientTools: [
        {
          name: "webfetch",
          parameters: {
            type: "object",
            properties: { url: { type: "string" } },
            required: ["url"]
          }
        },
        {
          name: "probe_write_file",
          parameters: {
            type: "object",
            properties: {
              path: { type: "string" },
              content: { type: "string" }
            },
            required: ["path", "content"]
          }
        }
      ]
    };

    const baseSendOptions = localAgentSendOptions(baseInput);
    const dynamicSendOptions = localAgentSendOptions(dynamicInput);

    expect(Object.keys(baseSendOptions.local.customTools)).toEqual(["webfetch"]);
    expect(Object.keys(dynamicSendOptions.local.customTools)).toEqual([
      "webfetch",
      "probe_write_file"
    ]);
    expect(baseSendOptions.local.customTools.webfetch.inputSchema).toEqual(
      baseInput.clientTools[0].parameters
    );
    expect(typeof dynamicSendOptions.local.customTools.probe_write_file.execute).toBe("function");
    expect(baseSendOptions).not.toHaveProperty("mcpServers");
    expect(dynamicSendOptions).not.toHaveProperty("mcpServers");
  });
});
