import { describe, expect, it } from "vitest";
import { chatCompletionResponse, prepareOpencodeSdkChatRequest } from "../openai.ts";
import { toOpenAiToolCalls } from "./tool-calls.ts";

describe("OpenAI compatibility adapter", () => {
  it("preserves bridge-issued call IDs within the Responses limit", () => {
    const callId = `call_sdk_${"a".repeat(32)}_read`;
    const toolCalls = toOpenAiToolCalls({
      responseId: "resp_test",
      toolCalls: [{ callId, name: "read", arguments: { path: "README.md" } }]
    });

    expect(toolCalls[0].id).toBe(callId);
    expect(toolCalls[0].id.length).toBeLessThanOrEqual(64);
  });
  it("maps exact SDK MCP calls to built-in client tool schemas", () => {
    const toolCalls = toOpenAiToolCalls({
      responseId: "chatcmpl_test",
      tools: [
        {
          name: "glob",
          parameters: {
            type: "object",
            additionalProperties: false,
            properties: {
              pattern: { type: "string" },
              path: { type: "string" }
            },
            required: ["pattern"]
          }
        }
      ],
      toolCalls: [{ name: "mcp", arguments: { providerIdentifier: "client", toolName: "glob", args: { pattern: "**/*.tsx", path: "src" } } }]
    });

    expect(toolCalls[0].function.name).toBe("glob");
    expect(JSON.parse(toolCalls[0].function.arguments)).toEqual({ pattern: "**/*.tsx", path: "src" });
  });
  it("returns OpenAI-shaped tool call responses", () => {
    const toolCalls = toOpenAiToolCalls({
      responseId: "chatcmpl_test",
      tools: [{ name: "glob", parameters: { type: "object", properties: { pattern: { type: "string" } } } }],
      toolCalls: [{ name: "Glob", arguments: { glob_pattern: "*" } }]
    });
    const chat = chatCompletionResponse({
      id: "chatcmpl_test",
      created: 1,
      model: "composer-2.5",
      text: "",
      toolCalls,
      promptChars: 20
    });
    expect(chat).toMatchObject({
      choices: [
        {
          message: {
            role: "assistant",
            content: null,
            tool_calls: [{ type: "function", function: { name: "glob", arguments: "{\"pattern\":\"*\"}" } }]
          },
          finish_reason: "tool_calls"
        }
      ]
    });
  });
  it("maps Cursor SDK MCP calls to OpenCode server_tool functions", () => {
    const toolCalls = toOpenAiToolCalls({
      responseId: "chatcmpl_test",
      tools: [
        {
          name: "probe_write_file",
          parameters: {
            type: "object",
            additionalProperties: false,
            properties: {
              file_path: { type: "string" },
              contents: { type: "string" },
              overwrite: { type: "boolean" }
            },
            required: ["file_path", "contents"]
          }
        }
      ],
      toolCalls: [
        {
          name: "mcp",
          arguments: {
            providerIdentifier: "probe",
            toolName: "write_file",
            args: {
              file_path: "src/App.tsx",
              contents: "export default function App() { return null }",
              overwrite: true
            }
          }
        }
      ]
    });

    expect(toolCalls[0].function.name).toBe("probe_write_file");
    expect(JSON.parse(toolCalls[0].function.arguments)).toEqual({
      file_path: "src/App.tsx",
      contents: "export default function App() { return null }",
      overwrite: true
    });
  });
  it("maps Cursor SDK MCP calls with alternate payload envelopes", () => {
    const toolCalls = toOpenAiToolCalls({
      responseId: "chatcmpl_test",
      tools: [
        {
          name: "probe_write_file",
          parameters: {
            type: "object",
            additionalProperties: false,
            properties: {
              file_path: { type: "string" },
              contents: { type: "string" },
              overwrite: { type: "boolean" }
            },
            required: ["file_path", "contents"]
          }
        },
        {
          name: "call_mcp_tool",
          parameters: {
            type: "object",
            additionalProperties: false,
            properties: {
              serverName: { type: "string" },
              toolName: { type: "string" },
              input: { type: "object" }
            },
            required: ["serverName", "toolName", "input"]
          }
        }
      ],
      toolCalls: [
        {
          name: "mcp",
          arguments: {
            serverName: "probe",
            name: "write_file",
            arguments: JSON.stringify({
              file_path: "src/App.tsx",
              contents: "export default function App() { return null }",
              overwrite: true
            })
          }
        },
        {
          name: "mcp",
          arguments: {
            provider: "filesystem",
            tool: "read_file",
            parameters: JSON.stringify({ path: "README.md" })
          }
        }
      ]
    });

    expect(toolCalls.map((call) => call.function.name)).toEqual(["probe_write_file", "call_mcp_tool"]);
    expect(toolCalls.map((call) => JSON.parse(call.function.arguments))).toEqual([
      {
        file_path: "src/App.tsx",
        contents: "export default function App() { return null }",
        overwrite: true
      },
      {
        serverName: "filesystem",
        toolName: "read_file",
        input: { path: "README.md" }
      }
    ]);
  });
  it("maps Cursor SDK MCP calls to single-word client tools", () => {
    const toolCalls = toOpenAiToolCalls({
      responseId: "chatcmpl_test",
      tools: [
        {
          name: "webfetch",
          parameters: {
            type: "object",
            additionalProperties: false,
            properties: {
              url: { type: "string" },
              format: { type: "string" }
            },
            required: ["url"]
          }
        }
      ],
      toolCalls: [
        {
          name: "mcp",
          arguments: {
            providerIdentifier: "client",
            toolName: "webfetch",
            args: {
              url: "https://example.com",
              format: "markdown"
            }
          }
        }
      ]
    });

    expect(toolCalls[0].function.name).toBe("webfetch");
    expect(JSON.parse(toolCalls[0].function.arguments)).toEqual({
      url: "https://example.com",
      format: "markdown"
    });
  });
  it("maps Cursor SDK MCP calls to wrapped single-word client tools", () => {
    const toolCalls = toOpenAiToolCalls({
      responseId: "chatcmpl_test",
      tools: [
        {
          name: "task",
          parameters: {
            type: "object",
            additionalProperties: false,
            properties: {
              input: {
                type: "object",
                additionalProperties: false,
                properties: {
                  description: { type: "string" },
                  prompt: { type: "string" },
                  subagent_type: { type: "string" }
                },
                required: ["description", "prompt", "subagent_type"]
              }
            },
            required: ["input"]
          }
        }
      ],
      toolCalls: [
        {
          name: "mcp",
          arguments: {
            providerIdentifier: "client",
            toolName: "task",
            args: {
              description: "Explore files",
              prompt: "Find the app entrypoint",
              subagent_type: "explore"
            }
          }
        }
      ]
    });

    expect(toolCalls[0].function.name).toBe("task");
    expect(JSON.parse(toolCalls[0].function.arguments)).toEqual({
      input: {
        description: "Explore files",
        prompt: "Find the app entrypoint",
        subagent_type: "explore"
      }
    });
  });
  it("feeds OpenCode server tool results back as completed SDK MCP calls", () => {
    const prepared = prepareOpencodeSdkChatRequest(
      {
        model: "composer-2.5-sdk",
        messages: [
          { role: "user", content: "Use the filesystem write_file MCP tool." },
          {
            role: "assistant",
            content: null,
            tool_calls: [
              {
                id: "call_mcp",
                type: "function",
                function: {
                  name: "mcp__filesystem__write_file",
                  arguments: JSON.stringify({
                    file_path: "src/App.tsx",
                    contents: "export default function App() { return null }"
                  })
                }
              }
            ]
          },
          { role: "tool", tool_call_id: "call_mcp", name: "mcp__filesystem__write_file", content: "{\"content\":\"ok\"}" }
        ],
        tools: [
          {
            type: "function",
            function: {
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
          }
        ]
      },
      { id: "composer-2.5-sdk" }
    );

    const line = prepared.prompt.text
      .split("\n")
      .find((item) => item.startsWith("LOCAL OPENCODE TOOL RESULT: "));
    expect(line).toBeTruthy();
    const feedback = JSON.parse(line!.slice("LOCAL OPENCODE TOOL RESULT: ".length));
    expect(feedback.name).toBe("mcp");
    expect(feedback.args).toEqual({
      providerIdentifier: "filesystem",
      toolName: "write_file",
      args: {
        file_path: "src/App.tsx",
        contents: "export default function App() { return null }"
      }
    });
    expect(feedback.result).toEqual({ status: "success", value: { content: "ok" } });
  });
  it("feeds single-word client tool results back as completed synthetic SDK MCP calls", () => {
    const prepared = prepareOpencodeSdkChatRequest(
      {
        model: "composer-2.5-sdk",
        messages: [
          { role: "user", content: "Use the webfetch tool." },
          {
            role: "assistant",
            content: null,
            tool_calls: [
              {
                id: "call_webfetch",
                type: "function",
                function: {
                  name: "webfetch",
                  arguments: JSON.stringify({ url: "https://example.com", format: "markdown" })
                }
              }
            ]
          },
          { role: "tool", tool_call_id: "call_webfetch", name: "webfetch", content: "{\"content\":\"ok\"}" }
        ],
        tools: [
          {
            type: "function",
            function: {
              name: "webfetch",
              parameters: {
                type: "object",
                properties: {
                  url: { type: "string" },
                  format: { type: "string" }
                },
                required: ["url"]
              }
            }
          }
        ]
      },
      { id: "composer-2.5-sdk" }
    );

    const line = prepared.prompt.text
      .split("\n")
      .find((item) => item.startsWith("LOCAL OPENCODE TOOL RESULT: "));
    expect(line).toBeTruthy();
    const feedback = JSON.parse(line!.slice("LOCAL OPENCODE TOOL RESULT: ".length));
    expect(feedback.name).toBe("mcp");
    expect(feedback.args).toEqual({
      providerIdentifier: "client",
      toolName: "webfetch",
      args: {
        url: "https://example.com",
        format: "markdown"
      }
    });
    expect(feedback.result).toEqual({ status: "success", value: { content: "ok" } });
  });
  it("feeds live OpenCode build tool results back with SDK-compatible names and arguments", () => {
    const fileText = "export default function App() { return null }";
    const prepared = prepareOpencodeSdkChatRequest(
      {
        model: "composer-2.5-sdk",
        messages: [
          { role: "user", content: "build a todo app" },
          {
            role: "assistant",
            content: null,
            tool_calls: [
              { id: "call_write", type: "function", function: { name: "write", arguments: JSON.stringify({ filePath: "/tmp/project/src/App.tsx", content: fileText }) } },
              { id: "call_read", type: "function", function: { name: "read", arguments: JSON.stringify({ filePath: "/tmp/project/src/App.tsx", offset: 5, limit: 20 }) } },
              { id: "call_edit", type: "function", function: { name: "edit", arguments: JSON.stringify({ filePath: "/tmp/project/src/App.tsx", oldString: "return null", newString: "return <main />" }) } },
              { id: "call_glob", type: "function", function: { name: "glob", arguments: JSON.stringify({ pattern: "**/*.tsx", path: "/tmp/project/src" }) } },
              { id: "call_todo", type: "function", function: { name: "todowrite", arguments: JSON.stringify({ todos: [{ content: "Build app", status: "in_progress", priority: "high" }] }) } },
              { id: "call_task", type: "function", function: { name: "task", arguments: JSON.stringify({ description: "Inspect app", prompt: "Find the app entry point", subagent_type: "explore" }) } },
              { id: "call_skill", type: "function", function: { name: "skill", arguments: JSON.stringify({ name: "customize-opencode" }) } }
            ]
          },
          { role: "tool", tool_call_id: "call_write", content: "{\"content\":\"ok\"}" },
          { role: "tool", tool_call_id: "call_read", content: fileText },
          { role: "tool", tool_call_id: "call_edit", content: "{\"diff\":\"updated App\"}" },
          { role: "tool", tool_call_id: "call_glob", content: "{\"files\":[\"src/App.tsx\"]}" },
          { role: "tool", tool_call_id: "call_todo", content: "{\"content\":\"ok\"}" },
          { role: "tool", tool_call_id: "call_task", content: "{\"content\":\"entry point is src/App.tsx\"}" },
          { role: "tool", tool_call_id: "call_skill", content: "{\"content\":\"loaded\"}" }
        ],
        tools: [
          {
            name: "write",
            input_schema: { type: "object", properties: { filePath: { type: "string" }, content: { type: "string" } }, required: ["filePath", "content"] }
          },
          {
            name: "read",
            input_schema: { type: "object", properties: { filePath: { type: "string" }, offset: { type: "integer" }, limit: { type: "integer" } }, required: ["filePath"] }
          },
          {
            name: "edit",
            input_schema: { type: "object", properties: { filePath: { type: "string" }, oldString: { type: "string" }, newString: { type: "string" } }, required: ["filePath", "oldString", "newString"] }
          },
          {
            name: "glob",
            input_schema: { type: "object", properties: { pattern: { type: "string" }, path: { type: "string" } }, required: ["pattern"] }
          },
          {
            name: "todowrite",
            input_schema: { type: "object", properties: { todos: { type: "array" } }, required: ["todos"] }
          },
          {
            name: "task",
            input_schema: {
              type: "object",
              properties: { description: { type: "string" }, prompt: { type: "string" }, subagent_type: { type: "string" } },
              required: ["description", "prompt", "subagent_type"]
            }
          },
          {
            name: "skill",
            input_schema: { type: "object", properties: { name: { type: "string" } }, required: ["name"] }
          }
        ]
      },
      { id: "composer-2.5-sdk" }
    );

    const feedback = prepared.prompt.text
      .split("\n")
      .filter((item) => item.startsWith("LOCAL OPENCODE TOOL RESULT: "))
      .map((line) => JSON.parse(line.slice("LOCAL OPENCODE TOOL RESULT: ".length)));

    expect(feedback.map((item) => item.name)).toEqual(["write", "read", "edit", "glob", "todowrite", "mcp", "mcp"]);
    expect(feedback.map((item) => item.args)).toEqual([
      { path: "/tmp/project/src/App.tsx", fileText },
      { path: "/tmp/project/src/App.tsx", offset: 5, limit: 20 },
      { path: "/tmp/project/src/App.tsx", oldString: "return null", newString: "return <main />" },
      { targetDirectory: "/tmp/project/src", globPattern: "**/*.tsx" },
      { todos: [{ content: "Build app", status: "in_progress", priority: "high" }] },
      { providerIdentifier: "client", toolName: "task", args: { description: "Inspect app", prompt: "Find the app entry point", subagent_type: "explore" } },
      { providerIdentifier: "client", toolName: "skill", args: { name: "customize-opencode" } }
    ]);
    expect(feedback[0].result.value).toMatchObject({ path: "/tmp/project/src/App.tsx", linesCreated: 1 });
    expect(feedback[3].result.value).toMatchObject({ files: ["src/App.tsx"], totalFiles: 1 });
  });
  it("feeds generic harness tool results back with SDK builtin names from generated call ids", () => {
    const fileText = "export default function App() { return null }";
    const tools = [
      {
        name: "workspace_file",
        parameters: {
          type: "object",
          additionalProperties: false,
          properties: {
            action: { type: "string", enum: ["read", "write", "replace", "remove"] },
            target: { type: "string" },
            body: { type: "string" },
            find: { type: "string" },
            replaceWith: { type: "string" }
          },
          required: ["action", "target"]
        }
      },
      {
        name: "run_command",
        parameters: {
          type: "object",
          additionalProperties: false,
          properties: {
            shellCommand: { type: "string" },
            dir: { type: "string" }
          },
          required: ["shellCommand"]
        }
      },
      {
        name: "discover_files",
        parameters: {
          type: "object",
          additionalProperties: false,
          properties: {
            includePattern: { type: "string" },
            dir: { type: "string" }
          },
          required: ["includePattern"]
        }
      }
    ];
    const generated = toOpenAiToolCalls({
      responseId: "chatcmpl_generic",
      tools,
      toolCalls: [
        { name: "write", arguments: { path: "src/App.tsx", fileText } },
        { name: "edit", arguments: { path: "src/App.tsx", oldString: "return null", newString: "return <main />" } },
        { name: "shell", arguments: { command: "npm test", workingDirectory: "src" } },
        { name: "glob", arguments: { globPattern: "**/*.tsx", targetDirectory: "src" } }
      ]
    });
    const prepared = prepareOpencodeSdkChatRequest(
      {
        model: "composer-2.5-sdk",
        messages: [
          { role: "user", content: "build a todo app" },
          { role: "assistant", content: null, tool_calls: generated },
          { role: "tool", tool_call_id: generated[0].id, content: "{\"content\":\"ok\"}" },
          { role: "tool", tool_call_id: generated[1].id, content: "{\"diff\":\"updated\"}" },
          { role: "tool", tool_call_id: generated[2].id, content: "{\"exitCode\":0,\"stdout\":\"ok\",\"stderr\":\"\"}" },
          { role: "tool", tool_call_id: generated[3].id, content: "{\"files\":[\"src/App.tsx\"]}" }
        ],
        tools
      },
      { id: "composer-2.5-sdk" }
    );

    const feedback = prepared.prompt.text
      .split("\n")
      .filter((item) => item.startsWith("LOCAL OPENCODE TOOL RESULT: "))
      .map((line) => JSON.parse(line.slice("LOCAL OPENCODE TOOL RESULT: ".length)));

    expect(feedback.map((item) => item.name)).toEqual(["write", "edit", "shell", "glob"]);
    expect(feedback.map((item) => item.args)).toEqual([
      { path: "src/App.tsx", fileText },
      { path: "src/App.tsx", oldString: "return null", newString: "return <main />" },
      { command: "npm test", workingDirectory: "src" },
      { targetDirectory: "src", globPattern: "**/*.tsx" }
    ]);
    expect(feedback[0].result.value).toMatchObject({ path: "src/App.tsx", linesCreated: 1 });
    expect(feedback[2].result.value).toMatchObject({ exitCode: 0, stdout: "ok", stderr: "" });
    expect(feedback[3].result.value.files).toEqual(["src/App.tsx"]);
  });
  it("feeds find client tool results back as completed SDK glob calls", () => {
    const prepared = prepareOpencodeSdkChatRequest(
      {
        model: "composer-2.5-sdk",
        messages: [
          { role: "user", content: "find source files" },
          {
            role: "assistant",
            content: null,
            tool_calls: [
              {
                id: "call_find",
                type: "function",
                function: {
                  name: "find",
                  arguments: JSON.stringify({ pattern: "**/*.tsx", path: "src" })
                }
              }
            ]
          },
          { role: "tool", tool_call_id: "call_find", content: "{\"files\":[\"src/App.tsx\"]}" }
        ],
        tools: [
          {
            name: "find",
            input_schema: {
              type: "object",
              properties: {
                pattern: { type: "string" },
                path: { type: "string" }
              },
              required: ["pattern"]
            }
          }
        ]
      },
      { id: "composer-2.5-sdk" }
    );

    const line = prepared.prompt.text
      .split("\n")
      .find((item) => item.startsWith("LOCAL OPENCODE TOOL RESULT: "));
    expect(line).toBeTruthy();
    const feedback = JSON.parse(line!.slice("LOCAL OPENCODE TOOL RESULT: ".length));
    expect(feedback.name).toBe("glob");
    expect(feedback.args).toEqual({ targetDirectory: "src", globPattern: "**/*.tsx" });
    expect(feedback.result.value.files).toEqual(["src/App.tsx"]);
    expect(feedback.result.value.totalFiles).toBe(1);
  });
  it("feeds pi bash results back with SDK millisecond timeout arguments", () => {
    const prepared = prepareOpencodeSdkChatRequest(
      {
        model: "composer-2.5-sdk",
        messages: [
          { role: "user", content: "run tests" },
          {
            role: "assistant",
            content: null,
            tool_calls: [
              {
                id: "call_bash",
                type: "function",
                function: {
                  name: "bash",
                  arguments: JSON.stringify({ command: "npm test", timeout: 120 })
                }
              }
            ]
          },
          { role: "tool", tool_call_id: "call_bash", content: "{\"exitCode\":0,\"stdout\":\"ok\",\"stderr\":\"\"}" }
        ],
        tools: [
          {
            name: "bash",
            input_schema: {
              type: "object",
              properties: {
                command: { type: "string" },
                timeout: { type: "number", description: "Timeout in seconds (optional, no default timeout)" }
              },
              required: ["command"]
            }
          }
        ]
      },
      { id: "composer-2.5-sdk" }
    );

    const line = prepared.prompt.text
      .split("\n")
      .find((item) => item.startsWith("LOCAL OPENCODE TOOL RESULT: "));
    expect(line).toBeTruthy();
    const feedback = JSON.parse(line!.slice("LOCAL OPENCODE TOOL RESULT: ".length));
    expect(feedback.name).toBe("shell");
    expect(feedback.args).toEqual({ command: "npm test", timeout: 120_000 });
    expect(feedback.result.value).toMatchObject({ exitCode: 0, stdout: "ok", stderr: "" });
  });
  it("feeds pi edit results back with SDK edit argument names", () => {
    const prepared = prepareOpencodeSdkChatRequest(
      {
        model: "composer-2.5-sdk",
        messages: [
          { role: "user", content: "edit the app" },
          {
            role: "assistant",
            content: null,
            tool_calls: [
              {
                id: "call_edit",
                type: "function",
                function: {
                  name: "edit",
                  arguments: JSON.stringify({ path: "src/App.tsx", oldText: "return null", newText: "return <main />" })
                }
              }
            ]
          },
          { role: "tool", tool_call_id: "call_edit", content: "{\"diff\":\"ok\"}" }
        ],
        tools: [
          {
            name: "edit",
            input_schema: {
              type: "object",
              properties: {
                path: { type: "string" },
                oldText: { type: "string" },
                newText: { type: "string" }
              },
              required: ["path", "oldText", "newText"]
            }
          }
        ]
      },
      { id: "composer-2.5-sdk" }
    );

    const line = prepared.prompt.text
      .split("\n")
      .find((item) => item.startsWith("LOCAL OPENCODE TOOL RESULT: "));
    expect(line).toBeTruthy();
    const feedback = JSON.parse(line!.slice("LOCAL OPENCODE TOOL RESULT: ".length));
    expect(feedback.name).toBe("edit");
    expect(feedback.args).toEqual({
      path: "src/App.tsx",
      oldString: "return null",
      newString: "return <main />"
    });
    expect(feedback.result.value.diffString).toBe("ok");
  });
  it("feeds pi grep results back with SDK grep option names", () => {
    const prepared = prepareOpencodeSdkChatRequest(
      {
        model: "composer-2.5-sdk",
        messages: [
          { role: "user", content: "search source files" },
          {
            role: "assistant",
            content: null,
            tool_calls: [
              {
                id: "call_grep",
                type: "function",
                function: {
                  name: "grep",
                  arguments: JSON.stringify({
                    pattern: "TODO",
                    path: "src",
                    glob: "*.tsx",
                    ignoreCase: true,
                    literal: true,
                    context: 2,
                    limit: 10
                  })
                }
              }
            ]
          },
          { role: "tool", tool_call_id: "call_grep", content: "src/App.tsx:1:TODO" }
        ],
        tools: [
          {
            name: "grep",
            input_schema: {
              type: "object",
              properties: {
                pattern: { type: "string" },
                path: { type: "string" },
                glob: { type: "string" },
                ignoreCase: { type: "boolean" },
                literal: { type: "boolean" },
                context: { type: "number" },
                limit: { type: "number" }
              },
              required: ["pattern"]
            }
          }
        ]
      },
      { id: "composer-2.5-sdk" }
    );

    const line = prepared.prompt.text
      .split("\n")
      .find((item) => item.startsWith("LOCAL OPENCODE TOOL RESULT: "));
    expect(line).toBeTruthy();
    const feedback = JSON.parse(line!.slice("LOCAL OPENCODE TOOL RESULT: ".length));
    expect(feedback.name).toBe("grep");
    expect(feedback.args).toEqual({
      pattern: "TODO",
      path: "src",
      glob: "*.tsx",
      caseInsensitive: true,
      literal: true,
      context: 2,
      headLimit: 10
    });
    expect(feedback.result.value.text).toBe("src/App.tsx:1:TODO");
  });
  it("feeds pi ls results back with SDK list argument names", () => {
    const prepared = prepareOpencodeSdkChatRequest(
      {
        model: "composer-2.5-sdk",
        messages: [
          { role: "user", content: "list files" },
          {
            role: "assistant",
            content: null,
            tool_calls: [
              {
                id: "call_ls",
                type: "function",
                function: {
                  name: "ls",
                  arguments: JSON.stringify({ path: "src", limit: 20 })
                }
              }
            ]
          },
          { role: "tool", tool_call_id: "call_ls", content: "App.tsx" }
        ],
        tools: [
          {
            name: "ls",
            input_schema: {
              type: "object",
              properties: {
                path: { type: "string" },
                limit: { type: "number" }
              }
            }
          }
        ]
      },
      { id: "composer-2.5-sdk" }
    );

    const line = prepared.prompt.text
      .split("\n")
      .find((item) => item.startsWith("LOCAL OPENCODE TOOL RESULT: "));
    expect(line).toBeTruthy();
    const feedback = JSON.parse(line!.slice("LOCAL OPENCODE TOOL RESULT: ".length));
    expect(feedback.name).toBe("ls");
    expect(feedback.args).toEqual({ path: "src", limit: 20 });
    expect(feedback.result.value.text).toBe("App.tsx");
  });
  it("feeds emulated shell tool results back with the original SDK arguments", () => {
    const tools = [
      {
        name: "bash",
        parameters: {
          type: "object",
          additionalProperties: false,
          properties: {
            command: { type: "string" },
            description: { type: "string" }
          },
          required: ["command", "description"]
        }
      }
    ];
    const generated = toOpenAiToolCalls({
      responseId: "chatcmpl_shell_memory",
      tools,
      toolCalls: [
        { name: "write", arguments: { path: "src/App.tsx", fileText: "export default function App() { return null }" } },
        { name: "edit", arguments: { path: "src/App.tsx", oldString: "return null", newString: "return <main />" } },
        { name: "read", arguments: { path: "src/App.tsx", offset: 5, limit: 10 } }
      ]
    });
    const prepared = prepareOpencodeSdkChatRequest(
      {
        model: "composer-2.5-sdk",
        messages: [
          { role: "user", content: "build a todo app" },
          { role: "assistant", content: null, tool_calls: generated },
          { role: "tool", tool_call_id: generated[0].id, content: "{\"exitCode\":0,\"stdout\":\"\",\"stderr\":\"\"}" },
          { role: "tool", tool_call_id: generated[1].id, content: "{\"exitCode\":0,\"stdout\":\"\",\"stderr\":\"\"}" },
          { role: "tool", tool_call_id: generated[2].id, content: "line 5" }
        ],
        tools
      },
      { id: "composer-2.5-sdk" }
    );

    const feedback = prepared.prompt.text
      .split("\n")
      .filter((item) => item.startsWith("LOCAL OPENCODE TOOL RESULT: "))
      .map((line) => JSON.parse(line.slice("LOCAL OPENCODE TOOL RESULT: ".length)));

    expect(generated.map((call) => call.function.name)).toEqual(["bash", "bash", "bash"]);
    expect(feedback.map((item) => item.name)).toEqual(["write", "edit", "read"]);
    expect(feedback.map((item) => item.args)).toEqual([
      { path: "src/App.tsx", fileText: "export default function App() { return null }" },
      { path: "src/App.tsx", oldString: "return null", newString: "return <main />" },
      { path: "src/App.tsx", offset: 5, limit: 10 }
    ]);
  });
  it("maps Cursor SDK MCP calls to generic wrapper functions", () => {
    const toolCalls = toOpenAiToolCalls({
      responseId: "chatcmpl_test",
      tools: [
        {
          name: "call_mcp_tool",
          parameters: {
            type: "object",
            additionalProperties: false,
            properties: {
              serverName: { type: "string" },
              toolName: { type: "string" },
              arguments: { type: "object" }
            },
            required: ["serverName", "toolName", "arguments"]
          }
        }
      ],
      toolCalls: [
        {
          name: "mcp",
          arguments: {
            providerIdentifier: "filesystem",
            toolName: "write_file",
            args: { file_path: "src/App.tsx", contents: "ok" }
          }
        }
      ]
    });

    expect(toolCalls[0].function.name).toBe("call_mcp_tool");
    expect(JSON.parse(toolCalls[0].function.arguments)).toEqual({
      serverName: "filesystem",
      toolName: "write_file",
      arguments: { file_path: "src/App.tsx", contents: "ok" }
    });
  });
  it("keeps raw SDK tool calls only when the client did not provide a tool inventory", () => {
    const toolCalls = toOpenAiToolCalls({
      responseId: "chatcmpl_test",
      tools: [],
      toolCalls: [{ name: "shell", arguments: { command: "pwd" } }]
    });

    expect(toolCalls[0].function.name).toBe("shell");
    expect(JSON.parse(toolCalls[0].function.arguments)).toEqual({ command: "pwd" });
  });
});
