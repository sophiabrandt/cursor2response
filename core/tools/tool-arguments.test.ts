import { describe, expect, it } from "vitest";
import { prepareOpencodeSdkChatRequest, responseObject } from "../openai.ts";
import { toOpenAiToolCalls } from "./tool-calls.ts";
import { toolCallRetryHint } from "./tool-inventory.ts";

describe("OpenAI compatibility adapter", () => {
  it("accepts bare harness tools with input_schema and maps SDK glob arguments to that schema", () => {
    const prepared = prepareOpencodeSdkChatRequest(
      {
        model: "composer-2.5-sdk",
        messages: [{ role: "user", content: "find source files" }],
        tools: [
          {
            name: "glob",
            description: "Find files",
            input_schema: {
              type: "object",
              additionalProperties: false,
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

    expect(prepared.tools).toEqual([
      {
        name: "glob",
        description: "Find files",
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
    ]);

    const toolCalls = toOpenAiToolCalls({
      responseId: "chatcmpl_test",
      tools: prepared.tools,
      toolCalls: [{ name: "glob", arguments: { targetDirectory: "src", globPattern: "**/*.tsx" } }]
    });

    expect(toolCalls[0].function.name).toBe("glob");
    expect(JSON.parse(toolCalls[0].function.arguments)).toEqual({ pattern: "**/*.tsx", path: "src" });
  });
  it("maps SDK grep arguments to pi grep schemas", () => {
    const toolCalls = toOpenAiToolCalls({
      responseId: "chatcmpl_test",
      tools: [
        {
          name: "grep",
          parameters: {
            type: "object",
            additionalProperties: false,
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
      ],
      toolCalls: [
        {
          name: "grep",
          arguments: {
            pattern: "TODO",
            path: "src",
            glob: "*.tsx",
            caseInsensitive: true,
            literal: true,
            context: 2,
            headLimit: 10
          }
        }
      ]
    });

    expect(toolCalls[0].function.name).toBe("grep");
    expect(JSON.parse(toolCalls[0].function.arguments)).toEqual({
      pattern: "TODO",
      path: "src",
      glob: "*.tsx",
      ignoreCase: true,
      literal: true,
      context: 2,
      limit: 10
    });
  });
  it("maps SDK edit arguments to pi edit schemas", () => {
    const toolCalls = toOpenAiToolCalls({
      responseId: "chatcmpl_test",
      tools: [
        {
          name: "edit",
          parameters: {
            type: "object",
            additionalProperties: false,
            properties: {
              path: { type: "string" },
              oldText: { type: "string" },
              newText: { type: "string" }
            },
            required: ["path", "oldText", "newText"]
          }
        }
      ],
      toolCalls: [
        {
          name: "edit",
          arguments: {
            path: "src/App.tsx",
            oldString: "return null",
            newString: "return <main />"
          }
        }
      ]
    });

    expect(toolCalls[0].function.name).toBe("edit");
    expect(JSON.parse(toolCalls[0].function.arguments)).toEqual({
      path: "src/App.tsx",
      oldText: "return null",
      newText: "return <main />"
    });
  });
  it("maps the full pi built-in tool schema matrix", () => {
    const toolCalls = toOpenAiToolCalls({
      responseId: "chatcmpl_test",
      tools: [
        {
          name: "bash",
          parameters: {
            type: "object",
            properties: { command: { type: "string" }, timeout: { type: "number", description: "Timeout in seconds (optional, no default timeout)" } },
            required: ["command"]
          }
        },
        {
          name: "read",
          parameters: { type: "object", properties: { path: { type: "string" }, offset: { type: "number" }, limit: { type: "number" } }, required: ["path"] }
        },
        {
          name: "write",
          parameters: { type: "object", properties: { path: { type: "string" }, content: { type: "string" } }, required: ["path", "content"] }
        },
        {
          name: "edit",
          parameters: { type: "object", properties: { path: { type: "string" }, oldText: { type: "string" }, newText: { type: "string" } }, required: ["path", "oldText", "newText"] }
        },
        {
          name: "find",
          parameters: { type: "object", properties: { pattern: { type: "string" }, path: { type: "string" }, limit: { type: "number" } }, required: ["pattern"] }
        },
        {
          name: "grep",
          parameters: {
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
        },
        { name: "ls", parameters: { type: "object", properties: { path: { type: "string" }, limit: { type: "number" } } } }
      ],
      toolCalls: [
        { name: "shell", arguments: { command: "npm test", timeout: 120_000 } },
        { name: "read", arguments: { path: "src/App.tsx", offset: 5, limit: 20 } },
        { name: "write", arguments: { path: "src/App.tsx", fileText: "export default function App() { return null }" } },
        { name: "edit", arguments: { path: "src/App.tsx", oldString: "return null", newString: "return <main />" } },
        { name: "glob", arguments: { globPattern: "**/*.tsx", targetDirectory: "src" } },
        { name: "grep", arguments: { pattern: "TODO", path: "src", glob: "*.tsx", caseInsensitive: true, literal: true, context: 2, headLimit: 10 } },
        { name: "ls", arguments: { path: "src", limit: 50 } }
      ]
    });

    expect(toolCalls.map((call) => call.function.name)).toEqual(["bash", "read", "write", "edit", "find", "grep", "ls"]);
    expect(toolCalls.map((call) => JSON.parse(call.function.arguments))).toEqual([
      { command: "npm test", timeout: 120 },
      { path: "src/App.tsx", offset: 5, limit: 20 },
      { path: "src/App.tsx", content: "export default function App() { return null }" },
      { path: "src/App.tsx", oldText: "return null", newText: "return <main />" },
      { pattern: "**/*.tsx", path: "src" },
      { pattern: "TODO", path: "src", glob: "*.tsx", ignoreCase: true, literal: true, context: 2, limit: 10 },
      { path: "src", limit: 50 }
    ]);
  });
  it("uses OpenCode working directory to normalize SDK file and glob calls to real OpenCode schemas", () => {
    const prepared = prepareOpencodeSdkChatRequest(
      {
        model: "composer-2.5-sdk",
        messages: [
          {
            role: "system",
            content: [
              "Environment:",
              "  Working directory: /tmp/project",
              "  Workspace root folder: /tmp/project"
            ].join("\n")
          },
          { role: "user", content: "build a todo app in vite 8 and react" }
        ],
        tools: [
          {
            type: "function",
            function: {
              name: "write",
              description: "Writes a file to the local filesystem.",
              parameters: {
                type: "object",
                additionalProperties: false,
                properties: {
                  content: { type: "string", description: "The content to write to the file" },
                  filePath: { type: "string", description: "The absolute path to the file to write (must be absolute, not relative)" }
                },
                required: ["content", "filePath"]
              }
            }
          },
          {
            type: "function",
            function: {
              name: "read",
              description: "Read a file or directory from the local filesystem.",
              parameters: {
                type: "object",
                additionalProperties: false,
                properties: {
                  filePath: { type: "string", description: "The absolute path to the file or directory to read" }
                },
                required: ["filePath"]
              }
            }
          },
          {
            type: "function",
            function: {
              name: "edit",
              description: "Performs exact string replacements in files.",
              parameters: {
                type: "object",
                additionalProperties: false,
                properties: {
                  filePath: { type: "string", description: "The absolute path to the file to modify" },
                  oldString: { type: "string" },
                  newString: { type: "string" }
                },
                required: ["filePath", "oldString", "newString"]
              }
            }
          },
          {
            type: "function",
            function: {
              name: "glob",
              description: "Fast file pattern matching tool.",
              parameters: {
                type: "object",
                additionalProperties: false,
                properties: {
                  pattern: { type: "string", description: "The glob pattern to match files against" },
                  path: { type: "string", description: "The directory to search in" }
                },
                required: ["pattern"]
              }
            }
          }
        ]
      },
      { id: "composer-2.5-sdk" }
    );

    expect(prepared.toolContext).toEqual({ workingDirectory: "/tmp/project" });

    const toolCalls = toOpenAiToolCalls({
      responseId: "chatcmpl_test",
      tools: prepared.tools,
      context: prepared.toolContext,
      toolCalls: [
        { name: "write", arguments: { path: "src/App.tsx", fileText: "export default function App() { return null }" } },
        { name: "read", arguments: { path: "src/App.tsx" } },
        { name: "edit", arguments: { path: "src/App.tsx", oldString: "return null", newString: "return <main />" } },
        { name: "glob", arguments: { targeting: "src/**", glob_pattern: "*.tsx" } }
      ]
    });

    expect(toolCalls.map((call) => call.function.name)).toEqual(["write", "read", "edit", "glob"]);
    expect(toolCalls.map((call) => JSON.parse(call.function.arguments))).toEqual([
      { content: "export default function App() { return null }", filePath: "/tmp/project/src/App.tsx" },
      { filePath: "/tmp/project/src/App.tsx" },
      { filePath: "/tmp/project/src/App.tsx", oldString: "return null", newString: "return <main />" },
      { pattern: "**/*.tsx", path: "/tmp/project/src" }
    ]);
  });
  it("expands home-relative SDK paths for absolute OpenCode file schemas", () => {
    const tools = [
      {
        name: "write",
        parameters: {
          type: "object",
          properties: {
            filePath: { type: "string", description: "The absolute path to the file to write" },
            content: { type: "string" }
          },
          required: ["filePath", "content"]
        }
      }
    ];

    const toolCalls = toOpenAiToolCalls({
      responseId: "chatcmpl_home_path",
      tools,
      context: { workingDirectory: "/Users/example/project" },
      toolCalls: [
        { name: "write", arguments: { path: "~/Desktop/rain-in-spain.html", fileText: "<main>Rain</main>" } }
      ]
    });

    expect(toolCalls.map((call) => JSON.parse(call.function.arguments))).toEqual([
      { filePath: "/Users/example/Desktop/rain-in-spain.html", content: "<main>Rain</main>" }
    ]);
  });
  it("maps the live OpenCode build tool matrix including unique client tools", () => {
    const openCodeBuildTools = [
      {
        name: "bash",
        parameters: {
          type: "object",
          properties: {
            command: { type: "string" },
            timeout: { type: "integer" },
            workdir: { type: "string" },
            description: { type: "string" }
          },
          required: ["command", "description"]
        }
      },
      {
        name: "edit",
        parameters: {
          type: "object",
          properties: {
            filePath: { type: "string", description: "The absolute path to the file to modify" },
            oldString: { type: "string" },
            newString: { type: "string" },
            replaceAll: { type: "boolean" }
          },
          required: ["filePath", "oldString", "newString"]
        }
      },
      {
        name: "glob",
        parameters: {
          type: "object",
          properties: {
            pattern: { type: "string" },
            path: { type: "string", description: "The directory to search in" }
          },
          required: ["pattern"]
        }
      },
      {
        name: "grep",
        parameters: {
          type: "object",
          properties: {
            pattern: { type: "string" },
            path: { type: "string" },
            include: { type: "string" }
          },
          required: ["pattern"]
        }
      },
      {
        name: "read",
        parameters: {
          type: "object",
          properties: {
            filePath: { type: "string", description: "The absolute path to the file or directory to read" },
            offset: { type: "integer" },
            limit: { type: "integer" }
          },
          required: ["filePath"]
        }
      },
      {
        name: "skill",
        parameters: {
          type: "object",
          properties: { name: { type: "string" } },
          required: ["name"]
        }
      },
      {
        name: "task",
        parameters: {
          type: "object",
          properties: {
            description: { type: "string" },
            prompt: { type: "string" },
            subagent_type: { type: "string" },
            task_id: { type: "string" },
            command: { type: "string" }
          },
          required: ["description", "prompt", "subagent_type"]
        }
      },
      {
        name: "todowrite",
        parameters: {
          type: "object",
          properties: {
            todos: {
              type: "array",
              items: {
                type: "object",
                properties: {
                  content: { type: "string" },
                  status: { type: "string" },
                  priority: { type: "string" }
                },
                required: ["content", "status", "priority"]
              }
            }
          },
          required: ["todos"]
        }
      },
      {
        name: "webfetch",
        parameters: {
          type: "object",
          properties: {
            url: { type: "string" },
            format: { anyOf: [{ type: "string", enum: ["text", "markdown", "html"] }, { type: "null" }] },
            timeout: { type: "number" }
          },
          required: ["url"]
        }
      },
      {
        name: "write",
        parameters: {
          type: "object",
          properties: {
            content: { type: "string" },
            filePath: { type: "string", description: "The absolute path to the file to write (must be absolute, not relative)" }
          },
          required: ["content", "filePath"]
        }
      }
    ];

    const toolCalls = toOpenAiToolCalls({
      responseId: "chatcmpl_test",
      tools: openCodeBuildTools,
      context: { workingDirectory: "/tmp/project" },
      toolCalls: [
        { name: "shell", arguments: { command: "npm test", timeout: 120_000, workingDirectory: "/tmp/project" } },
        { name: "read", arguments: { path: "src/App.tsx", offset: 5, limit: 20 } },
        { name: "write", arguments: { path: "src/App.tsx", fileText: "export default function App() { return null }" } },
        { name: "edit", arguments: { path: "src/App.tsx", oldString: "return null", newString: "return <main />", replaceAll: true } },
        { name: "glob", arguments: { targetDirectory: "src", globPattern: "**/*.tsx" } },
        { name: "grep", arguments: { pattern: "TODO", path: "src", glob: "*.tsx" } },
        { name: "todowrite", arguments: { todos: [{ content: "Build app", status: "in_progress", priority: "high" }] } },
        { name: "delete", arguments: { path: "src/old.tsx" } },
        { name: "ls", arguments: { path: "src" } },
        { name: "semsearch", arguments: { query: "submit button", targetDirectories: ["src"] } },
        { name: "mcp", arguments: { providerIdentifier: "client", toolName: "webfetch", args: { url: "https://example.com", format: "markdown", timeout: 10 } } },
        {
          name: "mcp",
          arguments: {
            providerIdentifier: "client",
            toolName: "task",
            args: { description: "Inspect app", prompt: "Find the app entry point", subagent_type: "explore", command: "inspect" }
          }
        },
        { name: "mcp", arguments: { providerIdentifier: "client", toolName: "skill", args: { name: "customize-opencode" } } }
      ]
    });

    expect(toolCalls.map((call) => call.function.name)).toEqual([
      "bash",
      "read",
      "write",
      "edit",
      "glob",
      "grep",
      "todowrite",
      "bash",
      "glob",
      "bash",
      "webfetch",
      "task",
      "skill"
    ]);
    expect(toolCalls.map((call) => JSON.parse(call.function.arguments))).toEqual([
      { command: "npm test", timeout: 120_000, workdir: "/tmp/project", description: "Runs npm test" },
      { filePath: "/tmp/project/src/App.tsx", offset: 5, limit: 20 },
      { filePath: "/tmp/project/src/App.tsx", content: "export default function App() { return null }" },
      { filePath: "/tmp/project/src/App.tsx", oldString: "return null", newString: "return <main />", replaceAll: true },
      { pattern: "**/*.tsx", path: "/tmp/project/src" },
      { pattern: "TODO", path: "src", include: "*.tsx" },
      { todos: [{ content: "Build app", status: "in_progress", priority: "high" }] },
      { command: "rm -rf 'src/old.tsx'", description: "Runs rm -rf 'src/old.tsx'" },
      { pattern: "*", path: "src" },
      { command: "rg --line-number --color never --hidden 'submit button' 'src'", description: "Runs rg --line-number --color never --hidden" },
      { url: "https://example.com", format: "markdown", timeout: 10 },
      { description: "Inspect app", prompt: "Find the app entry point", subagent_type: "explore", command: "inspect" },
      { name: "customize-opencode" }
    ]);
  });
  it("maps a Vite React app-build flow through strict OpenCode schemas", () => {
    const tools = [
      {
        name: "bash",
        parameters: {
          type: "object",
          additionalProperties: false,
          properties: {
            command: { type: "string" },
            cwd: { type: "string" },
            timeout_ms: { type: "number" },
            description: { type: "string" }
          },
          required: ["command", "cwd", "timeout_ms", "description"]
        }
      },
      {
        name: "glob",
        parameters: {
          type: "object",
          additionalProperties: false,
          properties: {
            pattern: { type: "string" },
            path: { type: "string" }
          },
          required: ["pattern", "path"]
        }
      },
      {
        name: "write",
        parameters: {
          type: "object",
          additionalProperties: false,
          properties: {
            filePath: { type: "string", description: "The absolute path to the file to write" },
            content: { type: "string" }
          },
          required: ["filePath", "content"]
        }
      },
      {
        name: "edit",
        parameters: {
          type: "object",
          additionalProperties: false,
          properties: {
            filePath: { type: "string", description: "The absolute path to the file to modify" },
            oldString: { type: "string" },
            newString: { type: "string" }
          },
          required: ["filePath", "oldString", "newString"]
        }
      }
    ];
    const prepared = prepareOpencodeSdkChatRequest(
      {
        model: "composer-2.5-sdk",
        messages: [
          { role: "system", content: "Working directory: /tmp/todo-vite" },
          { role: "user", content: "build a todo app in vite 8 and react" }
        ],
        tools
      },
      { id: "composer-2.5-sdk" }
    );

    expect(prepared.tools.map((tool) => tool.name)).toEqual(["bash", "glob", "write", "edit"]);
    expect(prepared.prompt.text).not.toContain("SDK TOOL ROUTING MAP:");
    const generated = toOpenAiToolCalls({
      responseId: "chatcmpl_vite_flow",
      tools: prepared.tools,
      context: prepared.toolContext,
      toolCalls: [
        { name: "glob", arguments: { targetDirectory: "." } },
        { name: "shell", arguments: { command: "npm create vite@latest . -- --template react", workingDirectory: "/workspace" } },
        { name: "write", arguments: { path: "src/App.jsx", fileText: "export default function App() { return <main>Todos</main> }" } },
        { name: "edit", arguments: { path: "package.json", oldString: "\"scripts\": {", newString: "\"scripts\": {" } },
        { name: "shell", arguments: { command: "npm install && npm run build", timeout: 120_000 } }
      ]
    });

    expect(generated.map((call) => call.function.name)).toEqual(["glob", "bash", "write", "edit", "bash"]);
    expect(generated.map((call) => JSON.parse(call.function.arguments))).toEqual([
      { pattern: "**/*", path: "/tmp/todo-vite" },
      { command: "npm create vite@latest . -- --template react", cwd: ".", timeout_ms: 120_000, description: "Runs npm create vite@latest . --" },
      { filePath: "/tmp/todo-vite/src/App.jsx", content: "export default function App() { return <main>Todos</main> }" },
      { filePath: "/tmp/todo-vite/package.json", oldString: "\"scripts\": {", newString: "\"scripts\": {" },
      { command: "npm install && npm run build", cwd: ".", timeout_ms: 120_000, description: "Runs npm install && npm run" }
    ]);

    const continued = prepareOpencodeSdkChatRequest(
      {
        model: "composer-2.5-sdk",
        messages: [
          { role: "system", content: "Working directory: /tmp/todo-vite" },
          { role: "user", content: "build a todo app in vite 8 and react" },
          { role: "assistant", content: null, tool_calls: generated },
          { role: "tool", tool_call_id: generated[0].id, content: "{\"files\":[]}" },
          { role: "tool", tool_call_id: generated[1].id, content: "{\"exitCode\":0,\"stdout\":\"created\",\"stderr\":\"\"}" },
          { role: "tool", tool_call_id: generated[2].id, content: "{\"content\":\"ok\"}" },
          { role: "tool", tool_call_id: generated[3].id, content: "{\"diff\":\"ok\"}" },
          { role: "tool", tool_call_id: generated[4].id, content: "{\"exitCode\":0,\"stdout\":\"built\",\"stderr\":\"\"}" }
        ],
        tools
      },
      { id: "composer-2.5-sdk" }
    );
    const feedback = continued.prompt.text
      .split("\n")
      .filter((item) => item.startsWith("LOCAL OPENCODE TOOL RESULT: "))
      .map((line) => JSON.parse(line.slice("LOCAL OPENCODE TOOL RESULT: ".length)));

    expect(feedback.map((item) => item.name)).toEqual(["glob", "shell", "write", "edit", "shell"]);
    expect(feedback.map((item) => item.args)).toEqual([
      { targetDirectory: "." },
      { command: "npm create vite@latest . -- --template react", workingDirectory: "/workspace" },
      { path: "src/App.jsx", fileText: "export default function App() { return <main>Todos</main> }" },
      { path: "package.json", oldString: "\"scripts\": {", newString: "\"scripts\": {" },
      { command: "npm install && npm run build", timeout: 120_000 }
    ]);
  });
  it("normalizes Cursor-style tool names and arguments to the client schema", () => {
    const toolCalls = toOpenAiToolCalls({
      responseId: "chatcmpl_test",
      tools: [
        {
          name: "write",
          parameters: {
            type: "object",
            additionalProperties: false,
            properties: {
              filePath: { type: "string" },
              content: { type: "string" }
            },
            required: ["filePath", "content"]
          }
        },
        {
          name: "edit",
          parameters: {
            type: "object",
            additionalProperties: false,
            properties: {
              filePath: { type: "string" },
              oldString: { type: "string" },
              newString: { type: "string" }
            },
            required: ["filePath", "oldString", "newString"]
          }
        },
        {
          name: "bash",
          parameters: {
            type: "object",
            additionalProperties: false,
            properties: { command: { type: "string" } },
            required: ["command"]
          }
        }
      ],
      toolCalls: [
        { name: "write_file", arguments: { target_file: "index.html", new_contents: "<main>Hello</main>", extra: "drop me" } },
        { name: "edit_file", arguments: { path: "index.html", old_string: "Hello", new_contents: "Hi" } },
        { name: "run_terminal_cmd", arguments: { cmd: "npm test" } }
      ]
    });

    expect(toolCalls.map((call) => call.function.name)).toEqual(["write", "edit", "bash"]);
    expect(toolCalls.map((call) => JSON.parse(call.function.arguments))).toEqual([
      { filePath: "index.html", content: "<main>Hello</main>" },
      { filePath: "index.html", oldString: "Hello", newString: "Hi" },
      { command: "npm test" }
    ]);
  });
  it("maps SDK calls through composed and wrapped JSON schemas", () => {
    const prepared = prepareOpencodeSdkChatRequest(
      {
        model: "composer-2.5-sdk",
        messages: [{ role: "user", content: "build the app" }],
        tools: [
          {
            name: "run_command",
            json_schema: {
              schema: {
                allOf: [
                  {
                    type: "object",
                    properties: {
                      shellCommand: { type: "string" }
                    },
                    required: ["shellCommand"]
                  },
                  {
                    type: "object",
                    properties: {
                      workingDir: { type: "string" },
                      timeoutSeconds: { type: "number", description: "Timeout in seconds" },
                      description: { type: "string" }
                    }
                  }
                ],
                additionalProperties: false
              }
            }
          },
          {
            name: "workspace_file",
            input_schema: {
              anyOf: [
                {
                  type: "object",
                  properties: {
                    action: { type: "string", const: "create" },
                    target: { type: "string" },
                    body: { type: "string" }
                  },
                  required: ["action", "target", "body"]
                },
                {
                  type: "object",
                  properties: {
                    action: { type: "string", const: "replace" },
                    target: { type: "string" },
                    find: { type: "string" },
                    replaceWith: { type: "string" }
                  },
                  required: ["action", "target", "find", "replaceWith"]
                }
              ],
              additionalProperties: false
            }
          }
        ]
      },
      { id: "composer-2.5-sdk" }
    );

    expect(prepared.tools.map((tool) => tool.name)).toEqual(["run_command", "workspace_file"]);
    expect(prepared.prompt.text).not.toContain("SDK TOOL ROUTING MAP:");

    const toolCalls = toOpenAiToolCalls({
      responseId: "chatcmpl_test",
      tools: prepared.tools,
      toolCalls: [
        { name: "shell", arguments: { command: "npm run build", workingDirectory: "/workspace", timeout: 120_000 } },
        { name: "write", arguments: { path: "src/App.jsx", fileText: "export default function App() { return null }" } },
        { name: "edit", arguments: { path: "src/App.jsx", oldString: "return null", newString: "return <main />" } }
      ],
      context: { workingDirectory: "/tmp/composed-app" }
    });

    expect(toolCalls.map((call) => call.function.name)).toEqual(["run_command", "workspace_file", "workspace_file"]);
    expect(toolCalls.map((call) => JSON.parse(call.function.arguments))).toEqual([
      {
        shellCommand: "npm run build",
        timeoutSeconds: 120
      },
      {
        action: "create",
        target: "src/App.jsx",
        body: "export default function App() { return null }"
      },
      {
        action: "replace",
        target: "src/App.jsx",
        find: "return null",
        replaceWith: "return <main />"
      }
    ]);
  });
  it("maps SDK calls through local JSON schema references", () => {
    const prepared = prepareOpencodeSdkChatRequest(
      {
        model: "composer-2.5-sdk",
        messages: [{ role: "user", content: "write the referenced schema file" }],
        tools: [
          {
            name: "workspace_file",
            parameters: {
              $ref: "#/$defs/FileInput",
              $defs: {
                FileInput: {
                  type: "object",
                  properties: {
                    operation: { $ref: "#/$defs/FileOperation" },
                    absolutePath: { type: "string", description: "absolute path to the file" },
                    text: { type: "string" }
                  },
                  required: ["operation", "absolutePath", "text"],
                  additionalProperties: false
                },
                FileOperation: {
                  type: "string",
                  enum: ["create", "replace", "read"]
                }
              }
            }
          }
        ]
      },
      { id: "composer-2.5-sdk" }
    );

    expect(prepared.tools.map((tool) => tool.name)).toEqual(["workspace_file"]);
    expect(prepared.prompt.text).not.toContain("SDK TOOL ROUTING MAP:");

    const toolCalls = toOpenAiToolCalls({
      responseId: "chatcmpl_test",
      tools: prepared.tools,
      context: { workingDirectory: "/tmp/ref-schema-app" },
      toolCalls: [
        {
          name: "write",
          arguments: {
            path: "src/App.jsx",
            fileText: "export default function App() { return <main>Ref</main> }"
          }
        }
      ]
    });

    expect(toolCalls.map((call) => call.function.name)).toEqual(["workspace_file"]);
    expect(JSON.parse(toolCalls[0].function.arguments)).toEqual({
      operation: "create",
      absolutePath: "/tmp/ref-schema-app/src/App.jsx",
      text: "export default function App() { return <main>Ref</main> }"
    });
  });
  it("maps SDK calls to generic harness schemas by reusable tool shape", () => {
    const toolCalls = toOpenAiToolCalls({
      responseId: "chatcmpl_test",
      tools: [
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
      ],
      toolCalls: [
        { name: "write", arguments: { path: "src/App.tsx", fileText: "export default function App() { return null }" } },
        { name: "edit", arguments: { path: "src/App.tsx", oldString: "return null", newString: "return <main />" } },
        { name: "shell", arguments: { command: "npm test", workingDirectory: "src" } },
        { name: "glob", arguments: { globPattern: "**/*.tsx", targetDirectory: "src" } }
      ]
    });

    expect(toolCalls.map((call) => call.function.name)).toEqual(["workspace_file", "workspace_file", "run_command", "discover_files"]);
    expect(toolCalls.map((call) => JSON.parse(call.function.arguments))).toEqual([
      { action: "write", target: "src/App.tsx", body: "export default function App() { return null }" },
      { action: "replace", target: "src/App.tsx", find: "return null", replaceWith: "return <main />" },
      { shellCommand: "npm test", dir: "src" },
      { includePattern: "**/*.tsx", dir: "src" }
    ]);
  });
  it("maps SDK builtins to schema-compatible prefixed server tools", () => {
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
              contents: { type: "string" }
            },
            required: ["file_path", "contents"]
          }
        }
      ],
      toolCalls: [
        {
          name: "write",
          arguments: {
            path: "src/App.tsx",
            fileText: "export default function App() { return null }"
          }
        }
      ]
    });

    expect(toolCalls[0].function.name).toBe("probe_write_file");
    expect(JSON.parse(toolCalls[0].function.arguments)).toEqual({
      file_path: "src/App.tsx",
      contents: "export default function App() { return null }"
    });
  });
  it("does not map SDK edits to schemas missing replacement arguments", () => {
    const toolCalls = toOpenAiToolCalls({
      responseId: "chatcmpl_test",
      tools: [
        {
          name: "replace_file",
          parameters: {
            type: "object",
            additionalProperties: false,
            properties: {
              path: { type: "string" },
              search: { type: "string" }
            },
            required: ["path", "search"]
          }
        }
      ],
      toolCalls: [{ name: "edit", arguments: { path: "src/App.tsx", oldString: "Hello", newString: "Hi" } }]
    });

    expect(toolCalls).toEqual([]);
  });
  it("does not map exact SDK edit names to incompatible schemas", () => {
    const toolCalls = toOpenAiToolCalls({
      responseId: "chatcmpl_test",
      tools: [
        {
          name: "edit",
          parameters: {
            type: "object",
            additionalProperties: false,
            properties: {
              path: { type: "string" },
              search: { type: "string" }
            },
            required: ["path", "search"]
          }
        }
      ],
      toolCalls: [{ name: "edit", arguments: { path: "src/App.tsx", oldString: "Hello", newString: "Hi" } }]
    });

    expect(toolCalls).toEqual([]);
  });
  it("accepts exact client-native batch edit arguments before SDK shape heuristics", () => {
    const arguments_ = {
      path: "memory/2026-08-19.md",
      edits: [{ oldText: "before", newText: "after" }]
    };
    const toolCalls = toOpenAiToolCalls({
      responseId: "chatcmpl_test",
      tools: [
        {
          name: "edit",
          parameters: {
            type: "object",
            additionalProperties: false,
            properties: {
              path: { type: "string" },
              edits: {
                type: "array",
                items: {
                  type: "object",
                  additionalProperties: false,
                  properties: {
                    oldText: { type: "string" },
                    newText: { type: "string" }
                  },
                  required: ["oldText", "newText"]
                }
              }
            },
            required: ["path", "edits"]
          }
        }
      ],
      toolCalls: [{ name: "edit", arguments: arguments_ }]
    });

    expect(toolCalls).toHaveLength(1);
    expect(toolCalls[0].function.name).toBe("edit");
    expect(JSON.parse(toolCalls[0].function.arguments)).toEqual(arguments_);
  });
  it("maps SDK ls calls to glob tools when a client has no ls tool", () => {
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
      toolCalls: [{ name: "ls", arguments: { path: "src" } }]
    });

    expect(toolCalls[0].function.name).toBe("glob");
    expect(JSON.parse(toolCalls[0].function.arguments)).toEqual({ pattern: "*", path: "src" });
  });
  it("emulates SDK file writes through shell when shell is the only compatible client tool", () => {
    const toolCalls = toOpenAiToolCalls({
      responseId: "chatcmpl_test",
      tools: [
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
      ],
      toolCalls: [{ name: "write", arguments: { path: "src/App.tsx", fileText: "hello\nworld" } }]
    });

    expect(toolCalls[0].function.name).toBe("bash");
    const args = JSON.parse(toolCalls[0].function.arguments);
    expect(args.command).toContain("cat > 'src/App.tsx'");
    expect(args.command).toContain("hello\nworld");
    expect(args.description).toContain("mkdir -p");
  });
  it("emulates SDK partial reads through shell without reading the whole file", () => {
    const toolCalls = toOpenAiToolCalls({
      responseId: "chatcmpl_test",
      tools: [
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
      ],
      toolCalls: [{ name: "read", arguments: { path: "src/App.tsx", offset: 5, limit: 10 } }]
    });

    expect(toolCalls[0].function.name).toBe("bash");
    const args = JSON.parse(toolCalls[0].function.arguments);
    expect(args.command).toBe("sed -n '5,14p' 'src/App.tsx'");
    expect(args.description).toBe("Runs sed -n '5,14p' 'src/App.tsx'");
  });
  it("emulates SDK edits through shell when shell is the only compatible client tool", () => {
    const toolCalls = toOpenAiToolCalls({
      responseId: "chatcmpl_test",
      tools: [
        {
          name: "run_command",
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
      ],
      toolCalls: [{ name: "edit", arguments: { path: "src/App.tsx", oldString: "return null", newString: "return <main />" } }]
    });

    expect(toolCalls[0].function.name).toBe("run_command");
    const args = JSON.parse(toolCalls[0].function.arguments);
    expect(args.command).toContain("from pathlib import Path");
    expect(args.command).toContain('path = Path("src/App.tsx")');
    expect(args.command).toContain('old = "return null"');
    expect(args.command).toContain('new = "return <main />"');
    expect(args.command).toContain("text.replace(old, new, 1)");
    expect(args.description).toContain("python3");
  });
  it("drops synthetic SDK shell workdirs so OpenCode uses its local cwd", () => {
    const toolCalls = toOpenAiToolCalls({
      responseId: "chatcmpl_test",
      tools: [
        {
          name: "bash",
          parameters: {
            type: "object",
            additionalProperties: false,
            properties: { command: { type: "string" }, workdir: { type: "string" } },
            required: ["command"]
          }
        }
      ],
      toolCalls: [{ name: "shell", arguments: { command: "npm install && npm test", workingDirectory: "/workspace" } }]
    });

    expect(JSON.parse(toolCalls[0].function.arguments)).toEqual({ command: "npm install && npm test" });
  });
  it("fills required shell cwd and timeout fields for strict harness command tools", () => {
    const toolCalls = toOpenAiToolCalls({
      responseId: "chatcmpl_test",
      tools: [
        {
          name: "run_command",
          parameters: {
            type: "object",
            additionalProperties: false,
            properties: {
              command: { type: "string" },
              cwd: { type: "string" },
              timeout_ms: { type: "number" },
              description: { type: "string" }
            },
            required: ["command", "cwd", "timeout_ms", "description"]
          }
        }
      ],
      toolCalls: [{ name: "shell", arguments: { command: "npm test", workingDirectory: "/workspace" } }]
    });

    expect(JSON.parse(toolCalls[0].function.arguments)).toEqual({
      command: "npm test",
      cwd: ".",
      timeout_ms: 120_000,
      description: "Runs npm test"
    });
  });
  it("backgrounds SDK server shell calls so OpenCode is not blocked", () => {
    const toolCalls = toOpenAiToolCalls({
      responseId: "chatcmpl_test",
      tools: [
        {
          name: "bash",
          parameters: {
            type: "object",
            additionalProperties: false,
            properties: {
              command: { type: "string" },
              workdir: { type: "string" },
              description: { type: "string" }
            },
            required: ["command", "description"]
          }
        }
      ],
      toolCalls: [
        {
          name: "shell",
          arguments: {
            command: "python3 -m http.server 8080",
            workingDirectory: "/Users/example/site"
          }
        }
      ]
    });

    const args = JSON.parse(toolCalls[0].function.arguments) as Record<string, string>;
    expect(args.command).toContain("nohup sh -lc 'python3 -m http.server 8080'");
    expect(args.command).toMatch(/\/tmp\/opencode-background-[0-9a-f]{8}\.log/);
    expect(args.command).toContain("& echo \"Started background process pid=$!");
    expect(args.workdir).toBe("/Users/example/site");
    expect(args.description).toBe("Starts background process: Runs python3 -m http.server 8080");
  });
  it("preserves recursive Cursor targeting without leaking absolute target paths into glob patterns", () => {
    const toolCalls = toOpenAiToolCalls({
      responseId: "chatcmpl_test",
      tools: [
        {
          name: "glob",
          parameters: {
            type: "object",
            additionalProperties: false,
            properties: { pattern: { type: "string" } },
            required: ["pattern"]
          }
        }
      ],
      toolCalls: [{ name: "file_search", arguments: { targeting: "/Users/example/project/**", glob_pattern: "*.ts" } }]
    });

    expect(JSON.parse(toolCalls[0].function.arguments)).toEqual({ pattern: "**/*.ts" });
  });
  it("repairs swapped SDK glob pattern and path values", () => {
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
      toolCalls: [{ name: "glob", arguments: { targetDirectory: "**/*.tsx", globPattern: "/tmp/project" } }]
    });

    expect(JSON.parse(toolCalls[0].function.arguments)).toEqual({ pattern: "**/*.tsx", path: "/tmp/project" });
  });
  it("repairs swapped SDK glob values when the search root is current directory", () => {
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
      toolCalls: [{ name: "glob", arguments: { targetDirectory: "**/*", globPattern: "." } }]
    });

    expect(JSON.parse(toolCalls[0].function.arguments)).toEqual({ pattern: "**/*", path: "." });
  });
  it("defaults empty SDK glob calls to a valid OpenCode workspace glob", () => {
    const toolCalls = toOpenAiToolCalls({
      responseId: "chatcmpl_test",
      tools: [
        {
          name: "glob",
          parameters: {
            type: "object",
            additionalProperties: false,
            properties: { pattern: { type: "string" } },
            required: ["pattern"]
          }
        }
      ],
      toolCalls: [{ name: "glob", arguments: {} }]
    });

    expect(JSON.parse(toolCalls[0].function.arguments)).toEqual({ pattern: "**/*" });
  });
  it("does not emit schema-invalid file tool calls", () => {
    const toolCalls = toOpenAiToolCalls({
      responseId: "chatcmpl_test",
      tools: [
        {
          name: "write",
          parameters: {
            type: "object",
            additionalProperties: false,
            properties: {
              filePath: { type: "string" },
              content: { type: "string" }
            },
            required: ["filePath", "content"]
          }
        }
      ],
      toolCalls: [{ name: "write", arguments: { path: "src/App.tsx" } }]
    });

    expect(toolCalls).toEqual([]);
  });
  it("maps SDK directory-only glob calls to a valid OpenCode glob", () => {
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
      toolCalls: [{ name: "glob", arguments: { targetDirectory: "src" } }]
    });

    expect(JSON.parse(toolCalls[0].function.arguments)).toEqual({ pattern: "**/*", path: "src" });
  });
  it("fills a required glob path with the harness workspace root", () => {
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
            required: ["pattern", "path"]
          }
        }
      ],
      toolCalls: [{ name: "glob", arguments: { globPattern: "**/*.tsx" } }]
    });

    expect(JSON.parse(toolCalls[0].function.arguments)).toEqual({ pattern: "**/*.tsx", path: "." });
  });
  it("maps SDK glob calls to query-based file search schemas", () => {
    const toolCalls = toOpenAiToolCalls({
      responseId: "chatcmpl_test",
      tools: [
        {
          name: "file_search",
          parameters: {
            type: "object",
            additionalProperties: false,
            properties: {
              query: { type: "string" },
              basePath: { type: "string" }
            },
            required: ["query"]
          }
        }
      ],
      toolCalls: [{ name: "glob", arguments: { globPattern: "**/*.tsx", targetDirectory: "src" } }]
    });

    expect(toolCalls[0].function.name).toBe("file_search");
    expect(JSON.parse(toolCalls[0].function.arguments)).toEqual({ query: "**/*.tsx", basePath: "src" });
  });
  it("maps SDK ls calls to query-based file search schemas", () => {
    const toolCalls = toOpenAiToolCalls({
      responseId: "chatcmpl_test",
      tools: [
        {
          name: "find_files",
          parameters: {
            type: "object",
            additionalProperties: false,
            properties: {
              filePattern: { type: "string" },
              root: { type: "string" }
            },
            required: ["filePattern"]
          }
        }
      ],
      toolCalls: [{ name: "ls", arguments: { path: "src" } }]
    });

    expect(toolCalls[0].function.name).toBe("find_files");
    expect(JSON.parse(toolCalls[0].function.arguments)).toEqual({ filePattern: "*", root: "src" });
  });
  it("does not map SDK glob calls to generic semantic query tools", () => {
    const toolCalls = toOpenAiToolCalls({
      responseId: "chatcmpl_test",
      tools: [
        {
          name: "semantic_search",
          parameters: {
            type: "object",
            additionalProperties: false,
            properties: { query: { type: "string" } },
            required: ["query"]
          }
        }
      ],
      toolCalls: [{ name: "glob", arguments: { globPattern: "**/*.tsx" } }]
    });

    expect(toolCalls).toEqual([]);
  });
  it("does not emit schema-invalid specific MCP tool calls", () => {
    const toolCalls = toOpenAiToolCalls({
      responseId: "chatcmpl_test",
      tools: [
        {
          name: "mcp__github__create_issue",
          parameters: {
            type: "object",
            additionalProperties: false,
            properties: {
              title: { type: "string" },
              body: { type: "string" }
            },
            required: ["title"]
          }
        }
      ],
      toolCalls: [
        {
          name: "mcp",
          arguments: {
            providerIdentifier: "github",
            toolName: "create_issue",
            args: { body: "Missing required title" }
          }
        }
      ]
    });

    expect(toolCalls).toEqual([]);
  });
  it("does not emit wrapper MCP calls with schema-invalid nested input", () => {
    const tools = [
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
                file_path: { type: "string" },
                contents: { type: "string" }
              },
              required: ["file_path", "contents"]
            }
          },
          required: ["serverName", "toolName", "input"]
        }
      }
    ];
    const missingContentsCall = {
      name: "mcp",
      arguments: {
        providerIdentifier: "filesystem",
        toolName: "write_file",
        args: { file_path: "src/App.tsx" }
      }
    };

    const toolCalls = toOpenAiToolCalls({
      responseId: "chatcmpl_test",
      tools,
      toolCalls: [missingContentsCall]
    });
    const hint = toolCallRetryHint({ tools, toolCall: missingContentsCall });

    expect(toolCalls).toEqual([]);
    expect(hint).toContain("input.file_path:string");
    expect(hint).toContain("input.contents:string");
  });
  it("maps SDK file operations to Anthropic-style text editor schemas", () => {
    const tools = [
      {
        name: "str_replace_editor",
        parameters: {
          type: "object",
          additionalProperties: false,
          properties: {
            command: { type: "string" },
            path: { type: "string" },
            file_text: { type: "string" },
            old_str: { type: "string" },
            new_str: { type: "string" },
            view_range: { type: "array", items: { type: "integer" } }
          },
          required: ["command", "path"]
        }
      }
    ];

    const toolCalls = toOpenAiToolCalls({
      responseId: "chatcmpl_test",
      tools,
      toolCalls: [
        { name: "write", arguments: { path: "src/App.tsx", fileText: "export default function App() { return null }" } },
        { name: "read", arguments: { path: "src/App.tsx", offset: 10, limit: 20 } },
        { name: "edit", arguments: { path: "src/App.tsx", oldString: "Hello", newString: "Hi" } }
      ]
    });

    expect(toolCalls.map((call) => call.function.name)).toEqual(["str_replace_editor", "str_replace_editor", "str_replace_editor"]);
    expect(toolCalls.map((call) => JSON.parse(call.function.arguments))).toEqual([
      { command: "create", path: "src/App.tsx", file_text: "export default function App() { return null }" },
      { command: "view", path: "src/App.tsx", view_range: [10, 29] },
      { command: "str_replace", path: "src/App.tsx", old_str: "Hello", new_str: "Hi" }
    ]);
  });
  it("maps SDK file operations to action-based compound file tools", () => {
    const tools = [
      {
        name: "file_manager",
        parameters: {
          type: "object",
          additionalProperties: false,
          properties: {
            action: { type: "string", enum: ["read", "write", "replace", "delete"] },
            path: { type: "string" },
            content: { type: "string" },
            old: { type: "string" },
            replacement: { type: "string" },
            offset: { type: "integer" },
            limit: { type: "integer" }
          },
          required: ["action", "path"]
        }
      }
    ];

    const toolCalls = toOpenAiToolCalls({
      responseId: "chatcmpl_test",
      tools,
      toolCalls: [
        { name: "write", arguments: { path: "src/App.tsx", fileText: "export default function App() { return null }" } },
        { name: "read", arguments: { path: "src/App.tsx", offset: 5, limit: 10 } },
        { name: "edit", arguments: { path: "src/App.tsx", oldString: "Hello", newString: "Hi" } },
        { name: "delete", arguments: { path: "src/old.tsx" } }
      ]
    });

    expect(toolCalls.map((call) => call.function.name)).toEqual(["file_manager", "file_manager", "file_manager", "file_manager"]);
    expect(toolCalls.map((call) => JSON.parse(call.function.arguments))).toEqual([
      { action: "write", path: "src/App.tsx", content: "export default function App() { return null }" },
      { action: "read", path: "src/App.tsx", offset: 5, limit: 10 },
      { action: "replace", path: "src/App.tsx", old: "Hello", replacement: "Hi" },
      { action: "delete", path: "src/old.tsx" }
    ]);
  });
  it("maps SDK edit streamContent calls to write-compatible tools", () => {
    const toolCalls = toOpenAiToolCalls({
      responseId: "chatcmpl_test",
      tools: [
        {
          name: "write_file",
          parameters: {
            type: "object",
            additionalProperties: false,
            properties: {
              filePath: { type: "string" },
              content: { type: "string" }
            },
            required: ["filePath", "content"]
          }
        }
      ],
      toolCalls: [
        {
          name: "edit",
          arguments: {
            path: "src/App.tsx",
            streamContent: "export default function App() { return null }"
          }
        }
      ]
    });

    expect(toolCalls[0].function.name).toBe("write_file");
    expect(JSON.parse(toolCalls[0].function.arguments)).toEqual({
      filePath: "src/App.tsx",
      content: "export default function App() { return null }"
    });
  });
  it("maps SDK calls into wrapper object tool schemas", () => {
    const tools = [
      {
        name: "wrapped_bash",
        parameters: {
          type: "object",
          additionalProperties: false,
          properties: {
            input: {
              type: "object",
              additionalProperties: false,
              properties: {
                command: { type: "string" },
                workdir: { type: "string" }
              },
              required: ["command"]
            }
          },
          required: ["input"]
        }
      },
      {
        name: "wrapped_files",
        parameters: {
          type: "object",
          additionalProperties: false,
          properties: {
            input: {
              type: "object",
              additionalProperties: false,
              properties: {
                action: { type: "string", enum: ["read", "write", "replace", "delete"] },
                path: { type: "string" },
                content: { type: "string" },
                old: { type: "string" },
                replacement: { type: "string" }
              },
              required: ["action", "path"]
            }
          },
          required: ["input"]
        }
      }
    ];

    const toolCalls = toOpenAiToolCalls({
      responseId: "chatcmpl_test",
      tools,
      toolCalls: [
        { name: "shell", arguments: { command: "npm test", workingDirectory: "/tmp/app" } },
        { name: "write", arguments: { path: "src/App.tsx", fileText: "export default function App() { return null }" } },
        { name: "edit", arguments: { path: "src/App.tsx", oldString: "Hello", newString: "Hi" } }
      ]
    });

    expect(toolCalls.map((call) => call.function.name)).toEqual(["wrapped_bash", "wrapped_files", "wrapped_files"]);
    expect(toolCalls.map((call) => JSON.parse(call.function.arguments))).toEqual([
      { input: { command: "npm test", workdir: "/tmp/app" } },
      { input: { action: "write", path: "src/App.tsx", content: "export default function App() { return null }" } },
      { input: { action: "replace", path: "src/App.tsx", old: "Hello", replacement: "Hi" } }
    ]);
  });
  it("maps SDK patchContent edits to apply-patch style tools", () => {
    const patch = [
      "*** Begin Patch",
      "*** Update File: src/App.tsx",
      "@@",
      "-return null",
      "+return <main />",
      "*** End Patch"
    ].join("\n");
    const toolCalls = toOpenAiToolCalls({
      responseId: "chatcmpl_test",
      tools: [
        {
          name: "apply_patch",
          parameters: {
            type: "object",
            additionalProperties: false,
            properties: {
              patch: { type: "string" },
              path: { type: "string" }
            },
            required: ["patch"]
          }
        }
      ],
      toolCalls: [{ name: "edit", arguments: { path: "src/App.tsx", patchContent: patch } }]
    });

    expect(toolCalls[0].function.name).toBe("apply_patch");
    expect(JSON.parse(toolCalls[0].function.arguments)).toEqual({
      path: "src/App.tsx",
      patch
    });
  });
  it("maps SDK patchContent edits without a separate path to patch-only tools", () => {
    const patch = [
      "*** Begin Patch",
      "*** Update File: src/App.tsx",
      "@@",
      "-return null",
      "+return <main />",
      "*** End Patch"
    ].join("\n");
    const toolCalls = toOpenAiToolCalls({
      responseId: "chatcmpl_test",
      tools: [
        {
          name: "apply_patch",
          parameters: {
            type: "object",
            additionalProperties: false,
            properties: {
              patch: { type: "string" }
            },
            required: ["patch"]
          }
        }
      ],
      toolCalls: [{ name: "edit", arguments: { patchContent: patch } }]
    });

    expect(toolCalls[0].function.name).toBe("apply_patch");
    expect(JSON.parse(toolCalls[0].function.arguments)).toEqual({ patch });
    expect(
      responseObject({
        id: "resp_patch",
        created: 1,
        model: "composer-2.5",
        text: "",
        toolCalls,
        promptChars: 20
      }).output
    ).toEqual([
      expect.objectContaining({
        type: "function_call",
        call_id: toolCalls[0].id,
        name: "apply_patch",
        arguments: JSON.stringify({ patch })
      })
    ]);
  });
  it("maps SDK file operations to apply-patch style tools", () => {
    const tools = [
      {
        name: "apply_patch",
        parameters: {
          type: "object",
          additionalProperties: false,
          properties: {
            patch: { type: "string" },
            path: { type: "string" }
          },
          required: ["patch"]
        }
      }
    ];

    const toolCalls = toOpenAiToolCalls({
      responseId: "chatcmpl_test",
      tools,
      toolCalls: [
        { name: "write", arguments: { path: "src/App.tsx", fileText: "export default function App() {\n  return null\n}\n" } },
        { name: "edit", arguments: { path: "src/App.tsx", oldString: "return null", newString: "return <main />" } },
        { name: "delete", arguments: { path: "src/old.tsx" } }
      ]
    });

    expect(toolCalls.map((call) => call.function.name)).toEqual(["apply_patch", "apply_patch", "apply_patch"]);
    expect(toolCalls.map((call) => JSON.parse(call.function.arguments))).toEqual([
      {
        path: "src/App.tsx",
        patch: [
          "*** Begin Patch",
          "*** Add File: src/App.tsx",
          "+export default function App() {",
          "+  return null",
          "+}",
          "*** End Patch"
        ].join("\n")
      },
      {
        path: "src/App.tsx",
        patch: [
          "*** Begin Patch",
          "*** Update File: src/App.tsx",
          "@@",
          "-return null",
          "+return <main />",
          "*** End Patch"
        ].join("\n")
      },
      {
        path: "src/old.tsx",
        patch: [
          "*** Begin Patch",
          "*** Delete File: src/old.tsx",
          "*** End Patch"
        ].join("\n")
      }
    ]);
  });
  it("does not emit SDK-native tool names outside the advertised client tools", () => {
    const toolCalls = toOpenAiToolCalls({
      responseId: "chatcmpl_test",
      tools: [
        {
          name: "notify",
          parameters: {
            type: "object",
            additionalProperties: false,
            properties: { message: { type: "string" } },
            required: ["message"]
          }
        }
      ],
      toolCalls: [{ name: "shell", arguments: { command: "pwd" } }]
    });

    expect(toolCalls).toEqual([]);
  });
});
