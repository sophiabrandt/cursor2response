import { describe, expect, it } from "vitest";
import { prepareChatRequest, prepareOpencodeSdkChatRequest, prepareResponsesRequest, responseObject } from "../openai.ts";
import { toOpenAiToolCalls } from "./tool-calls.ts";
import { toolCallRetryHint } from "./tool-inventory.ts";

describe("OpenAI compatibility adapter", () => {
  it("registers OpenAI function tools without serializing their schema into the prompt", () => {
    const prepared = prepareChatRequest(
      {
        model: "composer-2.5",
        messages: [{ role: "user", content: "list files" }],
        tools: [
          {
            type: "function",
            function: {
              name: "glob",
              description: "Find files",
              parameters: { type: "object", properties: { pattern: { type: "string" } } }
            }
          }
        ]
      },
      { id: "composer-2.5" }
    );
    expect(prepared.tools).toEqual([
      {
        name: "glob",
        description: "Find files",
        parameters: { type: "object", properties: { pattern: { type: "string" } } }
      }
    ]);
    expect(prepared.prompt.mode).toBe("agent");
    expect(prepared.prompt.text).toContain("already in Agent mode");
    expect(prepared.prompt.text).toContain("Never claim that tools are unavailable");
    expect(prepared.prompt.text).toContain("Client tools are registered natively with Cursor SDK");
    expect(prepared.prompt.text).not.toContain("CLIENT TOOL INVENTORY:");
    expect(prepared.prompt.text).not.toContain('"name":"glob"');
  });
  it("never rewrites the prompt to demand a tool call, even for mutation-sounding requests", () => {
    const tools = [
      {
        type: "function",
        function: {
          name: "write",
          parameters: { type: "object", properties: { path: { type: "string" }, content: { type: "string" } } }
        }
      }
    ];
    const request = {
      model: "composer-2.5",
      messages: [{ role: "user", content: "create ~/todo/app.ts and build the project" }],
      tools
    };
    const directives = [
      "LOCAL TOOL REQUIRED FOR THE LATEST USER REQUEST:",
      "WORKSPACE MUTATION REQUIRED:",
      "SDK WORKSPACE MUTATION REQUIRED:",
      "WORKSPACE INSPECTION REQUIRED:",
      "TOOL CALL RETRY",
      "Your next tool call must be",
      "Switched to agent mode successfully"
    ];
    const userText = "create ~/todo/app.ts and build the project";
    for (const prepared of [
      prepareChatRequest(request, { id: "composer-2.5" }),
      prepareOpencodeSdkChatRequest(request, { id: "composer-2.5-sdk" }),
      prepareResponsesRequest(
        { model: "gpt-5.6-sol", input: [{ role: "user", content: [{ type: "input_text", text: userText }] }], tools },
        { id: "gpt-5.6-sol" }
      )
    ]) {
      for (const directive of directives) {
        expect(prepared.prompt.text).not.toContain(directive);
      }
      expect(prepared.prompt.text).toContain(userText);
    }
  });
  it("registers pi find as a native SDK custom tool", () => {
    const prepared = prepareOpencodeSdkChatRequest(
      {
        model: "composer-2.5-sdk",
        messages: [{ role: "user", content: "find source files" }],
        tool_choice: { type: "function", function: { name: "find" } },
        tools: [
          {
            name: "find",
            description: "Find files by glob pattern",
            input_schema: {
              type: "object",
              additionalProperties: false,
              properties: {
                pattern: { type: "string" },
                path: { type: "string" },
                limit: { type: "number" }
              },
              required: ["pattern"]
            }
          }
        ]
      },
      { id: "composer-2.5-sdk" }
    );

    expect(prepared.tools.map((tool) => tool.name)).toEqual(["find"]);
    expect(prepared.prompt.text).not.toContain('"name":"find"');
    expect(prepared.prompt.text).not.toContain("SDK TOOL ROUTING MAP:");

    const toolCalls = toOpenAiToolCalls({
      responseId: "chatcmpl_test",
      tools: prepared.tools,
      toolCalls: [{ name: "glob", arguments: { targetDirectory: "src", globPattern: "**/*.tsx" } }]
    });

    expect(toolCalls[0].function.name).toBe("find");
    expect(JSON.parse(toolCalls[0].function.arguments)).toEqual({ pattern: "**/*.tsx", path: "src" });
  });
  it("keeps direct chat tools on direct tool-call syntax", () => {
    const prepared = prepareChatRequest(
      {
        model: "composer-2.5",
        messages: [{ role: "user", content: "Use the webfetch tool to fetch https://example.com" }],
        tool_choice: { type: "function", function: { name: "webfetch" } },
        tools: [
          {
            type: "function",
            function: {
              name: "webfetch",
              description: "Fetch a URL",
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
      { id: "composer-2.5" }
    );

    expect(prepared.tools.map((tool) => tool.name)).toEqual(["webfetch"]);
    expect(prepared.prompt.text).not.toContain("CLIENT TOOL INVENTORY:");
    expect(prepared.prompt.text).not.toContain("sdk_mcp");
    expect(prepared.prompt.text).toContain("Call the exact provided tool name");
  });
  it("registers single-word non-builtin client tools without synthetic MCP targets", () => {
    const prepared = prepareOpencodeSdkChatRequest(
      {
        model: "composer-2.5-sdk",
        messages: [{ role: "user", content: "Use the webfetch tool to fetch https://example.com" }],
        tool_choice: { type: "function", function: { name: "webfetch" } },
        tools: [
          {
            name: "webfetch",
            description: "Fetch a URL",
            input_schema: {
              type: "object",
              properties: {
                url: { type: "string" },
                format: { type: "string" }
              },
              required: ["url"]
            }
          }
        ]
      },
      { id: "composer-2.5-sdk" }
    );

    expect(prepared.tools.map((tool) => tool.name)).toEqual(["webfetch"]);
    expect(prepared.prompt.text).not.toContain("sdk_mcp");
    expect(prepared.prompt.text).not.toContain("SDK TOOL ROUTING MAP:");
  });
  it("accepts server tool schemas and skips nameless built-in response tools", () => {
    const prepared = prepareResponsesRequest(
      {
        model: "composer-2.5",
        input: "search the repo",
        tools: [
          { type: "web_search_preview" },
          {
            type: "server_tool",
            name: "repo_search",
            description: "Search repository symbols",
            inputSchema: {
              type: "object",
              properties: {
                query: { type: "string" }
              },
              required: ["query"]
            }
          }
        ]
      },
      { id: "composer-2.5" }
    );

    expect(prepared.tools).toEqual([
      {
        name: "repo_search",
        description: "Search repository symbols",
        parameters: {
          type: "object",
          properties: {
            query: { type: "string" }
          },
          required: ["query"]
        }
      }
    ]);
    expect(prepared.prompt.text).not.toContain("LOCAL TOOL INVENTORY:");
    expect(prepared.responseMetadata.tools).toEqual([
      {
        type: "function",
        name: "repo_search",
        description: "Search repository symbols",
        parameters: {
          type: "object",
          properties: {
            query: { type: "string" }
          },
          required: ["query"]
        }
      }
    ]);
  });
  it("supports Codex Code Mode tools from Responses additional_tools items", () => {
    const input = [
      {
        type: "additional_tools",
        role: "developer",
        tools: [
          {
            type: "namespace",
            name: "functions",
            tools: [
              {
                type: "custom",
                name: "exec",
                description: "Run JavaScript with nested tools including tools.shell_command.",
                format: { type: "grammar", syntax: "lark", definition: "start: /[\\s\\S]+/" }
              },
              {
                type: "function",
                name: "wait",
                parameters: {
                  type: "object",
                  properties: { cell_id: { type: "string" } },
                  required: ["cell_id"]
                }
              }
            ]
          },
          {
            type: "namespace",
            name: "collaboration",
            tools: [{ type: "function", name: "spawn_agent", parameters: { type: "object" } }]
          }
        ]
      },
      { role: "user", content: [{ type: "input_text", text: "分析当前项目" }] }
    ];
    const prepared = prepareResponsesRequest({ model: "gpt-5.6-sol", input }, { id: "gpt-5.6-sol" });

    expect(prepared.tools.map((tool) => tool.name)).toEqual(["exec", "wait"]);
    expect(prepared.prompt.mode).toBe("agent");
    expect(prepared.prompt.text).not.toContain("CODEX CODE MODE:");
    expect(prepared.prompt.text).not.toContain("SDK TOOL ROUTING MAP:");
    expect(prepared.prompt.text).not.toContain("DEVELOPER: [empty]");

    const [toolCall] = toOpenAiToolCalls({
      responseId: "resp_code_mode",
      tools: prepared.tools,
      toolCalls: [{
        name: "exec",
        arguments: {
          code: 'const r = await tools.shell_command({"command":"Get-ChildItem -Name"}); text(r);'
        }
      }]
    });
    const response = responseObject({
      id: "resp_code_mode",
      created: 1,
      model: "gpt-5.6-sol",
      text: "",
      toolCalls: [toolCall],
      promptChars: 100
    });

    expect(response.output).toEqual([
      expect.objectContaining({
        type: "custom_tool_call",
        name: "exec",
        call_id: toolCall.id,
        input: 'const r = await tools.shell_command({"command":"Get-ChildItem -Name"}); text(r);'
      })
    ]);
  });
  it("does not infer a Responses tool requirement from quoted names after a custom tool result", () => {
    const prepared = prepareResponsesRequest(
      {
        model: "gpt-5.6-sol",
        input: [
          {
            type: "additional_tools",
            role: "developer",
            tools: [{
              type: "namespace",
              name: "functions",
              tools: [
                { type: "custom", name: "exec", description: "Run JavaScript with nested tools." },
                {
                  type: "function",
                  name: "memory_get",
                  description: "Read a memory entry.",
                  parameters: {
                    type: "object",
                    properties: { path: { type: "string" } },
                    required: ["path"]
                  }
                }
              ]
            }]
          },
          {
            role: "user",
            content: [{
              type: "input_text",
              text: "看看当前项目代码。Conversation context: 上一条消息提到了 memory_get。"
            }]
          },
          {
            type: "custom_tool_call",
            call_id: "call_exec",
            name: "exec",
            input: 'const r = await tools.shell_command({"command":"rg --files"}); text(r);'
          },
          {
            type: "custom_tool_call_output",
            call_id: "call_exec",
            output: [{ type: "input_text", text: "build.gradle.kts\nREADME.md" }]
          }
        ]
      },
      { id: "gpt-5.6-sol" }
    );

    expect(prepared.tools.map((tool) => tool.name)).toEqual(["exec", "memory_get"]);
    expect(prepared.prompt.text).toContain("build.gradle.kts");
    expect(prepared.prompt.text).toContain("memory_get");
    expect(prepared.prompt.text).not.toContain("LOCAL TOOL REQUIRED FOR THE LATEST USER REQUEST:");
    expect(prepared.prompt.text).not.toContain("Emit exactly one");
    expect(prepared.prompt.text).not.toContain("Call the registered client tool memory_get directly");
  });
  it("explains schema-invalid file tool call retries with required client arguments", () => {
    const tools = [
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
    ];

    const hint = toolCallRetryHint({
      tools,
      toolCall: { name: "write", arguments: { path: "src/App.tsx" } }
    });

    expect(hint).toContain("SDK write mapped to client write");
    expect(hint).toContain("Normalized arguments");
    expect(hint).toContain("filePath");
    expect(hint).toContain("content:string");
  });
});
