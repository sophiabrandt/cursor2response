import type { CursorToolCall } from "../types.ts";
import { firstMatchingProperty, normalizeToolArguments, resolveToolSpec, schemaJsonTypes, schemaLooksCompatible, toolArgumentsSatisfySchema, toolParameterSchema } from "./tool-arguments.ts";
import { normalizeSdkToolCall } from "./tool-calls.ts";
import type { OpenAiToolSpec, ToolCallContext } from "./shared.ts";
import { canonicalToolName, isKnownMappedToolName, isRecord, mcpTargetForClientToolName, normalizeToolName } from "./shared.ts";

export function toolCallRetryHint(input: {
  toolCall: CursorToolCall;
  tools?: OpenAiToolSpec[];
  context?: ToolCallContext;
}): string {
  const tools = input.tools ?? [];
  const normalizedToolCall = normalizeSdkToolCall(input.toolCall);
  const args = normalizedToolCall.arguments ?? {};
  const tool = resolveToolSpec(normalizedToolCall.name, args, tools);
  if (!tool) {
    if (!tools.length) return `No client tool inventory was available for SDK ${normalizedToolCall.name}.`;
    return `SDK ${normalizedToolCall.name} did not match any client tool. Available client tools: ${tools.map((item) => item.name).join(", ")}.`;
  }
  const toolArguments = normalizeToolArguments(args, tool, normalizedToolCall.name, 0, input.context);
  if (toolArgumentsSatisfySchema(toolArguments, tool)) {
    return `SDK ${normalizedToolCall.name} maps to client ${tool.name}; retry with complete arguments for that route.`;
  }
  return [
    `SDK ${normalizedToolCall.name} mapped to client ${tool.name}, but normalized arguments do not satisfy the client JSON schema.`,
    `Normalized arguments: ${safeJsonForPrompt(toolArguments)}.`,
    `Required client arguments: ${toolRequiredArgumentSummary(tool)}.`,
    `Client schema properties: ${toolSchemaPropertySummary(tool)}.`
  ].join(" ");
}

export function appendNativeToolChoice(transcript: string[], tools: OpenAiToolSpec[], toolChoice: unknown) {
  if (tools.length === 0) return;
  const selected = toolChoiceFunctionName(toolChoice);
  if (selected) {
    transcript.push("", `TOOL CHOICE: Call the registered client tool ${selected}.`);
    return;
  }
  if (toolChoice === "required") {
    transcript.push("", "TOOL CHOICE: You must call at least one registered client tool.");
  }
}

function appendChatTools(transcript: string[], tools: OpenAiToolSpec[], toolChoice: unknown) {
  if (!tools.length) return;
  transcript.push(
    "",
    "CLIENT TOOL INVENTORY:",
    `Allowed tool names: ${tools.map((tool) => tool.name).join(", ")}`,
    "Use only the exact tool names above. Use the argument names from each tool's JSON schema.",
    "If the task requires creating or changing files, call write/edit/bash. Do not provide a code block and ask the user to save it.",
    "To call one tool, output this exact shape and no explanatory prose:",
    "<|tool_calls_begin|><|tool_call_begin|>",
    "tool_name",
    "<|tool_sep|>argument_name",
    "argument value",
    "<|tool_call_end|><|tool_calls_end|>",
    "Do not call switch_mode; that setup already completed."
  );
  for (const tool of tools) {
    transcript.push(JSON.stringify(toolInventoryRecord(tool, { includeSdkMcp: false })));
  }
  if (isRecord(toolChoice) && toolChoice.type === "function" && isRecord(toolChoice.function) && typeof toolChoice.function.name === "string") {
    transcript.push(directToolChoiceHint(toolChoice.function.name));
  } else if (toolChoice === "required") {
    transcript.push("You must call at least one tool.");
  }
}

function appendResponsesToolInventory(transcript: string[], tools: OpenAiToolSpec[], toolChoice: unknown, context?: ToolCallContext) {
  if (!tools.length) return;
  transcript.push(
    "",
    "LOCAL TOOL INVENTORY:",
    `Client tool targets: ${tools.map((tool) => tool.name).join(", ")}`,
    "These are client execution targets, not the names you should emit.",
    "For local work, emit only SDK tool names from the SDK TOOL ROUTING MAP. The adapter forwards those SDK calls to the matching client tool names and schemas.",
    "Prefer built-in SDK routes for shell/read/write/edit/glob/grep/ls-style client tools. Use SDK mcp for unique client tools and MCP/server tools.",
    "When the user names a specific allowed client tool, use the matching SDK TOOL ROUTING MAP route and do not substitute a different tool.",
    "If you need a local tool, emit the tool call before prose. Do not write progress text such as \"creating the file\" instead of calling a tool."
  );
  if (hasCodeModeExecTool(tools)) {
    transcript.push(
      "CODEX CODE MODE:",
      "The SDK custom tool `exec` is directly callable. Call exec itself.",
      "Pass one JSON argument named `code` containing raw JavaScript.",
      "For project inspection, use code like: const r = await tools.shell_command({\"command\":\"Get-ChildItem -Name\"}); text(r);",
      "The adapter will return this as a Responses custom_tool_call so Codex can execute it locally."
    );
  }
  if (hasCompatibleTool("shell", tools)) {
    transcript.push("A shell client tool is available. For general file creation or overwrite requests, prefer an SDK shell call using mkdir -p and a quoted heredoc.");
  }
  for (const tool of tools) {
    transcript.push(JSON.stringify(toolInventoryRecord(tool, { includeSdkMcp: true })));
  }
  appendSdkRoutingMap(transcript, tools, context);
  const selected = toolChoiceFunctionName(toolChoice);
  if (selected) {
    transcript.push(requestedToolHint(selected));
  } else if (toolChoice === "required") {
    transcript.push("You must call at least one tool.");
  }
}

function appendSdkToolInventory(transcript: string[], tools: OpenAiToolSpec[], toolChoice: unknown, context?: ToolCallContext) {
  if (!tools.length) return;
  transcript.push(
    "",
    "OPENCODE TOOL INVENTORY:",
    `Client tool targets: ${tools.map((tool) => tool.name).join(", ")}`,
    "These are OpenCode execution targets, not the names you should emit.",
    "For local work, emit only SDK tool names from the SDK TOOL ROUTING MAP. The adapter forwards those SDK calls to the matching OpenCode tool names and schemas.",
    "Prefer built-in SDK routes for shell/read/write/edit/glob/grep/ls-style OpenCode tools. Use SDK mcp for unique OpenCode tools and MCP/server tools.",
    "When the user names a specific allowed client tool, use the matching SDK TOOL ROUTING MAP route and do not substitute a different tool.",
    "For general local work, prefer shell/read/write/edit/glob/grep/ls style tool requests when those capabilities are present."
  );
  for (const tool of tools) {
    transcript.push(JSON.stringify(toolInventoryRecord(tool, { includeSdkMcp: true })));
  }
  appendSdkRoutingMap(transcript, tools, context);
  if (isRecord(toolChoice) && toolChoice.type === "function" && isRecord(toolChoice.function) && typeof toolChoice.function.name === "string") {
    transcript.push(requestedToolHint(toolChoice.function.name));
  } else if (toolChoice === "required") {
    transcript.push("You must call at least one tool.");
  }
}

function appendSdkRoutingMap(transcript: string[], tools: OpenAiToolSpec[], context?: ToolCallContext) {
  const routes = sdkRoutingRecords(tools, context);
  if (!routes.length) return;
  transcript.push(
    "SDK TOOL ROUTING MAP:",
    "Use these SDK tool names; the adapter forwards them to the listed client tool and argument shape."
  );
  for (const route of routes) {
    transcript.push(JSON.stringify(route));
  }
}

function sdkRoutingRecords(tools: OpenAiToolSpec[], context?: ToolCallContext): Record<string, unknown>[] {
  const routes: Record<string, unknown>[] = [];
  for (const sample of sdkRoutingSamples()) {
    const tool = resolveToolSpec(sample.name, sample.arguments, tools);
    if (!tool) continue;
    const clientArgs = normalizeToolArguments(sample.arguments, tool, sample.name, 0, context);
    if (!toolArgumentsSatisfySchema(clientArgs, tool)) continue;
    routes.push({
      sdk: sample.name,
      client: tool.name,
      clientArgs
    });
  }
  for (const tool of tools) {
    if (normalizeToolName(tool.name) === "exec") {
      routes.push({
        sdk: "exec",
        client: tool.name,
        clientArgs: {
          code: "raw JavaScript source; call tools.shell_command/read/etc. and pass the result to text(...)"
        }
      });
      continue;
    }
    const target = mcpTargetForClientToolName(tool.name, { includeMapped: false });
    if (!target) continue;
    routes.push({
      sdk: "mcp",
      client: tool.name,
      sdkArgs: {
        providerIdentifier: target.provider,
        toolName: target.toolName,
        args: "match client schema"
      }
    });
  }
  return routes.slice(0, 24);
}

function sdkRoutingSamples(): CursorToolCall[] {
  return [
    { name: "shell", arguments: { command: "<command>", workingDirectory: "/workspace", timeout: 120_000 } },
    { name: "read", arguments: { path: "src/App.tsx", offset: 1, limit: 80 } },
    { name: "write", arguments: { path: "src/App.tsx", fileText: "<file content>" } },
    { name: "edit", arguments: { path: "src/App.tsx", oldString: "<old text>", newString: "<new text>" } },
    { name: "delete", arguments: { path: "src/old.tsx" } },
    { name: "glob", arguments: { targetDirectory: ".", globPattern: "**/*" } },
    { name: "grep", arguments: { pattern: "<pattern>", path: ".", glob: "*" } },
    { name: "ls", arguments: { path: "." } },
    { name: "readLints", arguments: { paths: ["src/App.tsx"] } },
    { name: "semSearch", arguments: { query: "<query>", targetDirectories: ["."] } },
    { name: "todowrite", arguments: { todos: [{ content: "<task>", status: "in_progress", priority: "medium" }] } }
  ];
}

function toolInventoryRecord(tool: OpenAiToolSpec, options: { includeSdkMcp: boolean }): Record<string, unknown> {
  const target = options.includeSdkMcp && normalizeToolName(tool.name) !== "exec"
    ? mcpTargetForClientToolName(tool.name, { includeMapped: false })
    : undefined;
  return {
    name: tool.name,
    ...(tool.description ? { description: tool.description } : {}),
    ...(tool.parameters !== undefined ? { parameters: tool.parameters } : {}),
    ...(target
      ? {
          sdk_mcp: {
            providerIdentifier: target.provider,
            toolName: target.toolName,
            args: "match this tool schema"
          }
        }
      : {})
  };
}

function directToolChoiceHint(toolName: string): string {
  return `Use the ${toolName} tool if you call a tool.`;
}

function requestedToolHint(toolName: string): string {
  if (normalizeToolName(toolName) === "exec") {
    return "Use the SDK custom tool exec directly with a `code` argument containing raw JavaScript.";
  }
  if (canonicalToolName(toolName) === "glob" && normalizeToolName(toolName) !== "glob") {
    return `Use SDK glob now; it will be forwarded to client tool ${toolName} with arguments matching its schema. Do not substitute shell or prose for this explicitly requested client tool.`;
  }
  const canonical = canonicalToolName(toolName);
  if (isKnownMappedToolName(toolName)) {
    return `Use SDK ${canonical} now; it will be forwarded to client tool ${toolName} with arguments matching its schema. Do not substitute a different tool.`;
  }
  const target = mcpTargetForClientToolName(toolName, { includeMapped: false });
  if (target) {
    return `Call the registered client tool ${toolName} directly with arguments matching its schema.`;
  }
  return `Call the registered client tool ${toolName} directly with arguments matching its schema. Do not substitute a different tool.`;
}

function toolChoiceFunctionName(toolChoice: unknown): string | undefined {
  if (!isRecord(toolChoice) || toolChoice.type !== "function") return undefined;
  if (typeof toolChoice.name === "string" && toolChoice.name.trim()) return toolChoice.name.trim();
  if (isRecord(toolChoice.function) && typeof toolChoice.function.name === "string" && toolChoice.function.name.trim()) {
    return toolChoice.function.name.trim();
  }
  return undefined;
}

function hasCompatibleTool(sdkToolName: string, tools: OpenAiToolSpec[]): boolean {
  return tools.some((tool) => schemaLooksCompatible(sdkToolName, tool));
}

function hasCodeModeExecTool(tools: OpenAiToolSpec[]): boolean {
  return tools.some((tool) => normalizeToolName(tool.name) === "exec");
}

function toolRequiredArgumentSummary(tool: OpenAiToolSpec): string {
  const schema = toolParameterSchema(tool);
  if (!schema.required.length) return "none";
  return schema.required.flatMap((property) => {
    const canonicalProperty = schema.properties.find((item) => normalizeToolName(item) === normalizeToolName(property)) ?? property;
    return requiredArgumentSummaryForSchema(canonicalProperty, schema.propertySchemas[canonicalProperty]);
  }).join(", ");
}

function requiredArgumentSummaryForSchema(prefix: string, schema: unknown): string[] {
  if (!isRecord(schema)) return [`${prefix}:unknown`];
  const nestedProperties = isRecord(schema.properties) ? schema.properties : {};
  const nestedNames = Object.keys(nestedProperties);
  const nestedRequired = Array.isArray(schema.required) ? schema.required.filter((item): item is string => typeof item === "string") : [];
  if (nestedNames.length && nestedRequired.length) {
    const normalizedProperties = new Map(nestedNames.map((property) => [normalizeToolName(property), property]));
    return nestedRequired.flatMap((property) => {
      const canonicalProperty = firstMatchingProperty([property], nestedNames, normalizedProperties) ?? property;
      return requiredArgumentSummaryForSchema(`${prefix}.${canonicalProperty}`, nestedProperties[canonicalProperty]);
    });
  }
  if (isRecord(schema.items)) {
    const itemSummaries = requiredArgumentSummaryForSchema(`${prefix}[]`, schema.items);
    if (itemSummaries.some((item) => item !== `${prefix}[]:unknown`)) return itemSummaries;
  }
  return [`${prefix}:${schemaTypeLabel(schema)}`];
}

function toolSchemaPropertySummary(tool: OpenAiToolSpec): string {
  const schema = toolParameterSchema(tool);
  if (!schema.properties.length) return "none";
  return schema.properties.map((property) => `${property}:${schemaTypeLabel(schema.propertySchemas[property])}`).join(", ");
}

function schemaTypeLabel(schema: unknown): string {
  if (!isRecord(schema)) return "unknown";
  const constValue = typeof schema.const === "string" ? `=${schema.const}` : "";
  const enumValues = Array.isArray(schema.enum) ? schema.enum.filter((item): item is string => typeof item === "string") : [];
  if (enumValues.length) return `enum(${enumValues.join("|")})`;
  const types = schemaJsonTypes(schema);
  return `${types.join("|") || "any"}${constValue}`;
}

function safeJsonForPrompt(value: unknown): string {
  try {
    const json = JSON.stringify(value);
    if (!json) return "null";
    return json.length > 700 ? `${json.slice(0, 700)}...` : json;
  } catch {
    return "[unserializable]";
  }
}
