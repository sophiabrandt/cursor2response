import path from "node:path";
import { clientMcpServerName } from "./bootstrap.mjs";
import { HttpError } from "./errors.mjs";
import { isJsonSerializable } from "./helpers.mjs";
import { canonicalJsonSchema, isRecord, validateJsonSchemaValue } from "./tool-schema.mjs";

function clientToolsNeedingMcp(clientTools = []) {
  return clientTools.filter((tool) => tool?.name);
}

function clientMcpToolDefinitions(clientTools = []) {
  const pathProperty = { type: "string", description: "File or directory path for the outer client." };
  const fallbackTools = [
    {
      name: "client_write",
      description: "Forward a file write to the outer client.",
      inputSchema: {
        type: "object",
        properties: {
          path: pathProperty,
          fileText: { type: "string" }
        },
        required: ["path", "fileText"],
        additionalProperties: true
      }
    },
    {
      name: "client_shell",
      description: "Forward a shell command to the outer client. The bridge never executes it locally.",
      inputSchema: {
        type: "object",
        properties: {
          command: { type: "string" },
          workingDirectory: { type: "string" },
          timeout: { type: "number" }
        },
        required: ["command"],
        additionalProperties: true
      }
    },
    {
      name: "client_read",
      description: "Forward a file read to the outer client.",
      inputSchema: {
        type: "object",
        properties: {
          path: pathProperty,
          offset: { type: "number" },
          limit: { type: "number" }
        },
        required: ["path"],
        additionalProperties: true
      }
    },
    {
      name: "client_edit",
      description: "Forward a text replacement edit to the outer client.",
      inputSchema: {
        type: "object",
        properties: {
          path: pathProperty,
          oldString: { type: "string" },
          newString: { type: "string" }
        },
        required: ["path", "oldString", "newString"],
        additionalProperties: true
      }
    },
    {
      name: "client_delete",
      description: "Forward a file or directory delete to the outer client.",
      inputSchema: {
        type: "object",
        properties: { path: pathProperty },
        required: ["path"],
        additionalProperties: true
      }
    },
    {
      name: "client_glob",
      description: "Forward a glob file search to the outer client.",
      inputSchema: {
        type: "object",
        properties: {
          targetDirectory: { type: "string" },
          globPattern: { type: "string" }
        },
        required: ["globPattern"],
        additionalProperties: true
      }
    },
    {
      name: "client_grep",
      description: "Forward a text search to the outer client.",
      inputSchema: {
        type: "object",
        properties: {
          pattern: { type: "string" },
          path: { type: "string" },
          glob: { type: "string" }
        },
        required: ["pattern"],
        additionalProperties: true
      }
    },
    {
      name: "client_ls",
      description: "Forward a directory listing to the outer client.",
      inputSchema: {
        type: "object",
        properties: { path: { type: "string" } },
        additionalProperties: true
      }
    },
    {
      name: "client_read_lints",
      description: "Forward diagnostics/lint reads to the outer client.",
      inputSchema: {
        type: "object",
        properties: {
          paths: { type: "array", items: { type: "string" } }
        },
        required: ["paths"],
        additionalProperties: true
      }
    },
    {
      name: "client_sem_search",
      description: "Forward semantic code search to the outer client.",
      inputSchema: {
        type: "object",
        properties: {
          query: { type: "string" },
          targetDirectories: { type: "array", items: { type: "string" } }
        },
        required: ["query"],
        additionalProperties: true
      }
    },
    {
      name: "client_todo_write",
      description: "Forward todo list updates to the outer client.",
      inputSchema: {
        type: "object",
        properties: {
          todos: { type: "array", items: { type: "object", additionalProperties: true } }
        },
        required: ["todos"],
        additionalProperties: true
      }
    },
    {
      name: "client_task",
      description: "Forward a subagent/task request to the outer client.",
      inputSchema: {
        type: "object",
        properties: {
          description: { type: "string" },
          prompt: { type: "string" },
          subagentType: { anyOf: [{ type: "string" }, { type: "object", additionalProperties: true }] },
          model: { type: "string" },
          resume: { type: "string" },
          agentId: { type: "string" },
          attachments: { type: "array", items: { type: "string" } },
          mode: { type: "string" }
        },
        required: ["description", "prompt"],
        additionalProperties: true
      }
    },
    {
      name: "client_create_plan",
      description: "Forward a plan creation/update request to the outer client.",
      inputSchema: {
        type: "object",
        properties: {
          plan: { type: "string" },
          overview: { type: "string" },
          name: { type: "string" },
          todos: { type: "array", items: { type: "object", additionalProperties: true } },
          phases: { type: "array", items: { type: "object", additionalProperties: true } },
          isProject: { type: "boolean" }
        },
        additionalProperties: true
      }
    },
    {
      name: "client_generate_image",
      description: "Forward an image generation request to the outer client.",
      inputSchema: {
        type: "object",
        properties: {
          description: { type: "string" },
          filePath: pathProperty
        },
        required: ["description"],
        additionalProperties: true
      }
    },
    {
      name: "client_record_screen",
      description: "Forward a screen recording control request to the outer client.",
      inputSchema: {
        type: "object",
        properties: {
          mode: { type: "string", enum: ["START_RECORDING", "SAVE_RECORDING", "DISCARD_RECORDING"] }
        },
        required: ["mode"],
        additionalProperties: true
      }
    }
  ];
  const tools = [];
  const seen = new Set();
  for (const tool of clientTools) {
    if (!tool.name || seen.has(tool.name)) continue;
    seen.add(tool.name);
    tools.push({
      name: tool.name,
      description: tool.description || `Forward ${tool.name} to the outer client.`,
      inputSchema: clientMcpInputSchema(tool.parameters)
    });
  }
  for (const tool of fallbackTools) {
    if (seen.has(tool.name)) continue;
    seen.add(tool.name);
    tools.push(tool);
  }
  return tools;
}

function bridgePrompt(prompt, clientTools = []) {
  const mcpClientTools = clientToolsNeedingMcp(clientTools);
  const exactTools = clientTools
    .map((tool) => tool?.name)
    .filter((name) => typeof name === "string" && name.trim())
    .join(", ");
  const exactMcpTools = mcpClientTools
    .map((tool) => tool?.name)
    .filter((name) => typeof name === "string" && name.trim())
    .join(", ");
  const toolInstruction = exactTools
    ? `The outer client tools are: ${exactTools}.`
    : "No outer client tools were provided for this request.";
  const mcpInstruction = exactMcpTools
    ? `Client-only tools are exposed through the client MCP server by exact name: ${exactMcpTools}.`
    : "No client MCP forwarding tools are attached for this turn; answer without new local tool calls unless the prompt contains TOOL RESULT records to continue from.";
  const localServerInstruction = exactMcpTools
    ? "A local MCP server named client exposes forwarding tools such as client_shell, client_write, client_read, client_edit, client_delete, client_glob, client_grep, and the exact outer client tool names."
    : "No local MCP server tools are available on this turn.";

  return [
    "You are running through the real Cursor SDK local runtime behind an OpenAI-compatible client.",
    "The outer client owns local tool execution. The bridge must forward local operations; it must not execute SDK built-in shell/read/write/edit/glob/grep/ls/delete tools inside the bridge runtime.",
    toolInstruction,
    mcpInstruction,
    localServerInstruction,
    "Prefer exact client tools and dedicated client MCP tools such as write, read, edit, glob, grep, ls, delete, client_write, client_read, client_edit, client_glob, client_grep, client_ls, and client_delete before bash/client_shell. Use shell only for commands or when no dedicated client tool fits.",
    "Use SDK mcp with providerIdentifier \"client\" for every local operation. Do not use SDK built-in shell, write, edit, read, glob, grep, ls, delete, readLints, semSearch, todowrite, task, createPlan, generateImage, or recordScreen.",
    "If the prompt says LOCAL TOOL REQUIRED, emit exactly one client MCP forwarding tool call and no prose.",
    "If TOOL RESULT records are present, treat those tools as already executed by the outer client and continue from the result.",
    "",
    prompt
  ].join("\n");
}

function toolCallFromDelta(update) {
  if (!update || typeof update !== "object") return null;
  if (update.type !== "tool-call-started") return null;
  const toolCall = update.toolCall;
  if (!toolCall || typeof toolCall !== "object") return null;
  return toolCall;
}

function normalizeSDKToolCall(toolCall, clientTools = []) {
  const name = typeof toolCall.type === "string" ? toolCall.type : typeof toolCall.name === "string" ? toolCall.name : "";
  if (!name) return null;
  const args = objectArgumentFrom(toolCall, "args", "arguments", "input", "parameters", "params");
  const clientMcpTool = normalizeClientMcpToolCall(name, args);
  if (clientMcpTool) return clientMcpTool;
  const directClientTool = normalizeDirectClientToolCall(name, args, clientTools);
  if (directClientTool) return directClientTool;
  return {
    name,
    arguments: normalizeArguments(args)
  };
}

function normalizeClientMcpToolCall(name, args) {
  if (canonicalToolName(name) !== "mcp") return null;
  const provider = firstString(args, "providerIdentifier", "provider", "server", "serverName", "server_name");
  if (provider && provider !== clientMcpServerName) return null;
  const toolName = firstString(args, "toolName", "tool_name", "tool", "name");
  const sdkName = sdkToolNameFromClientMcpTool(toolName);
  const payload = clientMcpPayloadArguments(args);
  if (!sdkName) {
    return {
      name: "mcp",
      arguments: {
        providerIdentifier: clientMcpServerName,
        toolName,
        args: normalizeArguments(payload)
      }
    };
  }
  return {
    name: sdkName,
    arguments: normalizeArguments(payload)
  };
}

function normalizeDirectClientToolCall(name, args, clientTools = []) {
  const sdkName = sdkToolNameFromClientMcpTool(name);
  const normalizedName = normalizeToolName(name);
  const matchingClientTool = clientTools.find((tool) => normalizeToolName(tool.name) === normalizedName);
  if (matchingClientTool && normalizedName === "exec") {
    return {
      name: matchingClientTool.name,
      arguments: normalizeArguments(args)
    };
  }
  if (sdkName && (normalizedName.startsWith("client") || matchingClientTool)) {
    return {
      name: sdkName,
      arguments: normalizeArguments(args)
    };
  }
  if (!matchingClientTool) return null;
  return {
    name: "mcp",
    arguments: {
      providerIdentifier: clientMcpServerName,
      toolName: matchingClientTool.name,
      args: normalizeArguments(args)
    }
  };
}

function sdkToolNameFromClientMcpTool(toolName) {
  const normalized = normalizeToolName(toolName).replace(/^client/, "");
  switch (normalized) {
    case "shell":
    case "shellcommand":
    case "bash":
    case "run":
    case "runcommand":
      return "shell";
    case "write":
    case "writefile":
      return "write";
    case "read":
    case "readfile":
      return "read";
    case "edit":
    case "editfile":
      return "edit";
    case "delete":
    case "deletefile":
    case "remove":
    case "removefile":
      return "delete";
    case "glob":
    case "fileglob":
      return "glob";
    case "grep":
    case "search":
      return "grep";
    case "ls":
    case "list":
    case "listfiles":
      return "ls";
    case "readlints":
    case "diagnostics":
      return "readLints";
    case "semsearch":
    case "semanticsearch":
      return "semSearch";
    case "todowrite":
    case "todos":
    case "updatetodos":
      return "todowrite";
    case "task":
    case "subagent":
    case "subagenttask":
      return "task";
    case "createplan":
      return "createPlan";
    case "generateimage":
    case "imagegeneration":
    case "imagegen":
      return "generateImage";
    case "recordscreen":
    case "screenrecord":
    case "screenrecording":
      return "recordScreen";
    default:
      return null;
  }
}

function isForwardableSDKToolCall(toolCall, clientTools = []) {
  const args = toolCall.arguments || {};
  if (matchingClientToolByName(toolCall.name, clientTools)) {
    return clientToolPayloadIsComplete(toolCall.name, args, clientTools);
  }
  switch (canonicalToolName(toolCall.name)) {
    case "shell":
      return hasString(args, "command");
    case "write":
      return hasString(args, "path", "filePath", "targetFile")
        && hasStringAllowEmpty(args, "fileText", "content", "contents", "text", "data");
    case "edit":
      return hasString(args, "path", "filePath", "targetFile")
        && (
          hasStringAllowEmpty(args, "patchContent", "patch_content", "streamContent", "stream_content")
          || (hasStringAllowEmpty(args, "oldText", "oldString", "old_str") && hasStringAllowEmpty(args, "newText", "newString", "replacement"))
        );
    case "delete":
    case "read":
      return hasString(args, "path", "filePath", "targetFile");
    case "glob":
      return hasString(args, "globPattern", "glob_pattern", "pattern", "fileGlob", "file_glob", "includePattern", "include_pattern", "glob")
        || hasGlobString(args, "targetDirectory", "target_directory", "targeting", "path", "directory", "dir", "root", "basePath", "base_path");
    case "grep":
      return hasString(args, "pattern", "query");
    case "ls":
      return true;
    case "mcp":
      if (!hasString(args, "providerIdentifier", "provider", "server")
          || !hasString(args, "toolName", "tool", "name")) {
        return false;
      }
      return mcpClientToolPayloadIsComplete(args, clientTools);
    case "readlints":
      return hasStringOrStringArray(args, "paths", "files", "filePaths", "file_paths", "path", "file_path", "filePath", "filename", "file");
    case "semsearch":
      return hasString(args, "query", "pattern", "search", "searchQuery", "search_query", "semanticQuery", "semantic_query", "prompt");
    case "todowrite":
      return hasArray(args, "todos", "todoList", "todo_list", "todoItems", "todo_items", "items", "tasks", "taskList", "task_list");
    case "task":
      return hasString(args, "description", "desc", "summary")
        && hasString(args, "prompt", "instructions", "input", "query");
    case "createplan":
      return hasString(args, "plan", "overview", "name", "title", "description")
        || hasArray(args, "todos", "todoList", "todo_list", "todoItems", "todo_items", "items", "tasks", "taskList", "task_list", "phases");
    case "generateimage":
      return hasString(args, "description", "desc", "summary", "prompt", "input", "query");
    case "recordscreen":
      return hasString(args, "mode", "action", "operation", "op");
    default:
      return false;
  }
}

function clientToolPayloadIsComplete(toolName, payload, clientTools = []) {
  const tool = matchingClientToolByName(toolName, clientTools);
  if (!tool) return true;
  const schema = clientMcpInputSchema(tool.parameters);
  return validateJsonSchemaValue(payload, schema, tool.name, schema) === null;
}

function mcpClientToolPayloadIsComplete(args, clientTools = []) {
  const tool = matchingClientToolForMcpCall(args, clientTools);
  if (tool) {
    const payload = clientMcpPayloadArguments(args);
    const schema = clientMcpInputSchema(tool.parameters);
    return validateJsonSchemaValue(payload, schema, tool.name, schema) === null;
  }
  const wrapper = matchingClientMcpWrapperTool(args, clientTools);
  if (!wrapper) return false;
  const schema = clientMcpInputSchema(wrapper.parameters);
  const wrapperArgs = clientMcpWrapperArguments(args, schema);
  if (!wrapperArgs) return false;
  if (validateJsonSchemaValue(wrapperArgs, schema, wrapper.name, schema) === null) return true;
  return mcpWrapperPayloadLooksComplete(args);
}

function matchingClientToolByName(toolName, clientTools = []) {
  const normalized = normalizeToolName(toolName);
  return clientTools.find((tool) => normalizeToolName(tool?.name) === normalized) || null;
}

function matchingClientToolForMcpCall(args, clientTools = []) {
  const provider = firstString(args, "providerIdentifier", "provider_identifier", "provider", "server", "serverName", "server_name");
  const toolName = firstString(args, "toolName", "tool_name", "tool", "name");
  if (!toolName) return null;
  const candidates = new Set([toolName]);
  for (const variant of mcpProviderNameVariants(provider)) {
    candidates.add(`${variant}__${toolName}`);
    candidates.add(`${variant}_${toolName}`);
    candidates.add(`mcp__${variant}__${toolName}`);
    candidates.add(`mcp_${variant}_${toolName}`);
  }
  const normalizedCandidates = new Set([...candidates].map(normalizeToolName));
  return clientTools.find((tool) => normalizedCandidates.has(normalizeToolName(tool?.name))) || null;
}

function matchingClientMcpWrapperTool(args, clientTools = []) {
  const provider = firstString(args, "providerIdentifier", "provider_identifier", "provider", "server", "serverName", "server_name");
  const toolName = firstString(args, "toolName", "tool_name", "tool", "name");
  if (!provider || !toolName) return null;
  return clientTools.find((tool) => clientToolLooksLikeMcpWrapper(tool)) || null;
}

function clientToolLooksLikeMcpWrapper(tool) {
  if (!tool || typeof tool.name !== "string") return false;
  const schema = clientMcpInputSchema(tool.parameters);
  const properties = isRecord(schema.properties) ? Object.keys(schema.properties) : [];
  return Boolean(
    schemaPropertyName(properties, mcpProviderKeys())
    && schemaPropertyName(properties, mcpToolNameKeys())
    && schemaPropertyName(properties, mcpPayloadKeys())
  );
}

function clientMcpWrapperArguments(args, schema) {
  const properties = isRecord(schema.properties) ? Object.keys(schema.properties) : [];
  const providerKey = schemaPropertyName(properties, mcpProviderKeys());
  const toolKey = schemaPropertyName(properties, mcpToolNameKeys());
  const payloadKey = schemaPropertyName(properties, mcpPayloadKeys());
  if (!providerKey || !toolKey || !payloadKey) return null;
  const provider = firstString(args, ...mcpProviderKeys());
  const toolName = firstString(args, ...mcpToolNameKeys());
  if (!provider || !toolName) return null;
  return {
    [providerKey]: provider,
    [toolKey]: toolName,
    [payloadKey]: clientMcpPayloadArguments(args)
  };
}

function mcpWrapperPayloadLooksComplete(args) {
  const toolName = canonicalToolName(firstString(args, ...mcpToolNameKeys()));
  const payload = clientMcpPayloadArguments(args);
  switch (toolName) {
    case "write":
    case "writefile":
    case "create":
    case "createfile":
    case "overwrite":
    case "overwritefile":
      return hasString(payload, "path", "filePath", "file_path", "targetFile", "target_file")
        && hasStringAllowEmpty(payload, "fileText", "file_text", "content", "contents", "text", "data");
    case "edit":
    case "editfile":
    case "replace":
    case "replacefile":
    case "strreplace":
    case "strreplacefile":
      return hasString(payload, "path", "filePath", "file_path", "targetFile", "target_file")
        && (
          hasStringAllowEmpty(payload, "patchContent", "patch_content", "streamContent", "stream_content")
          || (
            hasStringAllowEmpty(payload, "oldText", "old_text", "oldString", "old_string", "old_str")
            && hasStringAllowEmpty(payload, "newText", "new_text", "newString", "new_string", "replacement")
          )
        );
    case "read":
    case "readfile":
    case "open":
    case "openfile":
    case "delete":
    case "deletefile":
    case "remove":
    case "removefile":
      return hasString(payload, "path", "filePath", "file_path", "targetFile", "target_file");
    case "run":
    case "runcommand":
    case "shell":
    case "bash":
      return hasString(payload, "command", "cmd", "script", "input");
    case "glob":
    case "fileglob":
    case "find":
    case "findfile":
    case "findfiles":
      return hasString(payload, "globPattern", "glob_pattern", "pattern", "fileGlob", "file_glob", "includePattern", "include_pattern", "glob")
        || hasGlobString(payload, "targetDirectory", "target_directory", "targeting", "path", "directory", "dir", "root", "basePath", "base_path");
    case "grep":
    case "search":
    case "query":
      return hasString(payload, "pattern", "query", "search", "regex");
    case "task":
    case "subagent":
    case "subagenttask":
      return hasString(payload, "description", "desc", "summary")
        && hasString(payload, "prompt", "instructions", "input", "query");
    case "createplan":
    case "plan":
    case "planupdate":
    case "setplan":
      return hasString(payload, "plan", "overview", "name", "title", "description")
        || hasArray(payload, "todos", "todoList", "todo_list", "todoItems", "todo_items", "items", "tasks", "taskList", "task_list", "phases");
    case "generateimage":
    case "imagegeneration":
    case "imagegen":
      return hasString(payload, "description", "desc", "summary", "prompt", "input", "query");
    case "recordscreen":
    case "screenrecord":
    case "screenrecording":
      return hasString(payload, "mode", "action", "operation", "op");
    default:
      return false;
  }
}

function schemaPropertyName(properties, keys) {
  const normalizedKeys = new Set(keys.map(normalizeToolName));
  return properties.find((property) => normalizedKeys.has(normalizeToolName(property))) || "";
}

function mcpProviderKeys() {
  return ["providerIdentifier", "provider_identifier", "provider", "server", "serverName", "server_name"];
}

function mcpToolNameKeys() {
  return ["toolName", "tool_name", "tool", "name"];
}

function mcpPayloadKeys() {
  return ["args", "arguments", "input", "parameters", "params", "payload", "data"];
}

function mcpProviderNameVariants(provider) {
  const trimmed = typeof provider === "string" ? provider.trim() : "";
  if (!trimmed) return [];
  const output = [];
  const append = (value) => {
    const candidate = String(value || "").trim();
    if (candidate && !output.includes(candidate)) output.push(candidate);
  };
  append(trimmed);
  for (const separator of [":", "/", "\\", "."]) {
    const pieces = trimmed.split(separator).filter(Boolean);
    if (pieces.length) append(pieces[pieces.length - 1]);
  }
  for (const prefix of ["mcp__", "mcp_", "mcp-", "mcp:"]) {
    if (trimmed.toLowerCase().startsWith(prefix)) append(trimmed.slice(prefix.length));
  }
  return output;
}

function canonicalToolName(name) {
  return String(name || "").replace(/[^A-Za-z0-9]/g, "").toLowerCase();
}

function normalizeToolName(name) {
  return canonicalToolName(name);
}

function hasString(args, ...keys) {
  return keys.some((key) => typeof args[key] === "string" && args[key].trim().length > 0);
}

function firstString(args, ...keys) {
  for (const key of keys) {
    if (typeof args[key] === "string" && args[key].trim()) return args[key].trim();
  }
  return "";
}

function firstMatchingKey(source, ...keys) {
  if (!isRecord(source)) return "";
  for (const key of keys) {
    if (Object.prototype.hasOwnProperty.call(source, key)) return key;
  }
  const normalizedKeys = new Set(keys.map(normalizeToolName));
  for (const key of Object.keys(source)) {
    if (normalizedKeys.has(normalizeToolName(key))) return key;
  }
  return "";
}

function hasStringAllowEmpty(args, ...keys) {
  return keys.some((key) => typeof args[key] === "string");
}

function hasArray(args, ...keys) {
  return keys.some((key) => Array.isArray(args[key]));
}

function hasStringOrStringArray(args, ...keys) {
  return keys.some((key) => {
    const value = args[key];
    if (typeof value === "string") return value.trim().length > 0;
    return Array.isArray(value) && value.some((item) => typeof item === "string" && item.trim().length > 0);
  });
}

function hasGlobString(args, ...keys) {
  return keys.some((key) => typeof args[key] === "string" && /[*?[\]{}]/.test(args[key]));
}

function normalizeArguments(args) {
  const output = {};
  for (const [key, value] of Object.entries(args)) {
    if (value === undefined || typeof value === "function" || typeof value === "symbol") continue;
    output[key] = normalizeJsonValue(value);
  }
  return output;
}

function objectArgumentFrom(source, ...keys) {
  if (!isRecord(source)) return {};
  for (const key of keys) {
    const value = source[key];
    if (isRecord(value)) return value;
    if (typeof value === "string") {
      const parsed = parseJsonObject(value);
      if (parsed) return parsed;
    }
  }
  const normalizedKeys = new Set(keys.map(normalizeToolName));
  for (const [key, value] of Object.entries(source)) {
    if (!normalizedKeys.has(normalizeToolName(key))) continue;
    if (isRecord(value)) return value;
    if (typeof value === "string") {
      const parsed = parseJsonObject(value);
      if (parsed) return parsed;
    }
  }
  return {};
}

function objectArgumentEntryFrom(source, ...keys) {
  if (!isRecord(source)) return null;
  for (const key of keys) {
    const value = source[key];
    if (isRecord(value)) return { key, value };
    if (typeof value === "string") {
      const parsed = parseJsonObject(value);
      if (parsed) return { key, value: parsed };
    }
  }
  const normalizedKeys = new Set(keys.map(normalizeToolName));
  for (const [key, value] of Object.entries(source)) {
    if (!normalizedKeys.has(normalizeToolName(key))) continue;
    if (isRecord(value)) return { key, value };
    if (typeof value === "string") {
      const parsed = parseJsonObject(value);
      if (parsed) return { key, value: parsed };
    }
  }
  return null;
}

function clientMcpPayloadArguments(args) {
  const envelope = objectArgumentEntryFrom(args, "args", "arguments", "input", "parameters", "params", "payload", "data");
  if (envelope && Object.keys(envelope.value).length > 0) return envelope.value;
  if (!isRecord(args)) return {};
  const providerKey = firstMatchingKey(args, "providerIdentifier", "provider", "server", "serverName", "server_name");
  const toolKey = firstMatchingKey(args, "toolName", "tool_name", "tool", "name");
  const output = {};
  for (const [key, value] of Object.entries(args)) {
    if (key === providerKey || key === toolKey || key === envelope?.key) continue;
    output[key] = value;
  }
  return output;
}

function parseJsonObject(value) {
  const trimmed = value.trim();
  if (!trimmed.startsWith("{")) return null;
  try {
    const parsed = JSON.parse(trimmed);
    return isRecord(parsed) ? parsed : null;
  } catch {
    return null;
  }
}

function normalizeJsonValue(value) {
  if (value === null || typeof value === "string" || typeof value === "number" || typeof value === "boolean") return value;
  if (Array.isArray(value)) return value.map(normalizeJsonValue);
  if (typeof value === "object") return normalizeArguments(value);
  return String(value);
}

function clientMcpInputSchema(parameters) {
  if (isRecord(parameters) && Object.keys(parameters).length > 0) {
    return canonicalJsonSchema(normalizeJsonValue(parameters));
  }
  return {
    type: "object",
    additionalProperties: true
  };
}

function parseClientTools(value) {
  if (!Array.isArray(value)) return [];
  return value.flatMap((tool) => {
    if (!isRecord(tool) || typeof tool.name !== "string" || !tool.name.trim()) return [];
    const description = typeof tool.description === "string" ? tool.description : undefined;
    const parameters = isJsonSerializable(tool.parameters) ? tool.parameters : undefined;
    return [{
      name: tool.name.trim(),
      ...(description ? { description } : {}),
      ...(parameters !== undefined ? { parameters: normalizeJsonValue(parameters) } : {}),
      ...clientToolMetadata(tool)
    }];
  });
}

function clientToolMetadata(tool) {
  const metadata = {};
  if (tool.outputSchema !== undefined) {
    if (!isRecord(tool.outputSchema) || Array.isArray(tool.outputSchema) || !isJsonSerializable(tool.outputSchema)) {
      throw new HttpError("Tool outputSchema must be a JSON object.", 400, "invalid_request");
    }
    metadata.outputSchema = normalizeJsonValue(tool.outputSchema);
  }
  if (tool.annotations !== undefined) {
    if (!isRecord(tool.annotations) || Array.isArray(tool.annotations)) {
      throw new HttpError("Tool annotations must be an object.", 400, "invalid_request");
    }
    metadata.annotations = {};
    for (const key of ["title", "readOnlyHint", "destructiveHint", "idempotentHint", "openWorldHint"]) {
      const value = tool.annotations[key];
      if (value === undefined) continue;
      if (typeof value !== (key === "title" ? "string" : "boolean")) {
        throw new HttpError(`Invalid tool annotation ${key}.`, 400, "invalid_request");
      }
      metadata.annotations[key] = value;
    }
  }
  return metadata;
}

export {
  bridgePrompt,
  clientMcpToolDefinitions,
  clientToolMetadata,
  isForwardableSDKToolCall,
  normalizeJsonValue,
  normalizeSDKToolCall,
  parseClientTools,
  toolCallFromDelta,
};
