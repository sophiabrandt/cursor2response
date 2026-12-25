import readline from "node:readline";
import { clientMcpToolDefinitions } from "./client-tools.mjs";
import { isBenignPipeError } from "./errors.mjs";
import { activeClientToolCaptures } from "./state.mjs";
import { canonicalJsonSchema, decodeJsonPointerSegment, isRecord, jsonPointerTarget, jsonValueMatchesType, jsonValuesEqual, patternPropertySchemasForKey, schemaAllowsNull, schemaEvaluatesObjectProperty, schemaHasStructuralKeyword, schemaReferenceTarget, schemaTypes, sortJson, stableJson, validateClientMcpToolCall, validateJsonSchemaValue, validateNumberConstraints, validateStringConstraints } from "./tool-schema.mjs";

function registerActiveClientToolCapture(cacheKey, handler) {
  if (!activeClientToolCaptures.has(cacheKey)) {
    activeClientToolCaptures.set(cacheKey, new Set());
  }
  const handlers = activeClientToolCaptures.get(cacheKey);
  handlers.add(handler);
  return () => {
    handlers.delete(handler);
    if (handlers.size === 0) activeClientToolCaptures.delete(cacheKey);
  };
}

async function captureActiveClientToolCall(cacheKey, toolCall) {
  const handlers = activeClientToolCaptures.get(cacheKey);
  if (!handlers || handlers.size === 0) return false;
  for (const handler of [...handlers]) {
    if (await handler(toolCall)) return true;
  }
  return false;
}

async function runClientForwardingMcpServerFromEnvironment() {
  await runClientForwardingMcpServer({
    tools: parseClientMcpToolsJSON(process.env.CURSOR_SDK_BRIDGE_CLIENT_TOOLS_JSON),
    callbackUrl: process.env.CURSOR_SDK_BRIDGE_CALLBACK_URL || "",
    callbackToken: process.env.CURSOR_SDK_BRIDGE_CALLBACK_TOKEN || "",
    callbackCacheKey: process.env.CURSOR_SDK_BRIDGE_AGENT_CACHE_KEY || ""
  });
}

function parseClientMcpToolsJSON(value) {
  if (typeof value !== "string" || !value.trim()) return clientMcpToolDefinitions([]);
  try {
    const parsed = JSON.parse(value);
    return Array.isArray(parsed) ? parsed : clientMcpToolDefinitions([]);
  } catch {
    return clientMcpToolDefinitions([]);
  }
}

async function runClientForwardingMcpServer({
  tools,
  callbackUrl,
  callbackToken,
  callbackCacheKey,
  input = process.stdin,
  output = process.stdout
}) {
  const rl = readline.createInterface({ input });
  let outputClosed = false;
  const writeOutput = (payload) => {
    if (outputClosed) return false;
    try {
      return output.write(payload);
    } catch (error) {
      if (!isBenignPipeError(error)) throw error;
      outputClosed = true;
      return false;
    }
  };
  output.on?.("error", (error) => {
    outputClosed = true;
    if (!isBenignPipeError(error)) process.exitCode = 1;
  });
  const send = (id, result) => {
    if (id === undefined || id === null) return;
    writeOutput(`${JSON.stringify({ jsonrpc: "2.0", id, result })}\n`);
  };
  const sendError = (id, message) => {
    if (id === undefined || id === null) return;
    writeOutput(`${JSON.stringify({ jsonrpc: "2.0", id, error: { code: -32000, message } })}\n`);
  };
  const pending = new Set();

  const handleLine = async (line) => {
    if (!line.trim()) return;
    let message;
    try {
      message = JSON.parse(line);
    } catch {
      return;
    }
    if (!message.id && String(message.method || "").startsWith("notifications/")) return;
    if (message.method === "initialize") {
      send(message.id, {
        protocolVersion: "2024-11-05",
        capabilities: { tools: {} },
        serverInfo: { name: "cursor2response-client-tools", version: "0.1.0" }
      });
      return;
    }
    if (message.method === "tools/list") {
      send(message.id, { tools });
      return;
    }
    if (message.method === "tools/call") {
      const params = message.params || {};
      const toolName = params.name || params.toolName;
      const toolInput = params.arguments || params.input || {};
      const validationError = validateClientMcpToolCall(tools, toolName, toolInput);
      if (validationError) {
        sendError(message.id, validationError);
        return;
      }
      const accepted = await notifyParentToolCall({ callbackUrl, callbackToken, callbackCacheKey, toolName, input: toolInput });
      if (!accepted) {
        sendError(message.id, "Outer client callback unavailable for forwarded tool call.");
        return;
      }
      send(message.id, {
        content: [{ type: "text", text: "FORWARDED_TO_OUTER_CLIENT" }],
        isError: false
      });
      return;
    }
    sendError(message.id, `Unsupported MCP method: ${message.method}`);
  };

  await new Promise((resolve) => {
    rl.on("line", (line) => {
      const task = handleLine(line)
        .catch((error) => {
          if (!isBenignPipeError(error)) process.exitCode = 1;
        })
        .finally(() => {
          pending.delete(task);
        });
      pending.add(task);
    });
    rl.on("close", async () => {
      await Promise.allSettled([...pending]);
      resolve();
    });
  });
}

async function notifyParentToolCall({ callbackUrl, callbackToken, callbackCacheKey, toolName, input }) {
  if (!callbackUrl || !callbackCacheKey) return true;
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 1500);
  try {
    const headers = { "Content-Type": "application/json" };
    if (callbackToken) headers.Authorization = `Bearer ${callbackToken}`;
    const response = await fetch(callbackUrl, {
      method: "POST",
      headers,
      body: JSON.stringify({
        cacheKey: callbackCacheKey,
        toolName,
        arguments: input && typeof input === "object" && !Array.isArray(input) ? input : {}
      }),
      signal: controller.signal
    });
    if (!response.ok) return false;
    const body = await response.json().catch(() => ({}));
    return body && body.accepted === true;
  } catch {
    return false;
  } finally {
    clearTimeout(timer);
  }
}

function clientForwardingMcpServerSource(clientTools = []) {
  const tools = JSON.stringify(clientMcpToolDefinitions(clientTools));
  return `
const readline = require("node:readline");
const tools = ${tools};
const callbackUrl = process.env.CURSOR_SDK_BRIDGE_CALLBACK_URL || "";
const callbackToken = process.env.CURSOR_SDK_BRIDGE_CALLBACK_TOKEN || "";
const callbackCacheKey = process.env.CURSOR_SDK_BRIDGE_AGENT_CACHE_KEY || "";
const validateClientMcpToolCall = ${validateClientMcpToolCall.toString()};
const validateJsonSchemaValue = ${validateJsonSchemaValue.toString()};
const canonicalJsonSchema = ${canonicalJsonSchema.toString()};
const schemaHasStructuralKeyword = ${schemaHasStructuralKeyword.toString()};
const schemaReferenceTarget = ${schemaReferenceTarget.toString()};
const jsonPointerTarget = ${jsonPointerTarget.toString()};
const decodeJsonPointerSegment = ${decodeJsonPointerSegment.toString()};
const schemaTypes = ${schemaTypes.toString()};
const schemaAllowsNull = ${schemaAllowsNull.toString()};
const validateStringConstraints = ${validateStringConstraints.toString()};
const validateNumberConstraints = ${validateNumberConstraints.toString()};
const patternPropertySchemasForKey = ${patternPropertySchemasForKey.toString()};
const schemaEvaluatesObjectProperty = ${schemaEvaluatesObjectProperty.toString()};
const jsonValueMatchesType = ${jsonValueMatchesType.toString()};
const jsonValuesEqual = ${jsonValuesEqual.toString()};
const isRecord = ${isRecord.toString()};
const stableJson = ${stableJson.toString()};
const sortJson = ${sortJson.toString()};
const rl = readline.createInterface({ input: process.stdin });
let stdoutClosed = false;
function isBenignPipeError(error) {
  return error?.code === "EPIPE" || error?.code === "ERR_STREAM_DESTROYED";
}
function writeStdout(payload) {
  if (stdoutClosed) return false;
  try {
    return process.stdout.write(payload);
  } catch (error) {
    if (!isBenignPipeError(error)) throw error;
    stdoutClosed = true;
    return false;
  }
}
process.stdout.on("error", (error) => {
  stdoutClosed = true;
  if (isBenignPipeError(error)) process.exit(0);
  process.exitCode = 1;
});
function send(id, result) {
  if (id === undefined || id === null) return;
  writeStdout(JSON.stringify({ jsonrpc: "2.0", id, result }) + "\\n");
}
function sendError(id, message) {
  if (id === undefined || id === null) return;
  writeStdout(JSON.stringify({ jsonrpc: "2.0", id, error: { code: -32000, message } }) + "\\n");
}
async function notifyParentToolCall(toolName, input) {
  if (!callbackUrl || !callbackCacheKey) return true;
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 1500);
  try {
    const headers = { "Content-Type": "application/json" };
    if (callbackToken) headers.Authorization = "Bearer " + callbackToken;
    const response = await fetch(callbackUrl, {
      method: "POST",
      headers,
      body: JSON.stringify({
        cacheKey: callbackCacheKey,
        toolName,
        arguments: input && typeof input === "object" && !Array.isArray(input) ? input : {}
      }),
      signal: controller.signal
    });
    if (!response.ok) return false;
    const body = await response.json().catch(() => ({}));
    return body && body.accepted === true;
  } catch {
    return false;
  } finally {
    clearTimeout(timer);
  }
}
rl.on("line", async (line) => {
  if (!line.trim()) return;
  let message;
  try {
    message = JSON.parse(line);
  } catch {
    return;
  }
  if (!message.id && String(message.method || "").startsWith("notifications/")) return;
  if (message.method === "initialize") {
    send(message.id, {
      protocolVersion: "2024-11-05",
      capabilities: { tools: {} },
      serverInfo: { name: "cursor2response-client-tools", version: "0.1.0" }
    });
  } else if (message.method === "tools/list") {
    send(message.id, { tools });
  } else if (message.method === "tools/call") {
    const params = message.params || {};
    const toolName = params.name || params.toolName;
    const input = params.arguments || params.input || {};
    const validationError = validateClientMcpToolCall(tools, toolName, input);
    if (validationError) {
      sendError(message.id, validationError);
      return;
    }
    const accepted = await notifyParentToolCall(toolName, input);
    if (!accepted) {
      sendError(message.id, "Outer client callback unavailable for forwarded tool call.");
      return;
    }
    send(message.id, {
      content: [{ type: "text", text: "FORWARDED_TO_OUTER_CLIENT" }],
      isError: false
    });
  } else {
    sendError(message.id, "Unsupported MCP method: " + message.method);
  }
});
`;
}

export {
  captureActiveClientToolCall,
  clientForwardingMcpServerSource,
  runClientForwardingMcpServerFromEnvironment,
};
