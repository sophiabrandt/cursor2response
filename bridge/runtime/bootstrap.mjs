import crypto from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import { registerHooks } from "node:module";
import { homedir } from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { CURSOR_SDK_SUMMARY_HOOK_MARKER, createCursorSdkSummaryHooks, resolveCursorSdkLoadContract } from "../cursor-sdk-summary-loader.mjs";

const scriptDir = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(scriptDir, "..", "..");
const cursorSdkLoadContract = resolveCursorSdkLoadContract();
registerHooks(createCursorSdkSummaryHooks(cursorSdkLoadContract));
const { Agent, Cursor } = await import(cursorSdkLoadContract.entryUrl);
const cursorSdkSummaryHookMarker = globalThis[Symbol.for(CURSOR_SDK_SUMMARY_HOOK_MARKER)];
if (
  cursorSdkSummaryHookMarker?.version !== cursorSdkLoadContract.packageVersion
  || cursorSdkSummaryHookMarker?.url !== cursorSdkLoadContract.entryUrl
) {
  throw new Error("Cursor SDK summary hook did not transform the loaded SDK entry.");
}
delete globalThis[Symbol.for(CURSOR_SDK_SUMMARY_HOOK_MARKER)];

loadEnvFile(path.join(repoRoot, ".env"));
loadEnvFile(path.join(process.cwd(), ".env"));
configureCursorSdkNetwork(Cursor, process.env);

const host = process.env.CURSOR_SDK_BRIDGE_HOST || "127.0.0.1";
const port = parseInteger(process.env.CURSOR_SDK_BRIDGE_PORT, 8792);
const bridgeToken = process.env.CURSOR_SDK_BRIDGE_TOKEN || "";
const maxJsonBytes = parseInteger(process.env.CURSOR_SDK_BRIDGE_MAX_JSON_BYTES, 1024 * 1024);
const maxAgents = parseInteger(process.env.CURSOR_SDK_BRIDGE_MAX_AGENTS, 128);
const runIdleTimeoutMs = parseInteger(process.env.CURSOR_SDK_BRIDGE_RUN_TIMEOUT_MS, 180 * 1000);
const runMaxTimeoutMs = parseInteger(process.env.CURSOR_SDK_BRIDGE_RUN_MAX_TIMEOUT_MS, 300 * 1000);
const toolBatchDiscoveryMs = parseInteger(process.env.CURSOR_SDK_BRIDGE_TOOL_BATCH_DISCOVERY_MS, 10);
const toolBatchGraceMs = parseInteger(process.env.CURSOR_SDK_BRIDGE_TOOL_BATCH_GRACE_MS, 10);
const toolCallUsageSettleTimeoutMs = parseInteger(process.env.CURSOR_SDK_BRIDGE_TOOL_USAGE_SETTLE_TIMEOUT_MS, 2 * 1000);
const maxRunRetries = parseInteger(process.env.CURSOR_SDK_BRIDGE_MAX_RUN_RETRIES, 3);
const retryBaseDelayMs = parseInteger(process.env.CURSOR_SDK_BRIDGE_RETRY_BASE_DELAY_MS, 500);
const pendingLeaseMs = parseInteger(process.env.CURSOR_SDK_BRIDGE_PENDING_LEASE_MS, 65 * 60 * 1000);
const runCleanupTimeoutMs = parseInteger(process.env.CURSOR_SDK_BRIDGE_RUN_CLEANUP_TIMEOUT_MS, 5 * 1000);
const traceMaxTextChars = parseInteger(process.env.CURSOR_SDK_TRACE_MAX_TEXT_CHARS, 6 * 1024);
const traceChunkMaxChars = parseInteger(process.env.CURSOR_SDK_TRACE_CHUNK_MAX_CHARS, 6 * 1024);
const trajectoryMaxContentChars = 128 * 1024;
const defaultCwd = process.env.CURSOR_SDK_WORKING_DIRECTORY || process.cwd();
const agentStateDirectory = path.resolve(process.env.CURSOR_SDK_BRIDGE_AGENT_STATE_DIR || path.join(
  process.env.XDG_STATE_HOME || path.join(homedir(), ".local", "state"),
  "cursor2response",
  "bridge-agents"
));
const agentStateMaxAgeMs = 30 * 24 * 60 * 60 * 1000;
const agentStateMaxEntries = 4096;
const agentStatePruneInterval = 256;
const clientMcpServerName = "client";
const clientMcpServerMode = "--client-mcp-server";
const clientToolCallbackPath = "/client-tool-call";
const ABORTED_TOOL_RESULT_MESSAGE = "Turn was aborted before a tool result was submitted.";
const diagnosticsStartedAt = process.hrtime.bigint();
const serviceInvocationId = process.env.INVOCATION_ID || `bridge_${crypto.randomUUID()}`;
const RECOVERY_PROMPT_SUFFIX = [
  "[cursor2response recovery]",
  "This message is a full replay of an existing conversation because the previous Agent was unavailable.",
  "The transcript above is history, not a new task to re-plan. Client tools are already registered as native custom tools; do not search the transcript for tool schemas or ask for schemas.",
  "Continue from the latest user message and call tools immediately if work remains."
].join("\n");

function parseInteger(value, fallback) {
  const parsed = Number.parseInt(String(value || ""), 10);
  return Number.isFinite(parsed) && parsed > 0 ? parsed : fallback;
}

function configureCursorSdkNetwork(cursor, environment) {
  const useHttp1ForAgent = optionalEnvironmentBoolean(
    environment.CURSOR_SDK_USE_HTTP1_FOR_AGENT,
    "CURSOR_SDK_USE_HTTP1_FOR_AGENT"
  );
  if (useHttp1ForAgent === undefined) return undefined;
  cursor.configure({ local: { useHttp1ForAgent } });
  return useHttp1ForAgent;
}

function optionalEnvironmentBoolean(value, name) {
  const normalized = String(value ?? "").trim().toLowerCase();
  if (!normalized) return undefined;
  if (["1", "true", "yes", "on"].includes(normalized)) return true;
  if (["0", "false", "no", "off"].includes(normalized)) return false;
  throw new Error(`${name} must be one of: 1, 0, true, false, yes, no, on, off.`);
}

function loadEnvFile(filePath) {
  if (!existsSync(filePath)) return;
  for (const line of readFileSync(filePath, "utf8").split(/\r?\n/)) {
    const trimmed = line.trim();
    if (!trimmed || trimmed.startsWith("#")) continue;
    const normalized = trimmed.startsWith("export ") ? trimmed.slice(7).trim() : trimmed;
    const equals = normalized.indexOf("=");
    if (equals <= 0) continue;
    const key = normalized.slice(0, equals).trim();
    let value = normalized.slice(equals + 1).trim();
    if ((value.startsWith('"') && value.endsWith('"')) || (value.startsWith("'") && value.endsWith("'"))) {
      value = value.slice(1, -1);
    }
    if (!process.env[key]) process.env[key] = value;
  }
}

export {
  ABORTED_TOOL_RESULT_MESSAGE,
  Agent,
  Cursor,
  RECOVERY_PROMPT_SUFFIX,
  agentStateDirectory,
  agentStateMaxAgeMs,
  agentStateMaxEntries,
  agentStatePruneInterval,
  bridgeToken,
  clientMcpServerMode,
  clientMcpServerName,
  clientToolCallbackPath,
  configureCursorSdkNetwork,
  defaultCwd,
  diagnosticsStartedAt,
  host,
  maxAgents,
  maxJsonBytes,
  maxRunRetries,
  pendingLeaseMs,
  port,
  retryBaseDelayMs,
  runCleanupTimeoutMs,
  runIdleTimeoutMs,
  runMaxTimeoutMs,
  serviceInvocationId,
  toolBatchDiscoveryMs,
  toolBatchGraceMs,
  traceChunkMaxChars,
  traceMaxTextChars,
  trajectoryMaxContentChars,
};
