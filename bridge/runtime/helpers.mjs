import crypto from "node:crypto";
import { diagnosticsStartedAt, retryBaseDelayMs } from "./bootstrap.mjs";
import { isRecord } from "./tool-schema.mjs";

function normalizedClientSource(value) {
  const source = typeof value === "string" ? value.trim().toLowerCase() : "";
  if (source === "codex" || source === "openclaw" || source === "healthcheck" || source === "superconductor") {
    return source;
  }
  return /^ua:[a-z][a-z0-9._-]{0,63}$/.test(source) ? source : "unknown";
}

function normalizedClientPlatform(value) {
  const platform = typeof value === "string" ? value.trim().toLowerCase() : "";
  return platform === "linux" || platform === "mac" ? platform : "unknown";
}

function diagnosticClock() {
  return {
    wallTime: new Date().toISOString(),
    monotonicMs: Number(process.hrtime.bigint() - diagnosticsStartedAt) / 1e6
  };
}

function pendingDiagnosticClock(pending) {
  return {
    ...diagnosticClock(),
    pendingAgeMs: Date.now() - pending.createdAt,
    firstCallbackAgeMs: pending.firstCallbackAt
      ? Date.now() - pending.firstCallbackAt
      : null,
    firstParkedAgeMs: pending.firstParkedAt
      ? Date.now() - pending.firstParkedAt
      : null,
    batchFrozenAgeMs: pending.batchFrozenAt
      ? Date.now() - pending.batchFrozenAt
      : null,
    batchEmittedAgeMs: pending.batchEmittedAt
      ? Date.now() - pending.batchEmittedAt
      : null
  };
}

function externalToolCallId(sessionKey, callIdentity, toolName) {
  const hash = crypto.createHash("sha256").update(`${sessionKey}\0${callIdentity}`).digest("hex").slice(0, 32);
  const suffix = String(toolName || "tool").replace(/[^A-Za-z0-9_-]/g, "_").slice(0, 16) || "tool";
  return `call_sdk_${hash}_${suffix}`;
}

function deferred() {
  let resolve;
  let reject;
  const promise = new Promise((resolvePromise, rejectPromise) => {
    resolve = resolvePromise;
    reject = rejectPromise;
  });
  return { promise, resolve, reject };
}

function stringifyToolResult(value) {
  if (typeof value === "string") return value;
  try {
    return JSON.stringify(value ?? null);
  } catch {
    return String(value);
  }
}

function formatBytes(bytes) {
  if (!Number.isFinite(bytes)) return String(bytes);
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)}MB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)}KB`;
  return `${bytes}B`;
}

function firstRecord(...values) {
  return values.find((value) => isRecord(value)) || {};
}

function firstNonEmptyString(...values) {
  for (const value of values) {
    if (typeof value === "string" && value.trim()) return value.trim();
  }
  return "";
}

function flattenErrorValues(error) {
  const values = [];
  const seen = new Set();
  let current = error;
  while (current && !seen.has(current)) {
    values.push(current);
    seen.add(current);
    current = current.cause;
  }
  return values;
}

function retryDelayMs(attempt) {
  return Math.min(5000, retryBaseDelayMs * 2 ** attempt);
}

function parseHTTPStatus(value) {
  if (Number.isInteger(value) && value >= 100 && value <= 599) return value;
  if (typeof value === "string" && /^\d{3}$/.test(value.trim())) {
    const parsed = Number.parseInt(value, 10);
    if (parsed >= 100 && parsed <= 599) return parsed;
  }
  return 0;
}

function bearerToken(request) {
  const value = request.headers.authorization || "";
  const [scheme, token] = value.split(/\s+/, 2);
  return scheme?.toLowerCase() === "bearer" ? token || "" : "";
}

function isJsonSerializable(value) {
  return value === null || ["string", "number", "boolean"].includes(typeof value) || Array.isArray(value) || isRecord(value);
}

export {
  bearerToken,
  deferred,
  diagnosticClock,
  externalToolCallId,
  firstNonEmptyString,
  firstRecord,
  flattenErrorValues,
  formatBytes,
  isJsonSerializable,
  normalizedClientPlatform,
  normalizedClientSource,
  parseHTTPStatus,
  pendingDiagnosticClock,
  retryDelayMs,
  stringifyToolResult,
};
