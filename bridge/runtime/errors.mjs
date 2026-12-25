import { firstNonEmptyString, firstRecord, flattenErrorValues, parseHTTPStatus } from "./helpers.mjs";

function cancelledAgentRequestError() {
  return new HttpError("Cursor SDK run was cancelled by its caller.", 499, "cursor_sdk_cancelled");
}

function requiredString(value, key) {
  if (typeof value !== "string" || !value.trim()) {
    throw new HttpError(`Missing ${key}`, 400, "invalid_request");
  }
  return value;
}

function isBenignCancellationError(error) {
  return error?.name === "AbortError" || error?.code === "ABORT_ERR";
}

function isBenignPipeError(error) {
  return error?.code === "EPIPE" || error?.code === "ERR_STREAM_DESTROYED";
}

function isRetryableSDKRunError(error) {
  const values = flattenErrorValues(error);
  if (values.some((value) => ["cursor_sdk_steer_failed", "cursor_sdk_system_prompt_unavailable"].includes(value?.code))) return false;
  if (values.some((value) => value?.isRetryable === true)) return true;
  if (values.some((value) => value?.status === 429 || value?.status === 503 || value?.code === 8 || value?.code === 14)) return true;
  return values
    .flatMap((value) => [value?.message, value?.rawMessage, value?.code, value?.status, value?.name])
    .filter((value) => value !== undefined && value !== null)
    .map((value) => String(value).toLowerCase())
    .some((text) =>
      text.includes("server at capacity")
        || text.includes("temporarily unavailable")
        || text.includes("resource exhausted")
        || text.includes("rate limit")
        || text.includes("too many requests")
        || text.includes("try again")
        || text.includes("socket connection was closed unexpectedly")
        || text.includes("socket hang up")
        || text.includes("connection reset")
        || text.includes("connection closed unexpectedly")
        || text.includes("premature close")
        || text.includes("fetch failed")
        || text.includes("network error")
        || text === "econnreset"
        || text === "etimedout"
        || text === "und_err_socket"
        || text === "err_stream_premature_close"
        || text === "unavailable"
        || text === "resource_exhausted"
    );
}

function sdkRunFailureError(result) {
  const summary = sdkRunFailureSummary(result);
  if (/\[invalid_argument\].*unknown option ['"]--system-prompt['"]/.test(summary.message)) {
    return new HttpError(
      "Native system_prompt is unavailable for this Cursor account. Set system_prompt to false to use the default prompt.",
      400,
      "cursor_sdk_system_prompt_unavailable"
    );
  }
  const error = new HttpError(
    summary.message || "Cursor SDK run failed",
    summary.retryable ? 503 : 502,
    "cursor_sdk_error"
  );
  error.rawMessage = summary.message;
  error.isRetryable = summary.retryable;
  error.cause = summary;
  console.warn(`Cursor SDK run returned error status${summary.code ? ` (${summary.code})` : ""}.`);
  return error;
}

function sdkRunFailureSummary(result) {
  const source = firstRecord(result?.error, result?.cause, result?.details, result?.result);
  const message = firstNonEmptyString(
    source?.message,
    source?.rawMessage,
    source?.error,
    source?.details,
    typeof result?.result === "string" ? result.result : undefined
  );
  const code = firstNonEmptyString(source?.code, result?.code);
  return {
    status: result?.status,
    code,
    message,
    retryable: isRetryableSDKRunError(source) || (!message && !code)
  };
}

function openAiError(error) {
  const status = statusFromError(error);
  const message = messageFromError(error, status);
  const code = codeFromError(error, status);
  return {
    error: {
      message,
      type: error?.type || (status >= 500 ? "api_error" : "invalid_request_error"),
      code,
      status,
      ...(code === "cursor_sdk_context_compacted" ? { contextRetrySafe: error?.contextRetrySafe === true } : {})
    }
  };
}

function statusFromError(error) {
  if (isAuthenticationSDKError(error)) return 401;
  for (const value of flattenErrorValues(error)) {
    const status = parseHTTPStatus(value?.status);
    if (status) return status;
  }
  if (isRetryableSDKRunError(error)) return 503;
  return 500;
}

function messageFromError(error, status) {
  if (status === 401 && isAuthenticationSDKError(error)) {
    return "Missing or invalid authorization";
  }
  const message = firstNonEmptyString(
    error?.message,
    error?.rawMessage,
    error?.error,
    error?.details
  );
  if (message && message !== "Error") return message;
  if (status === 401) return "Missing or invalid authorization";
  return message || "Cursor SDK request failed";
}

function codeFromError(error, status) {
  if (status === 401 && isAuthenticationSDKError(error)) return "unauthorized";
  const code = firstNonEmptyString(error?.code, error?.cause?.code);
  if (code && !(status === 401 && code === "internal")) return code;
  if (status === 401) return "unauthorized";
  if (status === 503) return "cursor_sdk_unavailable";
  return code || "cursor_sdk_error";
}

function isAuthenticationSDKError(error) {
  return flattenErrorValues(error).some((value) => {
    const name = String(value?.name || "").toLowerCase();
    const code = String(value?.code || "").toLowerCase();
    const message = String(value?.message || value?.rawMessage || "").toLowerCase();
    const status = parseHTTPStatus(value?.status);
    return status === 401
      || name.includes("authentication")
      || code === "unauthorized"
      || code === "authentication_error"
      || message.includes("authentication error")
      || message.includes("invalid user api key")
      || message.includes("invalid cursor api key")
      || message.includes("missing or invalid authorization")
      || message.includes("invalid authorization")
      || message.includes("unauthorized");
  });
}

class HttpError extends Error {
  constructor(message, status = 500, code = "api_error") {
    super(message);
    this.status = status;
    this.code = code;
    this.type = status >= 500 ? "api_error" : "invalid_request_error";
  }
}

export {
  HttpError,
  cancelledAgentRequestError,
  codeFromError,
  isAuthenticationSDKError,
  isBenignCancellationError,
  isBenignPipeError,
  isRetryableSDKRunError,
  openAiError,
  requiredString,
  sdkRunFailureError,
  sdkRunFailureSummary,
  statusFromError,
};
