import { HttpError } from "../http.ts";

export interface OpenAiToolSpec {
  name: string;
  description?: string;
  parameters?: unknown;
  outputSchema?: Record<string, unknown>;
  annotations?: {
    title?: string;
    readOnlyHint?: boolean;
    destructiveHint?: boolean;
    idempotentHint?: boolean;
    openWorldHint?: boolean;
  };
}

export interface ToolCallContext {
  workingDirectory?: string;
}

export interface OpenAiToolCall {
  id: string;
  type: "function";
  function: {
    name: string;
    arguments: string;
  };
}

export function mcpTargetForClientToolName(name: string, options: { includeMapped?: boolean } = {}): { provider: string; toolName: string } | undefined {
  const trimmed = name.trim();
  if (!trimmed) return undefined;
  if (isKnownMappedToolName(trimmed)) {
    return options.includeMapped ? { provider: "client", toolName: trimmed } : undefined;
  }
  if (trimmed.startsWith("mcp__")) {
    const parts = trimmed.split("__").filter(Boolean);
    if (parts.length >= 3) return { provider: parts[1], toolName: parts.slice(2).join("__") };
  }
  const index = trimmed.indexOf("_");
  if (index > 0 && index < trimmed.length - 1) {
    return { provider: trimmed.slice(0, index), toolName: trimmed.slice(index + 1) };
  }
  return { provider: "client", toolName: trimmed };
}

export function isKnownMappedToolName(name: string): boolean {
  return new Set([
    "bash", "shell", "shellcommand", "terminal", "runterminalcmd", "runterminalcommand", "runshellcommand",
    "write", "writefile", "createfile",
    "read", "readfile", "openfile",
    "edit", "editfile", "replacefile", "searchreplace",
    "delete", "deletefile", "removefile",
    "grep", "search", "searchfiles", "ripgrep", "rg",
    "glob", "fileglob", "filesearch", "find", "findfile", "findfiles",
    "ls", "list", "listfiles", "listdirectory",
    "mcp", "callmcptool",
    "semsearch", "semanticsearch", "searchcode",
    "todowrite", "todowritetoolcall", "updatetodos", "writetodos"
  ]).has(normalizeToolName(name));
}

export function sanitizeContextPath(value: string | undefined): string | undefined {
  const trimmed = value?.trim().replace(/^["']|["']$/g, "");
  if (!trimmed || trimmed === "." || trimmed.toLowerCase() === "undefined" || trimmed.toLowerCase() === "null") return undefined;
  return trimmed;
}

export function firstStringArg(args: Record<string, unknown>, ...keys: string[]): string | undefined {
  for (const key of keys) {
    const value = args[key];
    if (typeof value === "string" && value.trim()) return value;
  }
  return undefined;
}

export function firstNumberArg(args: Record<string, unknown>, ...keys: string[]): number | undefined {
  for (const key of keys) {
    const value = args[key];
    if (typeof value === "number" && Number.isFinite(value)) return value;
  }
  return undefined;
}

export function firstBooleanArg(args: Record<string, unknown>, ...keys: string[]): boolean | undefined {
  for (const key of keys) {
    const value = args[key];
    if (typeof value === "boolean") return value;
  }
  return undefined;
}

export function lineCount(text: string): number {
  if (!text) return 0;
  return text.split(/\r?\n/).length;
}

export function compactRecord(input: Record<string, unknown>): Record<string, unknown> {
  return Object.fromEntries(Object.entries(input).filter(([, value]) => value !== undefined));
}

export const KNOWN_SDK_CANONICAL_TOOLS = new Set(["shell", "write", "read", "edit", "delete", "grep", "glob", "ls", "readlints", "mcp", "semsearch", "todowrite"]);

export function normalizeToolName(value: string): string {
  return value.toLowerCase().replace(/[^a-z0-9]/g, "");
}

export function canonicalToolName(value: string): string {
  const normalized = normalizeToolName(value);
  if (["bash", "shellcommand", "runshellcommand", "runterminalcommand", "runterminalcmd", "terminal", "execute", "executecommand", "runcommand", "run"].includes(normalized)) {
    return "shell";
  }
  if (["writefile", "createfile", "strreplaceeditor"].includes(normalized)) return "write";
  if (["readfile", "openfile", "viewfile"].includes(normalized)) return "read";
  if (["editfile", "replacefile", "searchreplace"].includes(normalized)) return "edit";
  if (["deletefile", "removefile"].includes(normalized)) return "delete";
  if (["search", "searchfiles", "searchfilesystem", "ripgrep", "rg"].includes(normalized)) return "grep";
  if (isGlobLikeToolName(normalized)) return "glob";
  if (["list", "listfiles", "listdirectory", "listdir"].includes(normalized)) return "ls";
  if (["readlints", "diagnostics", "getdiagnostics"].includes(normalized)) return "readlints";
  if (["callmcptool"].includes(normalized)) return "mcp";
  if (["semanticsearch", "semsearch", "searchcode"].includes(normalized)) return "semsearch";
  if (["updatetodos", "updatetodostoolcall", "writetodos", "todowrite", "todowritetoolcall"].includes(normalized)) return "todowrite";
  return normalized;
}

export function isGlobLikeToolName(normalized: string): boolean {
  return ["glob", "fileglob", "filesearch", "find", "findfile", "findfiles", "globfiles"].includes(normalized);
}

export function estimateTokens(chars: number): number {
  return Math.max(1, Math.ceil(chars / 4));
}

export function includeStreamUsage(record: Record<string, unknown>): boolean {
  return isRecord(record.stream_options) && record.stream_options.include_usage === true;
}

export function expectRecord(value: unknown, name: string): Record<string, unknown> {
  if (!isRecord(value)) throw new HttpError(`${name} must be an object`, 400, "invalid_request_error", name);
  return value;
}

export function expectArray(value: unknown, name: string): unknown[] {
  if (!Array.isArray(value)) throw new HttpError(`${name} must be an array`, 400, "invalid_request_error", name);
  return value;
}

export function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

export function integerOrNull(value: unknown): number | null {
  return typeof value === "number" && Number.isInteger(value) ? value : null;
}

export function numberOrNull(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

