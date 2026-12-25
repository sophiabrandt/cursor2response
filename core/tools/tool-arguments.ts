import type { OpenAiToolSpec, ToolCallContext } from "./shared.ts";
import { KNOWN_SDK_CANONICAL_TOOLS, canonicalToolName, firstBooleanArg, firstNumberArg, firstStringArg, isGlobLikeToolName, isRecord, lineCount, normalizeToolName, sanitizeContextPath } from "./shared.ts";

interface ToolParameterSchemaShape {
  properties: string[];
  required: string[];
  allowAdditionalProperties: boolean;
  propertySchemas: Record<string, unknown>;
}

export function resolveToolSpec(emittedName: string, args: Record<string, unknown>, tools: OpenAiToolSpec[]): OpenAiToolSpec | undefined {
  const exact = tools.find((tool) => tool.name === emittedName);
  if (exact && (toolArgumentsSatisfySchema(args, exact) || nameMatchedToolCanAccept(emittedName, exact))) return exact;
  const normalized = normalizeToolName(emittedName);
  const match = tools.find((tool) => normalizeToolName(tool.name) === normalized);
  if (match && (toolArgumentsSatisfySchema(args, match) || nameMatchedToolCanAccept(emittedName, match))) return match;
  if (canonicalToolName(emittedName) === "mcp") {
    const specific = resolveSpecificMCPTool(args, tools);
    if (specific) return specific;
  }
  const candidates = toolNameAliases(normalized);
  const alias = tools.find((tool) => candidates.includes(normalizeToolName(tool.name)) && schemaLooksCompatible(emittedName, tool));
  if (alias) return alias;
  if (canonicalToolName(emittedName) === "ls") {
    const glob = tools.find((tool) => schemaLooksCompatible("glob", tool));
    if (glob) return glob;
  }
  const compatible = tools
    .map((tool) => ({ tool, score: schemaCompatibilityScore(emittedName, tool) }))
    .filter((candidate) => candidate.score > 0)
    .sort((a, b) => b.score - a.score)[0]?.tool;
  if (compatible) return compatible;
  if (canEmulateWithShell(emittedName)) {
    return tools.find((tool) => schemaLooksCompatible("shell", tool));
  }
  return undefined;
}

function nameMatchedToolCanAccept(emittedName: string, tool: OpenAiToolSpec): boolean {
  if (!isKnownSdkCanonical(canonicalToolName(emittedName))) return true;
  if (!toolParameterSchema(tool).properties.length) return true;
  return schemaLooksCompatible(emittedName, tool);
}

function isKnownSdkCanonical(value: string): boolean {
  return KNOWN_SDK_CANONICAL_TOOLS.has(value);
}

export function normalizeToolArguments(
  args: Record<string, unknown>,
  tool: OpenAiToolSpec | undefined,
  emittedName = "",
  wrapperDepth = 0,
  context?: ToolCallContext
): Record<string, unknown> {
  const schema = toolParameterSchema(tool);
  const emittedCanonical = canonicalToolName(emittedName);
  const selectedCanonical = canonicalToolName(tool?.name || "");
  const selectedTool = normalizeToolName(tool?.name || "");
  if (emittedCanonical === "mcp" && selectedCanonical === "mcp") {
    return normalizeMCPWrapperArguments(args, schema);
  }
  const argsToNormalize = emittedCanonical === "mcp"
    ? expandToolArguments(mcpPayloadArguments(args))
    : expandToolArguments(args);
  if (!schema.properties.length) return argsToNormalize;
  const wrapperObjectArguments = normalizeWrapperObjectArguments(argsToNormalize, tool, emittedName, schema, wrapperDepth, context);
  if (wrapperObjectArguments) {
    return wrapperObjectArguments;
  }
  if (selectedTool === "strreplaceeditor") {
    return strReplaceEditorArguments(argsToNormalize, emittedCanonical, tool);
  }
  const commandStyleFile = commandStyleFileArguments(argsToNormalize, emittedCanonical, tool, context);
  if (commandStyleFile) {
    return commandStyleFile;
  }
  const patchStyleFile = patchStyleFileArguments(argsToNormalize, emittedCanonical, tool, context);
  if (patchStyleFile) {
    return patchStyleFile;
  }
  if (emittedCanonical !== "shell" && selectedCanonical === "shell") {
    return shellFallbackArguments(argsToNormalize, emittedName, tool);
  }
  if (emittedCanonical === "ls" && selectedCanonical === "glob") {
    return listAsGlobArguments(argsToNormalize, tool, context);
  }
  if (emittedCanonical === "glob" && selectedCanonical === "glob") {
    return globArguments(argsToNormalize, tool, context);
  }

  const normalizedProperties = new Map(schema.properties.map((property) => [normalizeToolName(property), property]));
  const output: Record<string, unknown> = {};
  const priorities = new Map<string, number>();
  for (const [key, value] of Object.entries(argsToNormalize)) {
    const mapped = mapToolArgument(key, schema.properties, normalizedProperties, tool?.name);
    if (!mapped) {
      if (schema.allowAdditionalProperties) output[key] = value;
      continue;
    }
    const previous = priorities.get(mapped.target) ?? -1;
    if (mapped.priority >= previous) {
      output[mapped.target] = normalizeToolArgumentValue(value, mapped.target, tool, context, key);
      priorities.set(mapped.target, mapped.priority);
    }
  }
  return sanitizeNormalizedToolArguments(applyRequiredToolDefaults(output, schema.required, tool, argsToNormalize), tool, argsToNormalize);
}

export function schemaLooksCompatible(emittedName: string, tool: OpenAiToolSpec): boolean {
  const schema = toolParameterSchema(tool);
  if (!schema.properties.length) return false;
  const normalizedProperties = new Map(schema.properties.map((property) => [normalizeToolName(property), property]));
  const has = (candidates: string[]) => Boolean(firstMatchingProperty(candidates, schema.properties, normalizedProperties));
  const canonical = canonicalToolName(emittedName);
  const wrapper = wrapperObjectArgumentProperty(tool, schema);
  if (wrapper) {
    if (canonical === "mcp" && (has(["toolName", "tool_name", "tool", "name"]) || normalizeToolName(tool.name).includes("mcp"))) {
      return true;
    }
    return schemaLooksCompatible(emittedName, { ...tool, parameters: wrapper.parameters });
  }
  if (normalizeToolName(tool.name) === "strreplaceeditor" && !["write", "read", "edit"].includes(canonical)) {
    return false;
  }
  if (commandStyleFileToolSupports(canonical, tool)) {
    return true;
  }
  if (patchStyleFileToolSupports(canonical, tool)) {
    return true;
  }
  const toolCanonical = canonicalToolName(tool.name);
  switch (canonical) {
    case "shell":
      return has(shellCommandCandidates());
    case "write":
      return has(pathCandidates()) && has(fileContentCandidates());
    case "read":
      return has(pathCandidates());
    case "delete":
      return toolCanonical === "delete" && has(pathCandidates());
    case "edit":
      return has(pathCandidates())
        && has(oldTextCandidates())
        && has(newTextCandidates());
    case "grep":
      return has(["pattern", "query", "regex", "search"]);
    case "glob":
      return has(globPatternCandidates({ includeQuery: false })) || (canonicalToolName(tool.name) === "glob" && has(["query"]));
    case "ls":
      return has([...pathCandidates(), "directory", "dir"]);
    case "readlints":
      return has(["paths", "files", "filePaths", "file_paths"]);
    case "mcp":
      return has(["toolName", "tool_name", "tool", "name"]);
    case "semsearch":
      return toolCanonical === "semsearch" && has(["query", "pattern", "search"]);
    case "todowrite":
      return has(["todos", "todoList", "todo_list", "items"]);
    default:
      return false;
  }
}

function schemaCompatibilityScore(emittedName: string, tool: OpenAiToolSpec): number {
  if (!schemaLooksCompatible(emittedName, tool)) return 0;
  const emittedCanonical = canonicalToolName(emittedName);
  const toolCanonical = canonicalToolName(tool.name);
  if (toolCanonical === emittedCanonical) return 100;
  if (toolNameAliases(normalizeToolName(emittedName)).includes(normalizeToolName(tool.name))) return 95;
  if (emittedCanonical === "write" && normalizeToolName(tool.name).includes("edit")) return 80;
  if (emittedCanonical === "ls" && toolCanonical === "read") return 20;
  return 50;
}

function canEmulateWithShell(emittedName: string): boolean {
  return ["write", "read", "edit", "delete", "grep", "glob", "ls", "semsearch"].includes(canonicalToolName(emittedName));
}

function shellFallbackArguments(
  args: Record<string, unknown>,
  emittedName: string,
  tool: OpenAiToolSpec | undefined
): Record<string, unknown> {
  const schema = toolParameterSchema(tool);
  const normalizedProperties = new Map(schema.properties.map((property) => [normalizeToolName(property), property]));
  const commandKey = firstMatchingProperty(shellCommandCandidates(), schema.properties, normalizedProperties);
  const command = shellFallbackCommand(args, emittedName);
  if (!commandKey || !command) return args;
  const output: Record<string, unknown> = { [commandKey]: command };
  const workdir = firstArg(args, shellExplicitWorkdirCandidates());
  const workdirKey = firstMatchingProperty(shellExplicitWorkdirCandidates(), schema.properties, normalizedProperties);
  if (workdirKey && shouldIncludeOptionalPath(workdir)) output[workdirKey] = workdir;
  const timeout = firstArg(args, timeoutCandidates());
  const timeoutKey = firstMatchingProperty(timeoutCandidates(), schema.properties, normalizedProperties);
  if (timeoutKey && timeout !== undefined) output[timeoutKey] = normalizeToolArgumentValue(timeout, timeoutKey, tool);
  const descriptionKey = firstMatchingProperty(["description"], schema.properties, normalizedProperties);
  if (descriptionKey) output[descriptionKey] = shellDescription(command);
  return sanitizeNormalizedToolArguments(applyRequiredToolDefaults(output, schema.required, tool, args), tool, args);
}

function shellFallbackCommand(args: Record<string, unknown>, emittedName: string): string | undefined {
  switch (canonicalToolName(emittedName)) {
    case "write": {
      const filePath = firstStringArg(args, ...pathCandidates());
      const content = firstStringArgAllowEmpty(args, ...fileContentCandidates());
      if (!filePath || content === undefined) return undefined;
      const delimiter = heredocDelimiter(content);
      return `mkdir -p "$(dirname ${shellQuote(filePath)})" && cat > ${shellQuote(filePath)} <<'${delimiter}'\n${content}\n${delimiter}`;
    }
    case "read": {
      const filePath = firstStringArg(args, ...pathCandidates());
      if (!filePath) return undefined;
      const offset = firstNumberArg(args, "offset", "start", "startLine", "start_line");
      const limit = firstNumberArg(args, "limit", "maxLines", "max_lines", "lineCount", "line_count");
      if (offset !== undefined && limit !== undefined && limit > 0) {
        const start = Math.max(1, Math.floor(offset));
        const end = start + Math.floor(limit) - 1;
        return `sed -n ${shellQuote(`${start},${end}p`)} ${shellQuote(filePath)}`;
      }
      return `cat ${shellQuote(filePath)}`;
    }
    case "edit": {
      const filePath = firstStringArg(args, ...pathCandidates());
      const oldString = firstStringArgAllowEmpty(args, ...oldTextCandidates());
      const newString = firstStringArgAllowEmpty(args, ...newTextCandidates());
      if (!filePath || !oldString || newString === undefined) return undefined;
      const replaceAll = firstBooleanArg(args, "replaceAll", "replace_all", "replaceAllOccurrences", "replace_all_occurrences") === true;
      return `python3 - <<'PY'\nfrom pathlib import Path\npath = Path(${JSON.stringify(filePath)})\nold = ${JSON.stringify(oldString)}\nnew = ${JSON.stringify(newString)}\ntext = path.read_text()\nif old not in text:\n    raise SystemExit(f"oldString not found in {path}")\npath.write_text(text.replace(old, new, ${replaceAll ? "-1" : "1"}))\nPY`;
    }
    case "delete": {
      const filePath = firstStringArg(args, ...pathCandidates());
      if (!filePath) return undefined;
      return `rm -rf ${shellQuote(filePath)}`;
    }
    case "grep": {
      const pattern = firstStringArg(args, "pattern", "query", "regex", "search", "searchPattern", "search_pattern");
      if (!pattern) return undefined;
      const targetPath = firstStringArg(args, ...pathCandidates(), "directory", "dir") || ".";
      const include = firstStringArg(args, "glob", "include", "includeGlob", "include_glob", "fileGlob", "file_glob", "includePattern", "include_pattern");
      return ["rg", "--line-number", "--color", "never", "--hidden", include ? `--glob ${shellQuote(include)}` : "", shellQuote(pattern), shellQuote(targetPath)]
        .filter(Boolean)
        .join(" ");
    }
    case "glob": {
      const { pattern, path } = normalizedGlobArguments(args);
      return `python3 - <<'PY'\nfrom pathlib import Path\nbase = Path(${JSON.stringify(path || ".")})\npattern = ${JSON.stringify(pattern || "**/*")}\nfor item in sorted(base.glob(pattern)):\n    print(item)\nPY`;
    }
    case "ls": {
      return `ls -la ${shellQuote(firstStringArg(args, ...pathCandidates(), "directory", "dir") || ".")}`;
    }
    case "semsearch": {
      const query = firstStringArg(args, "query", "pattern", "search");
      if (!query) return undefined;
      const directories = firstStringArrayArg(args, "targetDirectories", "target_directories", "directories", "paths");
      return ["rg", "--line-number", "--color", "never", "--hidden", shellQuote(query), ...(directories.length ? directories : ["."]).map(shellQuote)].join(" ");
    }
    default:
      return undefined;
  }
}

export function pathCandidates(): string[] {
  return [
    "path",
    "file_path",
    "filePath",
    "filename",
    "file",
    "target",
    "targetPath",
    "target_path",
    "targetFile",
    "target_file",
    "absolutePath",
    "absolute_path",
    "relativePath",
    "relative_path"
  ];
}

export function fileContentCandidates(): string[] {
  return [
    "fileText",
    "file_text",
    "content",
    "contents",
    "text",
    "body",
    "data",
    "value",
    "newContents",
    "new_contents",
    "fileContent",
    "file_content",
    "streamContent",
    "stream_content"
  ];
}

export function oldTextCandidates(): string[] {
  return [
    "oldString",
    "old_string",
    "old_str",
    "oldText",
    "old_text",
    "oldContents",
    "old_contents",
    "old",
    "search",
    "searchString",
    "search_string",
    "find",
    "findText",
    "find_text"
  ];
}

export function newTextCandidates(): string[] {
  return [
    "newString",
    "new_string",
    "new_str",
    "newText",
    "new_text",
    "newContents",
    "new_contents",
    "replacement",
    "replace",
    "replaceWith",
    "replace_with",
    "content"
  ];
}

export function shellCommandCandidates(): string[] {
  return ["command", "cmd", "script", "input", "shellCommand", "shell_command", "commandLine", "command_line", "code"];
}

export function shellWorkdirCandidates(): string[] {
  return [
    "workingDirectory",
    "working_directory",
    "workingDir",
    "working_dir",
    "workdir",
    "cwd",
    "directory",
    "dir",
    "path",
    "root",
    "rootDir",
    "root_dir",
    "projectRoot",
    "project_root"
  ];
}

function shellExplicitWorkdirCandidates(): string[] {
  return shellWorkdirCandidates().filter((candidate) => normalizeToolName(candidate) !== "path");
}

export function timeoutCandidates(): string[] {
  return ["timeout", "timeoutMs", "timeout_ms", "timeoutMilliseconds", "timeout_milliseconds", "timeoutSeconds", "timeout_seconds", "seconds"];
}

export function firstArg(args: Record<string, unknown>, keys: string[]): unknown {
  for (const key of keys) {
    if (args[key] !== undefined) return args[key];
  }
  const normalizedKeys = new Set(keys.map(normalizeToolName));
  for (const [key, value] of Object.entries(args)) {
    if (normalizedKeys.has(normalizeToolName(key))) return value;
  }
  return undefined;
}

export function firstStringArgAllowEmpty(args: Record<string, unknown>, ...keys: string[]): string | undefined {
  const value = firstArg(args, keys);
  return typeof value === "string" ? value : undefined;
}

function firstStringArrayArg(args: Record<string, unknown>, ...keys: string[]): string[] {
  const value = firstArg(args, keys);
  if (Array.isArray(value)) return value.filter((item): item is string => typeof item === "string" && item.trim().length > 0);
  return typeof value === "string" && value.trim() ? [value] : [];
}

export function shouldIncludeOptionalPath(value: unknown): boolean {
  if (value === undefined) return false;
  if (typeof value !== "string") return true;
  const trimmed = value.trim();
  if (!trimmed) return false;
  return trimmed.toLowerCase() !== "undefined" && trimmed.toLowerCase() !== "null";
}

export function globPatternCandidates(options: { includeQuery?: boolean } = {}): string[] {
  return [
    "globPattern",
    "glob_pattern",
    "fileGlob",
    "file_glob",
    "filePattern",
    "file_pattern",
    "includePattern",
    "include_pattern",
    "pathPattern",
    "path_pattern",
    "pattern",
    "glob",
    ...(options.includeQuery === false ? [] : ["query"]),
    "include",
    "includeGlob",
    "include_glob"
  ];
}

export function globPathCandidates(): string[] {
  return [
    "targetDirectory",
    "target_directory",
    "targeting",
    "directory",
    "dir",
    "cwd",
    "workdir",
    "workingDirectory",
    "working_directory",
    "path",
    "root",
    "rootDir",
    "root_dir",
    "basePath",
    "base_path",
    "searchPath",
    "search_path"
  ];
}

function normalizedGlobArguments(args: Record<string, unknown>, context?: ToolCallContext): { pattern?: string; path?: string } {
  let pattern = firstStringArg(args, ...globPatternCandidates());
  let targetPath = firstStringArg(args, ...globPathCandidates());
  if (targetPath) targetPath = absolutizeToolPath(targetPath, context);
  if (targetPath && looksLikeGlobPattern(targetPath)) {
    if (pattern && !looksLikeGlobPattern(pattern) && looksLikeGlobSearchRoot(pattern)) {
      const nextPattern = targetPath;
      targetPath = absolutizeToolPath(pattern, context);
      pattern = nextPattern;
    } else {
      const split = splitGlobTargetPath(targetPath);
      targetPath = split.path;
      pattern = combineGlobPatterns(split.pattern, pattern);
    }
  }
  return { pattern, path: targetPath };
}

function looksLikeGlobPattern(value: string): boolean {
  return /[*?[\]{}]/.test(value.trim());
}

function looksLikePath(value: string): boolean {
  const trimmed = value.trim();
  return trimmed.startsWith("/") || trimmed.startsWith("./") || trimmed.startsWith("../") || trimmed.includes("/");
}

function looksLikeGlobSearchRoot(value: string): boolean {
  const trimmed = value.trim();
  if (!trimmed) return false;
  if ([".", "./", "..", "../"].includes(trimmed)) return true;
  if (looksLikePath(trimmed) || trimmed.startsWith("~") || trimmed.startsWith("$")) return true;
  return !looksLikeGlobPattern(trimmed) && !/\.[^/.]+$/.test(trimmed);
}

function splitGlobTargetPath(value: string): { path?: string; pattern?: string } {
  const trimmed = value.trim();
  const firstGlob = trimmed.search(/[*?[\]{}]/);
  if (firstGlob < 0) return { path: trimmed };
  const slash = trimmed.lastIndexOf("/", firstGlob);
  const base = slash > 0 ? trimmed.slice(0, slash) : slash === 0 ? "/" : "";
  const pattern = trimmed.slice(slash + 1).replace(/^\/+/, "");
  return { path: base || undefined, pattern: pattern || undefined };
}

function combineGlobPatterns(targetPattern: string | undefined, pattern: string | undefined): string | undefined {
  const cleanTarget = targetPattern?.replace(/^\/+|\/+$/g, "");
  const cleanPattern = pattern?.replace(/^\/+/, "");
  if (!cleanTarget) return cleanPattern;
  if (!cleanPattern) return cleanTarget;
  if (cleanTarget === "**") return cleanPattern === "*" ? "**/*" : `**/${cleanPattern}`;
  if (cleanTarget === "*") return cleanPattern;
  if (cleanPattern === "*") return cleanTarget;
  return cleanPattern;
}

function heredocDelimiter(content: string): string {
  for (let index = 0; index <= 100; index += 1) {
    const delimiter = `API_FOR_CURSOR_EOF${index === 0 ? "" : `_${index}`}`;
    if (!content.includes(delimiter)) return delimiter;
  }
  return `API_FOR_CURSOR_EOF_${hashString(content)}`;
}

function listAsGlobArguments(args: Record<string, unknown>, tool: OpenAiToolSpec | undefined, context?: ToolCallContext): Record<string, unknown> {
  const schema = toolParameterSchema(tool);
  const normalizedProperties = new Map(schema.properties.map((property) => [normalizeToolName(property), property]));
  const output: Record<string, unknown> = {};
  const patternKey = firstMatchingProperty(globPatternCandidates(), schema.properties, normalizedProperties);
  if (patternKey) output[patternKey] = Object.keys(args).length ? "*" : "**/*";
  const path = firstArg(args, globPathCandidates());
  const pathKey = firstMatchingProperty(globPathCandidates(), schema.properties, normalizedProperties);
  if (pathKey && shouldIncludeOptionalPath(path)) output[pathKey] = normalizeToolArgumentValue(path, pathKey, tool, context);
  else if (pathKey && schema.required.includes(pathKey)) output[pathKey] = ".";
  return Object.keys(output).length ? output : args;
}

function globArguments(args: Record<string, unknown>, tool: OpenAiToolSpec | undefined, context?: ToolCallContext): Record<string, unknown> {
  const schema = toolParameterSchema(tool);
  const normalizedProperties = new Map(schema.properties.map((property) => [normalizeToolName(property), property]));
  const output: Record<string, unknown> = {};
  const { pattern, path } = normalizedGlobArguments(args, context);
  const patternKey = firstMatchingProperty(globPatternCandidates(), schema.properties, normalizedProperties);
  if (patternKey) output[patternKey] = pattern || "**/*";
  const pathKey = firstMatchingProperty(globPathCandidates(), schema.properties, normalizedProperties);
  if (pathKey && shouldIncludeOptionalPath(path)) output[pathKey] = normalizeToolArgumentValue(path, pathKey, tool, context);
  else if (pathKey && schema.required.includes(pathKey)) output[pathKey] = ".";
  return Object.keys(output).length ? output : args;
}

function strReplaceEditorArguments(
  args: Record<string, unknown>,
  emittedCanonical: string,
  tool: OpenAiToolSpec | undefined
): Record<string, unknown> {
  const schema = toolParameterSchema(tool);
  const properties = schema.properties.length ? schema.properties : ["command", "path", "file_text", "old_str", "new_str", "view_range"];
  const normalizedProperties = new Map(properties.map((property) => [normalizeToolName(property), property]));
  const output: Record<string, unknown> = {};
  const set = (candidates: string[], value: unknown) => {
    const key = firstMatchingProperty(candidates, properties, normalizedProperties);
    if (key && value !== undefined) output[key] = value;
  };
  const path = firstArg(args, [...pathCandidates(), "target_file", "targetFile"]);
  set(pathCandidates(), path);

  if (emittedCanonical === "read") {
    set(["command"], "view");
    const viewRange = viewRangeFromArgs(args);
    if (viewRange) set(["view_range", "viewRange", "range"], viewRange);
    return Object.keys(output).length ? output : args;
  }

  if (emittedCanonical === "edit") {
    const oldText = firstStringArgAllowEmpty(args, ...oldTextCandidates());
    const newText = firstStringArgAllowEmpty(args, ...newTextCandidates());
    if (oldText !== undefined && newText !== undefined) {
      set(["command"], "str_replace");
      set(["old_str", "oldString", "old_string", "old"], oldText);
      set(["new_str", "newString", "new_string", "replacement"], newText);
      return Object.keys(output).length ? output : args;
    }
  }

  const fileText = firstStringArgAllowEmpty(args, ...fileContentCandidates());
  if (fileText !== undefined) {
    set(["command"], "create");
    set(["file_text", "fileText", "content", "contents", "text"], fileText);
    return Object.keys(output).length ? output : args;
  }

  return Object.keys(output).length ? output : args;
}

function viewRangeFromArgs(args: Record<string, unknown>): number[] | undefined {
  const offset = firstNumberArg(args, "offset", "start", "startLine", "start_line");
  const limit = firstNumberArg(args, "limit", "maxLines", "max_lines", "lineCount", "line_count");
  if (offset === undefined && limit === undefined) return undefined;
  const start = Math.max(1, Math.trunc(offset ?? 1));
  if (limit === undefined || limit <= 0) return [start, -1];
  return [start, start + Math.trunc(limit) - 1];
}

function commandStyleFileArguments(
  args: Record<string, unknown>,
  emittedCanonical: string,
  tool: OpenAiToolSpec | undefined,
  context?: ToolCallContext
): Record<string, unknown> | undefined {
  if (!["write", "read", "edit", "delete"].includes(emittedCanonical)) return undefined;
  const schema = toolParameterSchema(tool);
  if (!schema.properties.length) return undefined;
  const normalizedProperties = new Map(schema.properties.map((property) => [normalizeToolName(property), property]));
  const operationKey = firstMatchingProperty(operationPropertyCandidates(), schema.properties, normalizedProperties);
  const pathKey = firstMatchingProperty(pathCandidates(), schema.properties, normalizedProperties);
  const path = firstArg(args, [...pathCandidates(), "target_file", "targetFile"]);
  if (!operationKey || !pathKey || !shouldIncludeOptionalPath(path)) return undefined;

  const output: Record<string, unknown> = {
    [operationKey]: operationValue(tool, operationKey, emittedCanonical),
    [pathKey]: normalizeToolArgumentValue(path, pathKey, tool, context)
  };
  if (emittedCanonical === "write") {
    const content = firstStringArgAllowEmpty(args, ...fileContentCandidates());
    const contentKey = firstMatchingProperty(fileContentCandidates(), schema.properties, normalizedProperties);
    if (!contentKey || content === undefined) return undefined;
    output[contentKey] = content;
  } else if (emittedCanonical === "edit") {
    const oldText = firstStringArgAllowEmpty(args, ...oldTextCandidates());
    const newText = firstStringArgAllowEmpty(args, ...newTextCandidates());
    const oldKey = firstMatchingProperty(oldTextCandidates(), schema.properties, normalizedProperties);
    const newKey = firstMatchingProperty(newTextCandidates(), schema.properties, normalizedProperties);
    if (!oldKey || !newKey || oldText === undefined || newText === undefined) return undefined;
    output[oldKey] = oldText;
    output[newKey] = newText;
  } else if (emittedCanonical === "read") {
    copyOptionalArgument(output, schema.properties, normalizedProperties, args, ["offset", "start", "startLine", "start_line"]);
    copyOptionalArgument(output, schema.properties, normalizedProperties, args, ["limit", "maxLines", "max_lines", "lineCount", "line_count"]);
  }
  return output;
}

function copyOptionalArgument(
  output: Record<string, unknown>,
  properties: string[],
  normalizedProperties: Map<string, string>,
  args: Record<string, unknown>,
  candidates: string[]
) {
  const value = firstArg(args, candidates);
  const key = firstMatchingProperty(candidates, properties, normalizedProperties);
  if (key && value !== undefined) output[key] = value;
}

function commandStyleFileToolSupports(canonical: string, tool: OpenAiToolSpec): boolean {
  if (!["write", "read", "edit", "delete"].includes(canonical)) return false;
  const schema = toolParameterSchema(tool);
  if (!schema.properties.length) return false;
  const normalizedProperties = new Map(schema.properties.map((property) => [normalizeToolName(property), property]));
  const has = (candidates: string[]) => Boolean(firstMatchingProperty(candidates, schema.properties, normalizedProperties));
  if (!has(operationPropertyCandidates()) || !has(pathCandidates())) return false;
  if (canonical === "write") return has(fileContentCandidates());
  if (canonical === "edit") {
    return has(oldTextCandidates()) && has(newTextCandidates());
  }
  return true;
}

export function operationPropertyCandidates(): string[] {
  return ["command", "action", "operation", "op", "mode"];
}

function operationValue(tool: OpenAiToolSpec | undefined, property: string, canonical: string): string {
  const candidates: Record<string, string[]> = {
    write: ["write", "create", "overwrite", "replace"],
    read: ["read", "view", "open"],
    edit: ["replace", "str_replace", "edit", "update"],
    delete: ["delete", "remove"]
  };
  const allowed = stringEnumValues(tool, property);
  for (const candidate of candidates[canonical] ?? [canonical]) {
    const allowedMatch = allowed.find((value) => normalizeToolName(value) === normalizeToolName(candidate));
    if (allowedMatch) return allowedMatch;
  }
  return (candidates[canonical] ?? [canonical])[0];
}

function stringEnumValues(tool: OpenAiToolSpec | undefined, property: string): string[] {
  const propertySchema = toolPropertySchema(tool, property);
  if (!isRecord(propertySchema)) return [];
  return unionStringArrays(propertySchema.enum, propertySchema.const === undefined ? undefined : [propertySchema.const]);
}

function toolPropertySchema(tool: OpenAiToolSpec | undefined, property: string): unknown {
  return toolParameterSchema(tool).propertySchemas[property];
}

export function toolArgumentsSatisfySchema(args: Record<string, unknown>, tool: OpenAiToolSpec): boolean {
  const schema = toolParameterSchema(tool);
  if (!schema.properties.length) return true;
  const normalizedProperties = new Map(schema.properties.map((property) => [normalizeToolName(property), property]));
  for (const required of schema.required) {
    const property = firstMatchingProperty([required], schema.properties, normalizedProperties) ?? required;
    if (!argumentValueSatisfiesSchema(args[property], schema.propertySchemas[property], true)) return false;
  }
  for (const [property, value] of Object.entries(args)) {
    const propertyName = firstMatchingProperty([property], schema.properties, normalizedProperties);
    if (!propertyName) continue;
    if (!argumentValueSatisfiesSchema(value, schema.propertySchemas[propertyName], false)) return false;
  }
  return true;
}

function argumentValueSatisfiesSchema(value: unknown, schema: unknown, required: boolean): boolean {
  if (value === undefined) return !required;
  const record = isRecord(schema) ? schema : undefined;
  if (value === null) return Boolean(record && schemaAllowsJsonType(record, "null"));
  if (!record) return true;
  const constValue = record.const;
  if (constValue !== undefined && value !== constValue) return false;
  if (Array.isArray(record.enum) && !record.enum.some((item) => item === value)) return false;
  const anyOf = composedToolSchemas(record.anyOf);
  if (anyOf.length && !anyOf.some((item) => argumentValueSatisfiesSchema(value, item, true))) return false;
  const oneOf = composedToolSchemas(record.oneOf);
  if (oneOf.length && !oneOf.some((item) => argumentValueSatisfiesSchema(value, item, true))) return false;
  const allOf = composedToolSchemas(record.allOf);
  if (allOf.length && !allOf.every((item) => argumentValueSatisfiesSchema(value, item, true))) return false;
  const types = schemaJsonTypes(record);
  if (types.length && !types.some((type) => jsonValueMatchesType(value, type))) return false;
  if (objectConstraintsApply(record, value, types) && !objectValueSatisfiesSchema(value, record)) return false;
  if (arrayConstraintsApply(record, value, types) && !arrayValueSatisfiesSchema(value, record)) return false;
  return true;
}

function objectConstraintsApply(schema: Record<string, unknown>, value: unknown, types: string[]): boolean {
  if (!isRecord(schema.properties) && !Array.isArray(schema.required) && schema.additionalProperties === undefined) return false;
  if (jsonValueMatchesType(value, "object")) return true;
  return !types.length || types.includes("object");
}

function objectValueSatisfiesSchema(value: unknown, schema: Record<string, unknown>): boolean {
  if (!jsonValueMatchesType(value, "object")) return false;
  const recordValue = value as Record<string, unknown>;
  const properties = isRecord(schema.properties) ? schema.properties : {};
  const propertyNames = Object.keys(properties);
  const normalizedProperties = new Map(propertyNames.map((property) => [normalizeToolName(property), property]));
  const required = Array.isArray(schema.required) ? schema.required.filter((item): item is string => typeof item === "string") : [];
  for (const requiredProperty of required) {
    const property = firstMatchingProperty([requiredProperty], propertyNames, normalizedProperties) ?? requiredProperty;
    if (!argumentValueSatisfiesSchema(recordValue[property], properties[property], true)) return false;
  }
  for (const [property, nestedValue] of Object.entries(recordValue)) {
    const propertyName = firstMatchingProperty([property], propertyNames, normalizedProperties);
    if (propertyName) {
      if (!argumentValueSatisfiesSchema(nestedValue, properties[propertyName], false)) return false;
      continue;
    }
    if (schema.additionalProperties === false) return false;
    if (isRecord(schema.additionalProperties) && !argumentValueSatisfiesSchema(nestedValue, schema.additionalProperties, false)) return false;
  }
  return true;
}

function arrayConstraintsApply(schema: Record<string, unknown>, value: unknown, types: string[]): boolean {
  if (schema.items === undefined && !Array.isArray(schema.prefixItems) && schema.minItems === undefined && schema.maxItems === undefined) return false;
  if (Array.isArray(value)) return true;
  return !types.length || types.includes("array");
}

function arrayValueSatisfiesSchema(value: unknown, schema: Record<string, unknown>): boolean {
  if (!Array.isArray(value)) return false;
  const minItems = typeof schema.minItems === "number" && Number.isFinite(schema.minItems) ? schema.minItems : undefined;
  const maxItems = typeof schema.maxItems === "number" && Number.isFinite(schema.maxItems) ? schema.maxItems : undefined;
  if (minItems !== undefined && value.length < minItems) return false;
  if (maxItems !== undefined && value.length > maxItems) return false;
  const prefixItems = Array.isArray(schema.prefixItems) ? schema.prefixItems : [];
  for (let index = 0; index < prefixItems.length && index < value.length; index += 1) {
    if (!argumentValueSatisfiesSchema(value[index], prefixItems[index], true)) return false;
  }
  if (schema.items === false && value.length > prefixItems.length) return false;
  if (isRecord(schema.items)) {
    for (let index = prefixItems.length; index < value.length; index += 1) {
      if (!argumentValueSatisfiesSchema(value[index], schema.items, true)) return false;
    }
  }
  return true;
}

export function schemaJsonTypes(schema: Record<string, unknown>): string[] {
  if (typeof schema.type === "string") return [schema.type];
  return Array.isArray(schema.type) ? schema.type.filter((item): item is string => typeof item === "string") : [];
}

function schemaAllowsJsonType(schema: Record<string, unknown>, type: string): boolean {
  const types = schemaJsonTypes(schema);
  return !types.length || types.includes(type);
}

function jsonValueMatchesType(value: unknown, type: string): boolean {
  switch (type) {
    case "string":
      return typeof value === "string";
    case "number":
      return typeof value === "number" && Number.isFinite(value);
    case "integer":
      return typeof value === "number" && Number.isInteger(value);
    case "boolean":
      return typeof value === "boolean";
    case "array":
      return Array.isArray(value);
    case "object":
      return isRecord(value) && !Array.isArray(value);
    case "null":
      return value === null;
    default:
      return true;
  }
}

function normalizeToolArgumentValue(
  value: unknown,
  targetProperty: string,
  tool: OpenAiToolSpec | undefined,
  context?: ToolCallContext,
  sourceProperty?: string
): unknown {
  if (typeof value === "number" && Number.isFinite(value) && toolPropertyPrefersSecondsTimeout(tool, targetProperty)) {
    return normalizeTimeoutForSecondsTool(value, sourceProperty);
  }
  if (typeof value !== "string") return value;
  if (!toolPropertyPrefersAbsolutePath(tool, targetProperty)) return value;
  return absolutizeToolPath(value, context);
}

function normalizeTimeoutForSecondsTool(value: number, sourceProperty?: string): number {
  const source = normalizeToolName(sourceProperty || "");
  if (["timeoutseconds", "seconds"].includes(source)) return value;
  if (["timeoutms", "timeoutmilliseconds", "milliseconds"].includes(source)) return Math.max(1, Math.ceil(value / 1000));
  return value >= 1000 ? Math.max(1, Math.ceil(value / 1000)) : value;
}

export function toolPropertyPrefersSecondsTimeout(tool: OpenAiToolSpec | undefined, property: string): boolean {
  const normalizedProperty = normalizeToolName(property);
  if (!["timeout", "timeoutseconds", "seconds"].includes(normalizedProperty)) return false;
  if (["timeoutseconds", "seconds"].includes(normalizedProperty)) return true;
  const schema = toolPropertySchema(tool, property);
  const description = isRecord(schema) && typeof schema.description === "string" ? schema.description.toLowerCase() : "";
  return /\bseconds?\b/.test(description) && !/\bmilliseconds?\b|\bms\b/.test(description);
}

function toolPropertyPrefersAbsolutePath(tool: OpenAiToolSpec | undefined, property: string): boolean {
  const schema = toolPropertySchema(tool, property);
  const description = isRecord(schema) && typeof schema.description === "string" ? schema.description.toLowerCase() : "";
  if (description.includes("absolute path")) return true;
  const normalizedProperty = normalizeToolName(property);
  const canonical = canonicalToolName(tool?.name || "");
  return ["read", "write", "edit", "delete"].includes(canonical) && ["filepath", "absolutepath"].includes(normalizedProperty);
}

function absolutizeToolPath(value: string, context?: ToolCallContext): string {
  const trimmed = value.trim();
  if (!trimmed || /^(?:[a-z][a-z0-9+.-]*:|\$)/i.test(trimmed)) return trimmed;
  if (trimmed === "~" || trimmed.startsWith("~/")) {
    const home = homeDirectoryFromContext(context);
    if (!home) return trimmed;
    return normalizePosixPath(trimmed === "~" ? home : `${home}/${trimmed.slice(2)}`);
  }
  if (trimmed.startsWith("/")) return normalizePosixPath(trimmed);
  const base = sanitizeContextPath(context?.workingDirectory);
  if (!base || !base.startsWith("/")) return trimmed;
  return normalizePosixPath(`${base.replace(/\/+$/, "")}/${trimmed}`);
}

function homeDirectoryFromContext(context?: ToolCallContext): string | undefined {
  const base = sanitizeContextPath(context?.workingDirectory);
  if (!base?.startsWith("/")) return undefined;
  return /^\/Users\/[^/]+/.exec(base)?.[0] ?? /^\/home\/[^/]+/.exec(base)?.[0];
}

function normalizePosixPath(value: string): string {
  if (!value.startsWith("/")) return value.replace(/\/{2,}/g, "/");
  const parts: string[] = [];
  for (const part of value.split("/")) {
    if (!part || part === ".") continue;
    if (part === "..") {
      parts.pop();
      continue;
    }
    parts.push(part);
  }
  return `/${parts.join("/")}`;
}

function patchStyleFileArguments(
  args: Record<string, unknown>,
  emittedCanonical: string,
  tool: OpenAiToolSpec | undefined,
  context?: ToolCallContext
): Record<string, unknown> | undefined {
  if (!["write", "edit", "delete"].includes(emittedCanonical)) return undefined;
  const schema = toolParameterSchema(tool);
  if (!schema.properties.length) return undefined;
  const normalizedProperties = new Map(schema.properties.map((property) => [normalizeToolName(property), property]));
  const patchKey = patchPropertyKey(tool, schema.properties, normalizedProperties);
  if (!patchKey) return undefined;
  const path = firstStringArg(args, ...pathCandidates(), "target_file", "targetFile");

  let patch: string | undefined;
  if (emittedCanonical === "write") {
    if (!path) return undefined;
    const content = firstStringArgAllowEmpty(args, ...fileContentCandidates());
    if (content === undefined) return undefined;
    patch = addFilePatch(path, content);
  } else if (emittedCanonical === "edit") {
    const patchContent = firstStringArgAllowEmpty(args, "patchContent", "patch_content", "patch", "diff", "unifiedDiff", "unified_diff");
    if (patchContent !== undefined) {
      patch = patchContent;
    } else {
      if (!path) return undefined;
      const oldText = firstStringArgAllowEmpty(args, ...oldTextCandidates());
      const newText = firstStringArgAllowEmpty(args, ...newTextCandidates());
      if (oldText === undefined || newText === undefined) return undefined;
      patch = updateFilePatch(path, oldText, newText);
    }
  } else {
    if (!path) return undefined;
    patch = deleteFilePatch(path);
  }

  const output: Record<string, unknown> = { [patchKey]: patch };
  const pathKey = firstMatchingProperty(pathCandidates(), schema.properties, normalizedProperties);
  if (path && pathKey) {
    output[pathKey] = normalizeToolArgumentValue(path, pathKey, tool, context);
  } else if (pathKey && schema.required.includes(pathKey)) {
    return undefined;
  }
  return output;
}

function patchStyleFileToolSupports(canonical: string, tool: OpenAiToolSpec): boolean {
  if (!["write", "edit", "delete"].includes(canonical)) return false;
  const schema = toolParameterSchema(tool);
  if (!schema.properties.length) return false;
  const normalizedProperties = new Map(schema.properties.map((property) => [normalizeToolName(property), property]));
  return Boolean(patchPropertyKey(tool, schema.properties, normalizedProperties));
}

function patchPropertyKey(
  tool: OpenAiToolSpec | undefined,
  properties: string[],
  normalizedProperties: Map<string, string>
): string | undefined {
  const direct = firstMatchingProperty(["patch", "diff", "unifiedDiff", "unified_diff"], properties, normalizedProperties);
  if (direct) return direct;
  const normalizedTool = normalizeToolName(tool?.name || "");
  if (!normalizedTool.includes("patch")) return undefined;
  return firstMatchingProperty(["input", "content", "text"], properties, normalizedProperties);
}

function addFilePatch(path: string, content: string): string {
  return [
    "*** Begin Patch",
    `*** Add File: ${path}`,
    ...patchLines(content, "+"),
    "*** End Patch"
  ].join("\n");
}

function updateFilePatch(path: string, oldText: string, newText: string): string {
  return [
    "*** Begin Patch",
    `*** Update File: ${path}`,
    "@@",
    ...patchLines(oldText, "-"),
    ...patchLines(newText, "+"),
    "*** End Patch"
  ].join("\n");
}

function deleteFilePatch(path: string): string {
  return [
    "*** Begin Patch",
    `*** Delete File: ${path}`,
    "*** End Patch"
  ].join("\n");
}

function patchLines(text: string, prefix: "+" | "-"): string[] {
  const lines = text.split(/\r?\n/);
  if (lines.length === 0) return [`${prefix}`];
  if (lines[lines.length - 1] === "") lines.pop();
  return (lines.length ? lines : [""]).map((line) => `${prefix}${line}`);
}

function resolveSpecificMCPTool(args: Record<string, unknown>, tools: OpenAiToolSpec[]): OpenAiToolSpec | undefined {
  const normalizedCandidates = new Set(mcpToolNameCandidates(args).map(normalizeToolName));
  if (!normalizedCandidates.size) return undefined;
  return tools.find((tool) => {
    const normalizedTool = normalizeToolName(tool.name);
    if (normalizedCandidates.has(normalizedTool)) return true;
    return Array.from(normalizedCandidates).some((candidate) => normalizedTool.endsWith(candidate));
  });
}

function mcpToolNameCandidates(args: Record<string, unknown>): string[] {
  const provider = firstStringArg(args, "providerIdentifier", "provider_identifier", "provider", "server", "serverName", "server_name");
  const toolName = firstStringArg(args, "toolName", "tool_name", "tool", "name");
  const candidates: string[] = [];
  if (toolName) candidates.push(toolName);
  if (toolName) {
    for (const providerName of mcpProviderNameVariants(provider)) {
      candidates.push(
        `${providerName}__${toolName}`,
        `${providerName}_${toolName}`,
        `mcp__${providerName}__${toolName}`,
        `mcp_${providerName}_${toolName}`
      );
    }
  }
  return candidates;
}

function mcpProviderNameVariants(provider: string | undefined): string[] {
  if (!provider?.trim()) return [];
  const variants: string[] = [];
  const append = (value: string | undefined) => {
    const trimmed = value?.trim();
    if (trimmed && !variants.includes(trimmed)) variants.push(trimmed);
  };
  append(provider);
  for (const separator of [":", "/", "\\", "."]) {
    append(provider.split(separator).filter(Boolean).pop());
  }
  for (const prefix of ["mcp__", "mcp_", "mcp-", "mcp:"]) {
    if (provider.toLowerCase().startsWith(prefix)) append(provider.slice(prefix.length));
  }
  return variants;
}

function normalizeMCPWrapperArguments(
  args: Record<string, unknown>,
  schema: ToolParameterSchemaShape
): Record<string, unknown> {
  if (!schema.properties.length) return args;
  const normalizedProperties = new Map(schema.properties.map((property) => [normalizeToolName(property), property]));
  const output: Record<string, unknown> = {};
  const serverKey = firstMatchingProperty(["serverName", "server", "provider", "providerIdentifier", "provider_identifier"], schema.properties, normalizedProperties);
  const toolKey = firstMatchingProperty(["toolName", "tool", "name", "tool_name"], schema.properties, normalizedProperties);
  const argsKey = firstMatchingProperty(["arguments", "args", "input", "params", "parameters"], schema.properties, normalizedProperties);
  const serverName = firstStringArg(args, "providerIdentifier", "provider_identifier", "provider", "server", "serverName", "server_name");
  const toolName = firstStringArg(args, "toolName", "tool_name", "tool", "name");
  const payload = mcpPayloadArguments(args);
  if (serverKey && serverName) output[serverKey] = serverName;
  if (toolKey && toolName) output[toolKey] = toolName;
  if (argsKey) output[argsKey] = payload;
  return Object.keys(output).length ? output : args;
}

function mcpPayloadArguments(args: Record<string, unknown>): Record<string, unknown> {
  return recordArgumentValue(firstArg(args, mcpPayloadCandidates())) ?? {};
}

function mcpPayloadCandidates(): string[] {
  return ["args", "arguments", "input", "params", "parameters", "payload", "data"];
}

function normalizeWrapperObjectArguments(
  args: Record<string, unknown>,
  tool: OpenAiToolSpec | undefined,
  emittedName: string,
  schema: ToolParameterSchemaShape,
  wrapperDepth: number,
  context?: ToolCallContext
): Record<string, unknown> | undefined {
  if (!tool || wrapperDepth > 1) return undefined;
  const wrapper = wrapperObjectArgumentProperty(tool, schema);
  if (!wrapper) return undefined;
  const nested = normalizeToolArguments(
    args,
    { name: tool.name, description: tool.description, parameters: wrapper.parameters },
    canonicalToolName(emittedName) === "mcp" && canonicalToolName(tool.name) !== "mcp" ? tool.name : emittedName,
    wrapperDepth + 1,
    context
  );
  return { [wrapper.key]: nested };
}

function wrapperObjectArgumentProperty(
  tool: OpenAiToolSpec | undefined,
  schema = toolParameterSchema(tool)
): { key: string; parameters: unknown } | undefined {
  if (!tool || !schema.properties.length) return undefined;
  const normalizedProperties = new Map(schema.properties.map((property) => [normalizeToolName(property), property]));
  for (const candidate of wrapperObjectPropertyCandidates()) {
    const key = firstMatchingProperty([candidate], schema.properties, normalizedProperties);
    if (!key) continue;
    const parameters = schema.propertySchemas[key];
    if (toolParameterSchemaFromValue(parameters).properties.length > 0) {
      return { key, parameters };
    }
  }
  return undefined;
}

function wrapperObjectPropertyCandidates(): string[] {
  return ["input", "args", "arguments", "params", "parameters", "payload", "data"];
}

export function toolParameterSchema(tool: OpenAiToolSpec | undefined): ToolParameterSchemaShape {
  return toolParameterSchemaFromValue(tool?.parameters);
}

function toolParameterSchemaFromValue(value: unknown, depth = 0, root: unknown = value, seenRefs: Set<string> = new Set()): ToolParameterSchemaShape {
  if (depth > 5) return emptyToolParameterSchema();
  const parameters = canonicalToolSchemaRecord(value, root, depth, seenRefs);
  if (!parameters) return emptyToolParameterSchema();

  const direct = directToolParameterSchema(parameters, root, depth, seenRefs);
  const allOf = composedToolSchemas(parameters.allOf)
    .map((schema) => toolParameterSchemaFromValue(schema, depth + 1, root, seenRefs));
  const variants = [
    ...composedToolSchemas(parameters.anyOf),
    ...composedToolSchemas(parameters.oneOf)
  ].map((schema) => toolParameterSchemaFromValue(schema, depth + 1, root, seenRefs));

  return mergeToolParameterSchemas(
    [
      direct,
      mergeToolParameterSchemas(allOf, "union"),
      mergeToolParameterSchemas(variants, "intersection")
    ],
    "union"
  );
}

function emptyToolParameterSchema(): ToolParameterSchemaShape {
  return {
    properties: [],
    required: [],
    allowAdditionalProperties: false,
    propertySchemas: {}
  };
}

function canonicalToolSchemaRecord(value: unknown, root: unknown, depth = 0, seenRefs: Set<string> = new Set()): Record<string, unknown> | undefined {
  if (depth > 5) return undefined;
  const dereferenced = dereferenceToolSchema(value, root, depth, seenRefs);
  if (!isRecord(dereferenced)) return undefined;
  if (!isRecord(dereferenced.properties)) {
    if (isRecord(dereferenced.schema)) return canonicalToolSchemaRecord(dereferenced.schema, root, depth + 1, seenRefs);
    if (isRecord(dereferenced.json_schema)) return canonicalToolSchemaRecord(dereferenced.json_schema, root, depth + 1, seenRefs);
  }
  return dereferenced;
}

function directToolParameterSchema(parameters: Record<string, unknown>, root: unknown, depth: number, seenRefs: Set<string>): ToolParameterSchemaShape {
  const properties = isRecord(parameters.properties) ? parameters.properties : undefined;
  const required = Array.isArray(parameters.required) ? parameters.required.filter((item): item is string => typeof item === "string") : [];
  const propertySchemas = properties
    ? Object.fromEntries(Object.entries(properties).map(([key, schema]) => [key, dereferenceToolSchema(schema, root, depth + 1, seenRefs)]))
    : {};
  return {
    properties: properties ? Object.keys(properties) : [],
    required,
    allowAdditionalProperties: parameters.additionalProperties === true || isRecord(parameters.additionalProperties),
    propertySchemas
  };
}

function composedToolSchemas(value: unknown): unknown[] {
  return Array.isArray(value) ? value : [];
}

function dereferenceToolSchema(value: unknown, root: unknown, depth = 0, seenRefs: Set<string> = new Set()): unknown {
  if (depth > 5 || !isRecord(value) || typeof value.$ref !== "string") return value;
  const ref = value.$ref.trim();
  if (!ref || seenRefs.has(ref)) return value;
  const target = localSchemaReference(root, ref);
  if (target === undefined || target === value) return value;
  return dereferenceToolSchema(target, root, depth + 1, new Set([...seenRefs, ref]));
}

function localSchemaReference(root: unknown, ref: string): unknown {
  if (!ref.startsWith("#")) return undefined;
  const direct = jsonPointerTarget(root, ref);
  if (direct !== undefined) return direct;
  if (!isRecord(root)) return undefined;
  return jsonPointerTarget(root.schema, ref) ?? jsonPointerTarget(root.json_schema, ref);
}

function jsonPointerTarget(root: unknown, ref: string): unknown {
  if (!ref.startsWith("#")) return undefined;
  if (ref === "#") return root;
  if (!ref.startsWith("#/")) return undefined;
  let current: unknown = root;
  for (const token of ref.slice(2).split("/").map(jsonPointerToken)) {
    if (Array.isArray(current)) {
      const index = Number(token);
      current = Number.isInteger(index) ? current[index] : undefined;
    } else if (isRecord(current)) {
      current = current[token];
    } else {
      return undefined;
    }
    if (current === undefined) return undefined;
  }
  return current;
}

function jsonPointerToken(value: string): string {
  return value.replace(/~1/g, "/").replace(/~0/g, "~");
}

function mergeToolParameterSchemas(shapes: ToolParameterSchemaShape[], requiredMode: "union" | "intersection"): ToolParameterSchemaShape {
  const useful = shapes.filter((shape) => shape.properties.length || shape.required.length || shape.allowAdditionalProperties);
  if (!useful.length) return emptyToolParameterSchema();
  const propertySchemas: Record<string, unknown> = {};
  const properties: string[] = [];
  for (const shape of useful) {
    for (const property of shape.properties) {
      if (!properties.includes(property)) properties.push(property);
      propertySchemas[property] = propertySchemas[property] === undefined
        ? shape.propertySchemas[property]
        : mergePropertySchemas(propertySchemas[property], shape.propertySchemas[property]);
    }
  }
  const required = requiredMode === "intersection"
    ? intersectRequiredProperties(useful.map((shape) => shape.required))
    : Array.from(new Set(useful.flatMap((shape) => shape.required)));
  return {
    properties,
    required,
    allowAdditionalProperties: useful.some((shape) => shape.allowAdditionalProperties),
    propertySchemas
  };
}

function mergePropertySchemas(left: unknown, right: unknown): unknown {
  if (!isRecord(left) || !isRecord(right)) return left ?? right;
  const merged: Record<string, unknown> = { ...right, ...left };
  const enumValues = unionStringArrays(
    left.enum,
    right.enum,
    left.const === undefined ? undefined : [left.const],
    right.const === undefined ? undefined : [right.const]
  );
  if (enumValues.length) {
    merged.enum = enumValues;
    if (enumValues.length > 1) delete merged.const;
  }
  if (merged.description === undefined && typeof right.description === "string") merged.description = right.description;
  return merged;
}

function unionStringArrays(...values: unknown[]): string[] {
  const output: string[] = [];
  for (const value of values) {
    if (!Array.isArray(value)) continue;
    for (const item of value) {
      if (typeof item === "string" && !output.includes(item)) output.push(item);
    }
  }
  return output;
}

function intersectRequiredProperties(requiredSets: string[][]): string[] {
  const nonEmpty = requiredSets.filter((required) => required.length > 0);
  if (!nonEmpty.length) return [];
  return nonEmpty[0].filter((property) => nonEmpty.every((required) => required.includes(property)));
}

function applyRequiredToolDefaults(
  output: Record<string, unknown>,
  required: string[],
  tool: OpenAiToolSpec | undefined,
  originalArgs: Record<string, unknown>
): Record<string, unknown> {
  if (!required.length) return output;
  const normalizedTool = normalizeToolName(tool?.name || "");
  const schema = toolParameterSchema(tool);
  const normalizedProperties = new Map(schema.properties.map((property) => [normalizeToolName(property), property]));
  const next = { ...output };
  if (isShellLikeTool(tool, originalArgs)) {
    const workdirKey = firstMatchingProperty(shellExplicitWorkdirCandidates(), schema.properties, normalizedProperties);
    if (workdirKey && required.includes(workdirKey) && !shouldIncludeOptionalPath(next[workdirKey])) {
      next[workdirKey] = ".";
    }
    const timeoutKey = firstMatchingProperty(timeoutCandidates(), schema.properties, normalizedProperties);
    if (timeoutKey && required.includes(timeoutKey) && next[timeoutKey] === undefined) {
      next[timeoutKey] = normalizeToolArgumentValue(120_000, timeoutKey, tool);
    }
    if (required.includes("description") && typeof next.description !== "string") {
      const command = commandLikeValue(next, tool) ?? firstStringArg(originalArgs, ...shellCommandCandidates());
      next.description = shellDescription(command);
    }
    const commandKey = commandLikeProperty(tool) ?? "command";
    if (required.includes(commandKey) && typeof next[commandKey] !== "string") {
      next[commandKey] = firstStringArg(originalArgs, ...shellCommandCandidates()) || "";
    }
  } else if (isGlobLikeToolName(normalizedTool)) {
    const requiredProperties = new Map(required.map((property) => [normalizeToolName(property), property]));
    const patternKey = firstMatchingProperty(globPatternCandidates(), required, requiredProperties);
    if (patternKey && typeof next[patternKey] !== "string") {
      next[patternKey] = firstStringArg(originalArgs, ...globPatternCandidates()) || "*";
    }
    const pathKey = firstMatchingProperty(globPathCandidates(), schema.properties, normalizedProperties);
    if (pathKey && required.includes(pathKey) && !shouldIncludeOptionalPath(next[pathKey])) {
      next[pathKey] = ".";
    }
  }
  return next;
}

function sanitizeNormalizedToolArguments(
  output: Record<string, unknown>,
  tool: OpenAiToolSpec | undefined,
  originalArgs: Record<string, unknown>
): Record<string, unknown> {
  if (!isShellLikeTool(tool, originalArgs)) return output;
  const next = { ...output };
  const schema = toolParameterSchema(tool);
  const required = new Set(schema.required);
  const normalizedProperties = new Map(schema.properties.map((property) => [normalizeToolName(property), property]));
  const seen = new Set<string>();
  for (const candidate of shellExplicitWorkdirCandidates()) {
    const key = firstMatchingProperty([candidate], schema.properties, normalizedProperties) ?? candidate;
    if (seen.has(key)) continue;
    seen.add(key);
    if (!isSyntheticSdkWorkingDirectory(next[key])) continue;
    if (required.has(key)) next[key] = ".";
    else delete next[key];
  }
  const commandKey = commandLikeProperty(tool) ?? "command";
  const command = typeof next[commandKey] === "string" ? next[commandKey] : firstStringArg(originalArgs, ...shellCommandCandidates());
  if (typeof command === "string" && shouldBackgroundShellCommand(command)) {
    next[commandKey] = backgroundShellCommand(command);
    if (typeof next.description === "string") {
      next.description = `Starts background process: ${next.description}`;
    }
  }
  return next;
}

function isShellLikeTool(tool: OpenAiToolSpec | undefined, originalArgs: Record<string, unknown>): boolean {
  const normalizedTool = normalizeToolName(tool?.name || "");
  if (["bash", "shell", "terminal"].includes(normalizedTool) || canonicalToolName(tool?.name || "") === "shell") return true;
  return Boolean(commandLikeProperty(tool) && firstStringArg(originalArgs, ...shellCommandCandidates()));
}

function commandLikeProperty(tool: OpenAiToolSpec | undefined): string | undefined {
  const schema = toolParameterSchema(tool);
  if (!schema.properties.length) return undefined;
  const normalizedProperties = new Map(schema.properties.map((property) => [normalizeToolName(property), property]));
  return firstMatchingProperty(shellCommandCandidates(), schema.properties, normalizedProperties);
}

function commandLikeValue(output: Record<string, unknown>, tool: OpenAiToolSpec | undefined): unknown {
  const commandKey = commandLikeProperty(tool);
  return commandKey ? output[commandKey] : output.command;
}

function isSyntheticSdkWorkingDirectory(value: unknown): boolean {
  return typeof value === "string" && ["", ".", "/workspace", "workspace"].includes(value.trim());
}

function shellDescription(command: unknown): string {
  if (typeof command !== "string" || !command.trim()) return "Runs shell command";
  const first = command.trim().split(/\s+/).slice(0, 5).join(" ");
  return `Runs ${first}`;
}

function shouldBackgroundShellCommand(command: string): boolean {
  const text = command.trim().toLowerCase();
  if (!text || isAlreadyBackgroundedShellCommand(text)) return false;
  if (/\bpython(?:3(?:\.\d+)?)?\s+-m\s+http\.server\b/.test(text)) return true;
  if (/\b(?:npm|pnpm|yarn|bun)\s+(?:run\s+)?(?:dev|serve|preview)\b/.test(text)) return true;
  if (/\b(?:npx|bunx)\s+(?:vite|next|nuxt|astro|webpack-dev-server)\b/.test(text)) return true;
  if (/\b(?:vite|next|nuxt|astro|webpack-dev-server)\b/.test(text) && /\b(?:--host|--port|localhost|127\.0\.0\.1|0\.0\.0\.0)\b/.test(text)) {
    return true;
  }
  return /\b(?:uvicorn|gunicorn|flask\s+run|php\s+-s)\b/.test(text);
}

function isAlreadyBackgroundedShellCommand(command: string): boolean {
  return /(^|[\s;&|])(?:nohup|setsid|tmux|screen)\b/.test(command) || /(^|[^&])&\s*(?:$|[;|])/.test(command) || /\bdisown\b|\$!/.test(command);
}

function backgroundShellCommand(command: string): string {
  const logPath = `/tmp/opencode-background-${hashString(command)}.log`;
  return `nohup sh -lc ${shellQuote(command)} > ${shellQuote(logPath)} 2>&1 & echo "Started background process pid=$! log=${logPath}"`;
}

function shellQuote(value: string): string {
  return `'${value.replace(/'/g, "'\\''")}'`;
}

function hashString(value: string): string {
  let hash = 0x811c9dc5;
  for (let index = 0; index < value.length; index += 1) {
    hash ^= value.charCodeAt(index);
    hash = Math.imul(hash, 0x01000193);
  }
  return (hash >>> 0).toString(16).padStart(8, "0");
}

function expandToolArguments(args: Record<string, unknown>): Record<string, unknown> {
  const output: Record<string, unknown> = {};
  for (const [key, value] of Object.entries(args)) {
    const normalized = normalizeToolName(key);
    const nested = recordArgumentValue(value);
    if (nested && ["arguments", "args", "input", "parameters", "params"].includes(normalized)) {
      Object.assign(output, expandToolArguments(nested));
      continue;
    }
    if (nested && normalized === "targeting") {
      Object.assign(output, expandToolArguments(nested));
      continue;
    }
    output[key] = value;
  }
  return output;
}

function recordArgumentValue(value: unknown): Record<string, unknown> | null {
  if (isRecord(value)) return value;
  if (typeof value !== "string" || !value.trim().startsWith("{")) return null;
  try {
    const parsed = JSON.parse(value) as unknown;
    return isRecord(parsed) ? parsed : null;
  } catch {
    return null;
  }
}

function mapToolArgument(
  key: string,
  properties: string[],
  normalizedProperties: Map<string, string>,
  toolName: string | undefined
): { target: string; priority: number } | null {
  const exact = properties.includes(key) ? key : normalizedProperties.get(normalizeToolName(key));
  if (exact) return { target: exact, priority: 100 };
  return aliasToolArgument(key, properties, normalizedProperties, toolName);
}

function aliasToolArgument(
  key: string,
  properties: string[],
  normalizedProperties: Map<string, string>,
  toolName: string | undefined
): { target: string; priority: number } | null {
  const normalized = normalizeToolName(key);
  const rules = [...toolSpecificArgumentAliases(normalizeToolName(toolName || ""), normalized), ...commonArgumentAliases(normalized)];
  for (const rule of rules) {
    const target = firstMatchingProperty(rule.candidates, properties, normalizedProperties);
    if (target) return { target, priority: rule.priority };
  }
  return null;
}

export function firstMatchingProperty(
  candidates: string[],
  properties: string[],
  normalizedProperties: Map<string, string>
): string | undefined {
  for (const candidate of candidates) {
    if (properties.includes(candidate)) return candidate;
    const normalized = normalizedProperties.get(normalizeToolName(candidate));
    if (normalized) return normalized;
  }
  return undefined;
}

function commonArgumentAliases(normalized: string): Array<{ candidates: string[]; priority: number }> {
  const aliases: Record<string, Array<{ candidates: string[]; priority: number }>> = {
    absolutepath: [{ candidates: pathCandidates(), priority: 80 }],
    commandline: [{ candidates: shellCommandCandidates(), priority: 80 }],
    contents: [{ candidates: [...fileContentCandidates(), "newString"], priority: 70 }],
    command: [{ candidates: shellCommandCandidates(), priority: 90 }],
    shellcommand: [{ candidates: shellCommandCandidates(), priority: 95 }],
    code: [{ candidates: shellCommandCandidates(), priority: 60 }],
    cwd: [{ candidates: shellWorkdirCandidates(), priority: 45 }],
    directory: [{ candidates: [...shellWorkdirCandidates(), ...globPathCandidates()], priority: 45 }],
    filetext: [{ candidates: [...fileContentCandidates(), "newString"], priority: 95 }],
    filepath: [{ candidates: pathCandidates(), priority: 90 }],
    filename: [{ candidates: pathCandidates(), priority: 75 }],
    fileglob: [{ candidates: globPatternCandidates(), priority: 90 }],
    filepattern: [{ candidates: globPatternCandidates(), priority: 90 }],
    glob: [{ candidates: globPatternCandidates(), priority: 85 }],
    globpattern: [{ candidates: globPatternCandidates(), priority: 95 }],
    includepattern: [{ candidates: globPatternCandidates(), priority: 80 }],
    include: [{ candidates: globPatternCandidates(), priority: 70 }],
    literal: [{ candidates: ["literal", "fixedString", "fixed_string"], priority: 90 }],
    newcontents: [{ candidates: [...newTextCandidates(), ...fileContentCandidates()], priority: 85 }],
    newstring: [{ candidates: newTextCandidates(), priority: 95 }],
    newtext: [{ candidates: [...newTextCandidates(), "text"], priority: 85 }],
    oldcontents: [{ candidates: [...oldTextCandidates(), "text"], priority: 80 }],
    oldstring: [{ candidates: oldTextCandidates(), priority: 95 }],
    oldtext: [{ candidates: [...oldTextCandidates(), "text"], priority: 85 }],
    pattern: [{ candidates: ["pattern", "query", "regex", "search"], priority: 80 }],
    query: [{ candidates: ["query", "pattern", "search", "prompt"], priority: 80 }],
    regex: [{ candidates: ["pattern", "regex", "query"], priority: 75 }],
    replacement: [{ candidates: newTextCandidates(), priority: 85 }],
    replacewith: [{ candidates: newTextCandidates(), priority: 90 }],
    script: [{ candidates: shellCommandCandidates(), priority: 75 }],
    search: [{ candidates: ["pattern", "query", "oldString", "search"], priority: 70 }],
    searchstring: [{ candidates: ["pattern", "query", "oldString", "search"], priority: 80 }],
    searchpath: [{ candidates: globPathCandidates(), priority: 80 }],
    targetdirectory: [{ candidates: globPathCandidates(), priority: 55 }],
    target: [{ candidates: pathCandidates(), priority: 80 }],
    targetpath: [{ candidates: pathCandidates(), priority: 90 }],
    targetfile: [{ candidates: pathCandidates(), priority: 90 }],
    targeting: [{ candidates: ["path", "directory", "cwd", "pattern", "filePath"], priority: 45 }],
    timeout: [{ candidates: timeoutCandidates(), priority: 90 }],
    timeoutms: [{ candidates: timeoutCandidates(), priority: 95 }],
    timeoutmilliseconds: [{ candidates: timeoutCandidates(), priority: 95 }],
    timeoutseconds: [{ candidates: timeoutCandidates(), priority: 95 }],
    seconds: [{ candidates: timeoutCandidates(), priority: 80 }],
    url: [{ candidates: ["url", "uri", "href"], priority: 90 }]
  };
  if (normalized === "workingdirectory" || normalized === "workingdir") return [{ candidates: shellWorkdirCandidates(), priority: 90 }];
  if (normalized === "cmd") return [{ candidates: shellCommandCandidates(), priority: 95 }];
  if (normalized === "path") return [{ candidates: ["filePath", "path", "directory", "cwd", "pattern"], priority: 75 }];
  if (normalized === "prompt") return [{ candidates: ["prompt", "description", "instructions", "query"], priority: 80 }];
  if (normalized === "tasks") return [{ candidates: ["todos", "tasks", "items"], priority: 75 }];
  if (normalized === "todo" || normalized === "items") return [{ candidates: ["todos", "items", "tasks"], priority: 70 }];
  return aliases[normalized] ?? [];
}

function toolSpecificArgumentAliases(tool: string, normalized: string): Array<{ candidates: string[]; priority: number }> {
  if (isGlobLikeToolName(tool)) {
    if (["globpattern", "fileglob", "filepattern", "includepattern", "glob", "include", "pattern", "query"].includes(normalized)) {
      return [{ candidates: globPatternCandidates(), priority: 98 }];
    }
    if (["targeting", "targetdirectory", "searchpath", "basepath", "root", "rootdir", "cwd", "directory", "path"].includes(normalized)) {
      return [{ candidates: globPathCandidates(), priority: 40 }];
    }
  }
  if (["grep", "search", "searchfiles"].includes(tool)) {
    if (["query", "search", "searchstring", "regex", "pattern"].includes(normalized)) {
      return [{ candidates: ["pattern", "query", "regex", "search"], priority: 95 }];
    }
    if (["globpattern", "glob", "include"].includes(normalized)) {
      return [{ candidates: ["include", "glob", "files", "pattern"], priority: 75 }];
    }
    if (["caseinsensitive", "ignorecase"].includes(normalized)) {
      return [{ candidates: ["ignoreCase", "ignore_case", "caseInsensitive", "case_insensitive"], priority: 95 }];
    }
    if (["literal", "fixedstring"].includes(normalized)) {
      return [{ candidates: ["literal", "fixedString", "fixed_string"], priority: 95 }];
    }
    if (["headlimit", "limit", "maxresults", "maxresult"].includes(normalized)) {
      return [{ candidates: ["limit", "headLimit", "head_limit", "maxResults", "max_results"], priority: 90 }];
    }
    if (["context", "contextlines"].includes(normalized)) {
      return [{ candidates: ["context", "contextLines", "context_lines"], priority: 90 }];
    }
    if (["contextbefore", "beforecontext"].includes(normalized)) {
      return [{ candidates: ["contextBefore", "context_before", "beforeContext", "before_context"], priority: 90 }];
    }
    if (["contextafter", "aftercontext"].includes(normalized)) {
      return [{ candidates: ["contextAfter", "context_after", "afterContext", "after_context"], priority: 90 }];
    }
  }
  if (["read", "readfile", "openfile"].includes(tool)) {
    if (["targeting", "target", "targetpath", "targetfile", "filepath", "absolutepath", "relativepath", "path", "file"].includes(normalized)) {
      return [{ candidates: pathCandidates(), priority: 95 }];
    }
  }
  if (["write", "writefile", "createfile"].includes(tool)) {
    if (["targeting", "target", "targetpath", "targetfile", "filepath", "absolutepath", "relativepath", "path", "file"].includes(normalized)) {
      return [{ candidates: pathCandidates(), priority: 95 }];
    }
    if (["newcontents", "contents", "content", "text", "body", "data", "value"].includes(normalized)) {
      return [{ candidates: fileContentCandidates(), priority: 95 }];
    }
  }
  if (["edit", "editfile", "replacefile", "searchreplace"].includes(tool)) {
    if (["targeting", "target", "targetpath", "targetfile", "filepath", "absolutepath", "relativepath", "path", "file"].includes(normalized)) {
      return [{ candidates: pathCandidates(), priority: 95 }];
    }
    if (["oldstring", "oldtext", "oldcontents", "search", "searchstring", "find", "findtext"].includes(normalized)) {
      return [{ candidates: oldTextCandidates(), priority: 95 }];
    }
    if (["newstring", "newtext", "newcontents", "replacement", "replace", "replacewith", "content"].includes(normalized)) {
      return [{ candidates: newTextCandidates(), priority: 95 }];
    }
  }
  if (["bash", "shell", "terminal", "runterminalcmd"].includes(tool)) {
    if (["cmd", "commandline", "command", "script", "shellcommand", "code"].includes(normalized)) {
      return [{ candidates: shellCommandCandidates(), priority: 95 }];
    }
    if (["workingdirectory", "workingdir", "cwd", "directory", "dir", "path", "workdir", "projectroot"].includes(normalized)) {
      return [{ candidates: shellWorkdirCandidates(), priority: 95 }];
    }
    if (["timeout", "timeoutms", "timeoutmilliseconds", "timeoutseconds", "seconds"].includes(normalized)) {
      return [{ candidates: timeoutCandidates(), priority: 95 }];
    }
  }
  if (["webfetch", "fetch", "web"].includes(tool)) {
    if (["url", "uri", "href"].includes(normalized)) return [{ candidates: ["url", "uri", "href"], priority: 95 }];
    if (["prompt", "query", "instructions"].includes(normalized)) {
      return [{ candidates: ["prompt", "query", "instructions"], priority: 90 }];
    }
  }
  if (["todowrite", "todo"].includes(tool) && ["todos", "tasks", "items"].includes(normalized)) {
    return [{ candidates: ["todos", "tasks", "items"], priority: 95 }];
  }
  if (tool === "task") {
    if (["prompt", "instructions", "query"].includes(normalized)) {
      return [{ candidates: ["prompt", "description", "instructions"], priority: 90 }];
    }
    if (["subagenttype", "agent", "agenttype"].includes(normalized)) {
      return [{ candidates: ["subagent_type", "subagentType", "agent"], priority: 90 }];
    }
  }
  return [];
}

function toolNameAliases(normalized: string): string[] {
  const aliases: Record<string, string[]> = {
    createfile: ["write"],
    editfile: ["edit"],
    fileglob: ["glob", "find"],
    filesearch: ["glob", "grep", "find"],
    find: ["glob"],
    findfile: ["glob"],
    findfiles: ["glob", "find"],
    openfile: ["read"],
    readfile: ["read"],
    replacefile: ["edit"],
    runterminalcmd: ["bash", "shell"],
    shellcommand: ["bash", "shell"],
    shell: ["bash"],
    searchfiles: ["grep", "glob"],
    searchreplace: ["edit"],
    terminal: ["bash", "shell"],
    ls: ["list"],
    list: ["ls"],
    mcp: ["callmcptool"],
    writefile: ["write"]
  };
  return aliases[normalized] ?? [];
}
