import type { CursorImage } from "./types.ts";
import type { CursorPrompt } from "./types.ts";
import type { CursorUsage } from "./cursor.ts";
import { HttpError } from "./http.ts";
import { encodeSse } from "./sse.ts";
import { firstStringArgAllowEmpty } from "./tools/tool-arguments.ts";
import { parseToolCallArguments, rememberOpenCodeToolCalls, sdkToolResultFeedback } from "./tools/tool-calls.ts";
import { appendNativeToolChoice } from "./tools/tool-inventory.ts";
import type { OpenAiToolCall, OpenAiToolSpec, ToolCallContext } from "./tools/shared.ts";
import { estimateTokens, expectArray, expectRecord, includeStreamUsage, integerOrNull, isRecord, normalizeToolName, numberOrNull, sanitizeContextPath } from "./tools/shared.ts";
export { toOpenAiToolCalls } from "./tools/tool-calls.ts";
export { toolCallRetryHint } from "./tools/tool-inventory.ts";
export type { OpenAiToolCall, OpenAiToolSpec, ToolCallContext } from "./tools/shared.ts";

export type ApiKind = "chat" | "responses";

export interface PreparedRequest {
  model: string;
  cursorModel?: { id: string };
  prompt: CursorPrompt;
  systemPrompt?: string;
  stream: boolean;
  includeUsage: boolean;
  promptChars: number;
  responseMetadata: Record<string, unknown>;
  tools: OpenAiToolSpec[];
  previousResponseId?: string;
  responseInputItems?: unknown[];
  trajectoryUserInputs?: string[];
  agentContext?: ResponsesAgentContextSource;
  toolContext?: ToolCallContext;
}

export interface ResponsesAgentContextSource {
  bootstrap: string;
  transcriptItems: Array<{
    value: unknown;
    offset: number;
    imageCount: number;
  }>;
  transcriptEndOffset: number;
  promptTextChars: number;
}

export interface CursorSdkToolResult {
  callId?: string;
  output: unknown;
  images?: CursorImage[];
  isError?: boolean;
}

export interface ResponsesToolContinuation {
  results: CursorSdkToolResult[];
  followUpInput: unknown[];
  supersedePendingRun: boolean;
  supersedingTurnAborted: boolean;
  supersededToolCallIds: string[];
}

export function responseToolResults(body: unknown): CursorSdkToolResult[] {
  return responseToolContinuation(body).results;
}

export function responseToolContinuation(
  body: unknown,
  options: { previousOutput?: unknown[]; previousInputItems?: unknown[] } = {}
): ResponsesToolContinuation {
  const rawInput = (body as { input?: unknown } | null)?.input;
  if (rawInput === undefined || rawInput === null) {
    return {
      results: [],
      followUpInput: [],
      supersedePendingRun: false,
      supersedingTurnAborted: false,
      supersededToolCallIds: []
    };
  }
  const rawItems = responseInputArray(rawInput);
  const input = responseInputArray(responseInputWithPrevious(rawItems, options));
  let lastToolCall = -1;
  let lastUser = -1;
  for (const [index, item] of input.entries()) {
    if (isResponseToolCall(item)) lastToolCall = index;
    if (isResponseUserMessage(item)) lastUser = index;
  }
  if (lastToolCall >= 0 && lastUser > lastToolCall) {
    let firstFollowUpUser = lastToolCall + 1;
    while (firstFollowUpUser <= lastUser && !isResponseUserMessage(input[firstFollowUpUser])) {
      firstFollowUpUser += 1;
    }
    let batchStart = lastToolCall;
    while (batchStart > 0) {
      const previousItem = input[batchStart - 1];
      if (isResponseUserMessage(previousItem) || isResponseToolOutput(previousItem)) break;
      batchStart -= 1;
    }
    const callIds = input
      .slice(batchStart, lastToolCall + 1)
      .filter(isResponseToolCall)
      .map((item) => typeof item.call_id === "string" ? item.call_id.trim() : "")
      .filter((callId): callId is string => Boolean(callId));
    const supersededToolCallIds = [...new Set(callIds)];
    const supersededCallIdSet = new Set(supersededToolCallIds);
    let lastAssistant = -1;
    let lastMatchingToolOutput = -1;
    let lastTurnAbortedMarker = -1;
    for (let index = lastToolCall + 1; index < firstFollowUpUser; index += 1) {
      if (isResponseAssistantMessage(input[index])) lastAssistant = index;
      const result = responseToolResult(input[index]);
      if (result?.callId && supersededCallIdSet.has(result.callId)) lastMatchingToolOutput = index;
      if (isResponseTurnAbortedMarker(input[index])) lastTurnAbortedMarker = index;
    }
    if (
      lastAssistant >= 0
      && lastAssistant > lastMatchingToolOutput
      && lastTurnAbortedMarker < lastAssistant
    ) {
      return {
        results: [],
        followUpInput: [],
        supersedePendingRun: false,
        supersedingTurnAborted: false,
        supersededToolCallIds: []
      };
    }
    if (supersededToolCallIds.length > 0) {
      const results = input
        .slice(batchStart, firstFollowUpUser)
        .flatMap((item) => {
          const result = responseToolResult(item);
          return result?.callId && supersededCallIdSet.has(result.callId) ? [result] : [];
        });
      let boundary = lastToolCall;
      for (let index = lastToolCall + 1; index < firstFollowUpUser; index += 1) {
        if (isResponseToolOutput(input[index])) boundary = index;
      }
      return {
        results,
        followUpInput: input.slice(boundary + 1),
        supersedePendingRun: true,
        supersedingTurnAborted: lastTurnAbortedMarker >= 0,
        supersededToolCallIds
      };
    }
  }

  const results: CursorSdkToolResult[] = [];
  let index = rawItems.length - 1;
  while (index >= 0) {
    const item = rawItems[index];
    if (!isRecord(item)) break;
    if (item.role !== "system" && item.role !== "developer") break;
    index -= 1;
  }
  for (; index >= 0; index -= 1) {
    const result = responseToolResult(rawItems[index]);
    if (!result) break;
    results.push(result);
  }
  results.reverse();
  return {
    results,
    followUpInput: [],
    supersedePendingRun: false,
    supersedingTurnAborted: false,
    supersededToolCallIds: []
  };
}

function responseToolResult(item: unknown): CursorSdkToolResult | undefined {
  if (!isResponseToolOutput(item)) return undefined;
  const content = contentToTextAndImages(item.output, "tool");
  return {
    callId: typeof item.call_id === "string" ? item.call_id : undefined,
    output: content.images.length ? content.text : item.output,
    ...(content.images.length ? { images: content.images } : {}),
    isError: item.type === "custom_tool_call_output" && item.is_error === true
  };
}

function isResponseToolCall(item: unknown): item is Record<string, unknown> {
  return isRecord(item) && (item.type === "function_call" || item.type === "custom_tool_call");
}

function isResponseToolOutput(item: unknown): item is Record<string, unknown> {
  return isRecord(item) && (item.type === "function_call_output" || item.type === "custom_tool_call_output");
}

function isResponseUserMessage(item: unknown): boolean {
  return typeof item === "string"
    || (isRecord(item) && item.role === "user" && (item.type === undefined || item.type === "message"));
}

function isResponseAssistantMessage(item: unknown): boolean {
  return isRecord(item)
    && item.role === "assistant"
    && (item.type === undefined || item.type === "message");
}

function isResponseTurnAbortedMarker(item: unknown): boolean {
  return isRecord(item)
    && item.role === "developer"
    && responseInputText(item.content).includes("<turn_aborted>");
}

export function prepareResponsesFollowUpPrompt(
  body: unknown,
  cursorModel: { id: string } | undefined,
  followUpInput: unknown[]
): CursorPrompt | undefined {
  if (followUpInput.length === 0) return undefined;
  const prepared = prepareResponsesRequest({
    ...expectRecord(body, "body"),
    input: followUpInput,
    stream: false
  }, cursorModel);
  return {
    ...prepared.prompt,
    text: `INPUT:\n${prepared.prompt.text.slice(prepared.agentContext!.bootstrap.length)}`
  };
}

export function responseToolResultsCanReplay(
  body: unknown,
  options: { previousOutput?: unknown[]; previousInputItems?: unknown[] } = {}
): boolean {
  const results = responseToolResults(body);
  const resultCallIds = results
    .map((result) => result.callId?.trim())
    .filter((callId): callId is string => Boolean(callId));
  if (!results.length || resultCallIds.length !== results.length || new Set(resultCallIds).size !== resultCallIds.length) {
    return false;
  }

  const input = responseInputArray(responseInputWithPrevious(
    (body as { input?: unknown } | null)?.input,
    options
  ));
  const callIndexes = new Map<string, number[]>();
  const outputIndexes = new Map<string, number[]>();
  for (const [index, item] of input.entries()) {
    if (!isRecord(item)) continue;
    const callId = typeof item.call_id === "string" ? item.call_id.trim() : "";
    if (!callId) continue;
    if (item.type === "function_call" || item.type === "custom_tool_call") {
      callIndexes.set(callId, [...(callIndexes.get(callId) ?? []), index]);
    } else if (item.type === "function_call_output" || item.type === "custom_tool_call_output") {
      outputIndexes.set(callId, [...(outputIndexes.get(callId) ?? []), index]);
    }
  }

  return resultCallIds.every((callId) => {
    const matchingCalls = callIndexes.get(callId) ?? [];
    const matchingOutputs = outputIndexes.get(callId) ?? [];
    return matchingCalls.length === 1 && matchingOutputs.length === 1 && matchingCalls[0] < matchingOutputs[0];
  });
}

interface CursorModelPricing {
  input: number;
  output: number;
  source: string;
}

const CURSOR_COMPOSER_2_5_PRICING_SOURCE = "https://cursor.com/changelog/composer-2-5";
const CURSOR_MODEL_PRICING: Record<string, CursorModelPricing> = {
  default: { input: 0.5, output: 2.5, source: CURSOR_COMPOSER_2_5_PRICING_SOURCE },
  auto: { input: 0.5, output: 2.5, source: CURSOR_COMPOSER_2_5_PRICING_SOURCE },
  "composer-latest": { input: 0.5, output: 2.5, source: CURSOR_COMPOSER_2_5_PRICING_SOURCE },
  "composer-2.5": { input: 0.5, output: 2.5, source: CURSOR_COMPOSER_2_5_PRICING_SOURCE },
  "composer-2.5-sdk": { input: 0.5, output: 2.5, source: CURSOR_COMPOSER_2_5_PRICING_SOURCE },
  "composer-2-5": { input: 0.5, output: 2.5, source: CURSOR_COMPOSER_2_5_PRICING_SOURCE },
  "composer-2.5-fast": { input: 3, output: 15, source: CURSOR_COMPOSER_2_5_PRICING_SOURCE },
  "composer-2-5-fast": { input: 3, output: 15, source: CURSOR_COMPOSER_2_5_PRICING_SOURCE }
};

const SYSTEM_DIRECTIVE = [
  "You are serving an OpenAI-compatible API request through Cursor Composer.",
  "Answer the user directly in chat style.",
  "Do not modify files, run terminal commands, open pull requests, or use coding-agent workflow unless the user explicitly asks for code as text.",
  "Return only the final answer content."
].join("\n");

const TOOL_SYSTEM_DIRECTIVE = [
  "You are serving an OpenAI-compatible API request through Cursor Composer.",
  "This request is already in Agent mode because the client provided executable tools.",
  "Client tools are registered natively with Cursor SDK. Call the exact provided tool name when local work is required.",
  "Answer directly only when no tool is needed.",
  "Do not emit duplicate tool calls. Call each required operation once, then continue after the client returns the tool result.",
  "Never claim that tools are unavailable. Never tell the user to switch modes."
].join("\n");

const AGENT_SYSTEM_DIRECTIVE = [
  "You are serving an OpenAI-compatible API request through Cursor Composer.",
  "This request is already in Agent mode.",
  "Answer directly when no tool is needed.",
  "Never tell the user to switch modes."
].join("\n");

const RESPONSES_TOOL_SYSTEM_DIRECTIVE = [
  "You are serving an OpenAI Responses API request through Cursor Composer.",
  "The client owns local tool execution. When local inspection, shell commands, or file changes are needed, request a tool call and wait for its returned output.",
  "Client tools are registered natively with Cursor SDK. Call the exact provided tool name directly.",
  "Do not claim that you created, edited, inspected, or ran anything locally unless you emitted a function_call and received a function_call_output confirming it.",
  "When starting a dev server or other long-running watcher, start it in the background with output redirected and return immediately.",
  "Do not say that agent mode or tools are unavailable."
].join("\n");

export function prepareChatRequest(body: unknown, cursorModel: { id: string } | undefined, options: { forceAgentMode?: boolean } = {}): PreparedRequest {
  const record = expectRecord(body, "body");
  const messages = expectArray(record.messages, "messages");
  validateCommonUnsupported(record);
  if (record.functions !== undefined) {
    throw new HttpError("Legacy function calling is not supported by this adapter.", 400, "unsupported_parameter", "functions");
  }

  const tools = record.tool_choice === "none" ? [] : parseChatTools(record.tools);
  const toolContext = toolCallContextFromMessages(messages);
  const agentMode = options.forceAgentMode === true || tools.length > 0;
  const model = typeof record.model === "string" && record.model.trim() ? record.model.trim() : "composer-2.5";
  const transcript: string[] = [tools.length ? TOOL_SYSTEM_DIRECTIVE : agentMode ? AGENT_SYSTEM_DIRECTIVE : SYSTEM_DIRECTIVE];
  appendNativeToolChoice(transcript, tools, record.tool_choice);
  transcript.push("", "Conversation:");
  const images: CursorImage[] = [];
  for (const message of messages) {
    const item = expectRecord(message, "messages[]");
    const role = typeof item.role === "string" ? item.role : "user";
    const { text, images: messageImages } = contentToTextAndImages(item.content, role);
    images.push(...messageImages);
    if (role === "tool") {
      const toolCallId = typeof item.tool_call_id === "string" ? item.tool_call_id : "";
      const toolName = typeof item.name === "string" ? item.name : "";
      const label = [toolName ? `name=${toolName}` : "", toolCallId ? `tool_call_id=${toolCallId}` : ""].filter(Boolean).join(" ");
      transcript.push(`TOOL RESULT${label ? ` (${label})` : ""}: ${text || "[empty]"}`);
    } else {
      transcript.push(`${role.toUpperCase()}: ${text || "[empty]"}`);
    }
    if (Array.isArray(item.tool_calls)) {
      transcript.push(`${role.toUpperCase()} TOOL_CALLS: ${JSON.stringify(item.tool_calls)}`);
    }
  }
  appendChatOptions(transcript, record);
  const text = transcript.join("\n");
  return {
    model,
    cursorModel,
    prompt: { text, mode: agentMode ? "agent" : "ask", ...(images.length ? { images } : {}) },
    stream: record.stream === true,
    includeUsage: includeStreamUsage(record),
    promptChars: text.length,
    responseMetadata: {
      temperature: numberOrNull(record.temperature),
      top_p: numberOrNull(record.top_p)
    },
    tools,
    toolContext
  };
}

export function prepareOpencodeSdkChatRequest(body: unknown, cursorModel: { id: string } | undefined): PreparedRequest {
  const record = expectRecord(body, "body");
  const messages = expectArray(record.messages, "messages");
  validateCommonUnsupported(record);
  if (record.functions !== undefined) {
    throw new HttpError("Legacy function calling is not supported by this adapter.", 400, "unsupported_parameter", "functions");
  }

  const tools = record.tool_choice === "none" ? [] : parseChatTools(record.tools);
  const toolContext = toolCallContextFromMessages(messages);
  const model = typeof record.model === "string" && record.model.trim() ? record.model.trim() : "composer-2.5";
  const transcript: string[] = [
    "You are running through an SDK-compatible OpenCode harness.",
    "OpenCode owns local tool execution. When local inspection, shell commands, or file changes are needed, request a tool call and wait for the tool result.",
    "When the conversation includes LOCAL OPENCODE TOOL RESULT records, treat them as completed SDK tool_call results for your previous tool requests and continue from those results.",
    "Client tools are registered natively with Cursor SDK. Call the exact provided tool name when local work is required.",
    "For creating new files when no specific client tool is requested, request write calls with both path and fileText. Do not use edit for new files or emit edit calls without complete replacement details.",
    "For project scaffolding when no specific client tool is requested, prefer shell with a complete command that creates files using heredocs, installs dependencies, and runs tests; shell requires the command argument.",
    "When starting a dev server or other long-running watcher, start it in the background with output redirected and return immediately; do not request a foreground server command.",
    "Do not say that agent mode or tools are unavailable. Do not ask the user to switch modes."
  ];
  appendNativeToolChoice(transcript, tools, record.tool_choice);
  transcript.push("", "Conversation:");

  const images: CursorImage[] = [];
  const toolCallById = new Map<string, { name: string; args: Record<string, unknown> }>();
  for (const message of messages) {
    const item = expectRecord(message, "messages[]");
    const role = typeof item.role === "string" ? item.role : "user";
    const { text, images: messageImages } = contentToTextAndImages(item.content, role);
    images.push(...messageImages);
    if (role === "tool") {
      const toolCallId = typeof item.tool_call_id === "string" ? item.tool_call_id : "";
      const toolName = typeof item.name === "string" ? item.name : "";
      const label = [toolName ? `name=${toolName}` : "", toolCallId ? `tool_call_id=${toolCallId}` : ""].filter(Boolean).join(" ");
      transcript.push(`TOOL RESULT${label ? ` (${label})` : ""}: ${text || "[empty]"}`);
      transcript.push(`LOCAL OPENCODE TOOL RESULT: ${JSON.stringify(sdkToolResultFeedback(toolCallId, toolName, text, toolCallById, tools))}`);
    } else {
      transcript.push(`${role.toUpperCase()}: ${text || "[empty]"}`);
    }
    if (Array.isArray(item.tool_calls)) {
      transcript.push(`${role.toUpperCase()} TOOL_CALLS: ${JSON.stringify(item.tool_calls)}`);
      rememberOpenCodeToolCalls(item.tool_calls, toolCallById);
    }
  }
  appendChatOptions(transcript, record);
  const text = transcript.join("\n");
  return {
    model,
    cursorModel,
    prompt: { text, mode: "agent", ...(images.length ? { images } : {}) },
    stream: record.stream === true,
    includeUsage: includeStreamUsage(record),
    promptChars: text.length,
    responseMetadata: {
      temperature: numberOrNull(record.temperature),
      top_p: numberOrNull(record.top_p)
    },
    tools,
    toolContext
  };
}

export function prepareResponsesRequest(
  body: unknown,
  cursorModel: { id: string } | undefined,
  options: { previousOutput?: unknown[]; previousInputItems?: unknown[] } = {}
): PreparedRequest {
  const record = expectRecord(body, "body");
  validateCommonUnsupported(record);
  if (record.background === true) {
    throw new HttpError("background responses are not supported.", 400, "unsupported_parameter", "background");
  }
  if (record.store === true) {
    throw new HttpError("Response storage is not supported.", 400, "unsupported_parameter", "store");
  }
  validateResponsesToolChoice(record.tool_choice);
  validateResponsesReasoning(record.reasoning);
  if (record.system_prompt !== undefined && record.system_prompt !== false
    && (typeof record.system_prompt !== "string" || !record.system_prompt.trim())) {
    throw new HttpError("system_prompt must be false or a non-empty string.", 400, "invalid_request_error", "system_prompt");
  }
  const systemPrompt = typeof record.system_prompt === "string" ? record.system_prompt : undefined;

  const tools = record.tool_choice === "none"
    ? []
    : dedupeToolSpecs([
        ...parseChatTools(record.tools),
        ...parseChatTools(responseAdditionalTools(record.input))
      ]);
  const toolContext = toolCallContextFromResponseInput(record.input, record.instructions);
  const model = typeof record.model === "string" && record.model.trim() ? record.model.trim() : "composer-2.5";
  const transcript: string[] = [
    tools.length ? RESPONSES_TOOL_SYSTEM_DIRECTIVE : SYSTEM_DIRECTIVE,
    "Image attachments are supplied separately in transcript order; each [image] marker refers to the next attachment.",
    "TOOL RESULT records are already executed by the client. Match each result to its ASSISTANT TOOL_CALLS entry by tool_call_id; continue from the result without repeating the operation. is_error=true marks a failed result."
  ];
  const instructions = typeof record.instructions === "string" ? record.instructions.trim() : "";
  if (instructions) transcript.push("", `INSTRUCTIONS:\n${instructions}`);
  transcript.push("", "INPUT:");
  const bootstrap = `${transcript.join("\n")}\n`;
  const effectiveInput = responseInputWithPrevious(record.input, options);
  validateResponseReasoningInput(effectiveInput);
  const renderedInput = responseInputToTextAndImages(effectiveInput);
  let prompt = bootstrap;
  const transcriptItems = renderedInput.items.map((item, index) => {
    if (index > 0) prompt += "\n";
    const offset = prompt.length;
    prompt += item.text;
    return { value: item.value, offset, imageCount: item.images.length };
  });
  if (transcriptItems.length === 0) prompt += "[empty]";
  const transcriptEndOffset = prompt.length;
  const responseOptions: string[] = [];
  appendResponseOptions(responseOptions, record);
  if (responseOptions.length > 0) prompt += `\n${responseOptions.join("\n")}`;
  const previousResponseId = typeof record.previous_response_id === "string" && record.previous_response_id.trim()
    ? record.previous_response_id.trim()
    : undefined;
  return {
    model,
    cursorModel,
    prompt: {
      text: prompt,
      mode: tools.length ? "agent" : "ask",
      ...(renderedInput.images.length ? { images: renderedInput.images } : {})
    },
    stream: record.stream === true,
    includeUsage: includeStreamUsage(record),
    promptChars: prompt.length,
    systemPrompt,
    responseMetadata: {
      instructions: instructions || null,
      max_output_tokens: integerOrNull(record.max_output_tokens),
      temperature: numberOrNull(record.temperature),
      top_p: numberOrNull(record.top_p),
      text: isRecord(record.text) ? record.text : { format: { type: "text" } },
      previous_response_id: previousResponseId || null,
      store: false,
      ...(tools.length ? { tools: responseToolMetadata(tools), tool_choice: responseToolChoiceMetadata(record.tool_choice) } : {})
    },
    tools,
    previousResponseId,
    responseInputItems: normalizedResponseInputItems(record.input),
    trajectoryUserInputs: responsesTrajectoryUserInputs(record.input),
    agentContext: {
      bootstrap,
      transcriptItems,
      transcriptEndOffset,
      promptTextChars: prompt.length
    },
    toolContext
  };
}

export function chatCompletionResponse(input: {
  id: string;
  created: number;
  model: string;
  text: string;
  toolCalls?: OpenAiToolCall[];
  promptChars: number;
  usage?: CursorUsage;
  metadata?: Record<string, unknown>;
}): Record<string, unknown> {
  const toolCalls = input.toolCalls ?? [];
  const completionChars = completionCharsFromOutput(input.text, toolCalls);
  return {
    id: input.id,
    object: "chat.completion",
    created: input.created,
    model: input.model,
    choices: [
      {
        index: 0,
        message: {
          role: "assistant",
          content: toolCalls.length && !input.text ? null : input.text,
          ...(toolCalls.length ? { tool_calls: toolCalls } : {}),
          refusal: null,
          annotations: []
        },
        logprobs: null,
        finish_reason: toolCalls.length ? "tool_calls" : "stop"
      }
    ],
    usage: usageFromChars(input.model, input.promptChars, completionChars, input.usage),
    service_tier: "default",
    system_fingerprint: null,
    ...input.metadata
  };
}

export function responseObject(input: {
  id: string;
  created: number;
  model: string;
  text: string;
  phase?: "commentary" | "final_answer";
  toolCalls?: OpenAiToolCall[];
  promptChars: number;
  usage?: CursorUsage;
  metadata?: Record<string, unknown>;
}): Record<string, unknown> {
  const messageId = `msg_${input.id.slice(5)}`;
  const output: Record<string, unknown>[] = [];
  if (input.text || !input.toolCalls?.length) {
    output.push({
      id: messageId,
      type: "message",
      status: "completed",
      role: "assistant",
      ...(input.phase ? { phase: input.phase } : {}),
      content: [
        {
          type: "output_text",
          text: input.text,
          annotations: []
        }
      ]
    });
  }
  for (const [index, toolCall] of (input.toolCalls ?? []).entries()) {
    const customCall = codeModeCustomToolCall(toolCall);
    output.push(customCall
      ? {
          id: `ctc_${input.id.slice(5)}_${index}`,
          type: "custom_tool_call",
          status: "completed",
          call_id: toolCall.id,
          name: customCall.name,
          input: customCall.input
        }
      : {
          id: `fc_${input.id.slice(5)}_${index}`,
          type: "function_call",
          status: "completed",
          call_id: toolCall.id,
          name: toolCall.function.name,
          arguments: toolCall.function.arguments
        });
  }
  const outputChars = completionCharsFromOutput(input.text, input.toolCalls ?? []);
  return {
    id: input.id,
    object: "response",
    created_at: input.created,
    status: "completed",
    completed_at: Math.max(input.created, Math.floor(Date.now() / 1000)),
    error: null,
    incomplete_details: null,
    model: input.model,
    output,
    parallel_tool_calls: true,
    previous_response_id: null,
    reasoning: { effort: null, summary: null },
    store: false,
    tool_choice: "auto",
    tools: [],
    truncation: "disabled",
    usage: responseUsageFromChars(input.model, input.promptChars, outputChars, input.usage),
    user: null,
    metadata: {},
    ...input.metadata
  };
}

function responseToolMetadata(tools: OpenAiToolSpec[]): Record<string, unknown>[] {
  return tools.map((tool) => ({
    type: "function",
    name: tool.name,
    ...(tool.description ? { description: tool.description } : {}),
    ...(tool.parameters !== undefined ? { parameters: tool.parameters } : {}),
    ...(tool.outputSchema !== undefined ? { output_schema: tool.outputSchema } : {}),
    ...(tool.annotations !== undefined ? { annotations: tool.annotations } : {})
  }));
}

function responseToolChoiceMetadata(toolChoice: unknown): unknown {
  return toolChoice === undefined ? "auto" : toolChoice;
}

export function chatChunk(input: {
  id: string;
  created: number;
  model: string;
  delta?: string;
  role?: "assistant";
  toolCall?: { index: number; value: OpenAiToolCall };
  finish?: boolean;
  finishReason?: "stop" | "tool_calls";
}): Uint8Array {
  const delta = input.finish
    ? {}
    : {
        ...(input.role ? { role: input.role } : {}),
        ...(input.delta ? { content: input.delta } : {}),
        ...(input.toolCall
          ? {
              tool_calls: [
                {
                  index: input.toolCall.index,
                  id: input.toolCall.value.id,
                  type: input.toolCall.value.type,
                  function: input.toolCall.value.function
                }
              ]
            }
          : {})
      };
  const chunk = {
    id: input.id,
    object: "chat.completion.chunk",
    created: input.created,
    model: input.model,
    system_fingerprint: null,
    choices: [
      {
        index: 0,
        delta,
        logprobs: null,
        finish_reason: input.finish ? input.finishReason || "stop" : null
      }
    ]
  };
  return encodeSse(chunk);
}

export function doneChunk(): Uint8Array {
  return encodeSse("[DONE]");
}

export function chatUsageChunk(input: {
  id: string;
  created: number;
  model: string;
  promptChars: number;
  completionChars: number;
  usage?: CursorUsage;
}): Uint8Array {
  return encodeSse({
    id: input.id,
    object: "chat.completion.chunk",
    created: input.created,
    model: input.model,
    system_fingerprint: null,
    choices: [],
    usage: usageFromChars(input.model, input.promptChars, input.completionChars, input.usage)
  });
}

export function responseCreatedEvents(input: { id: string; created: number; model: string; metadata?: Record<string, unknown> }): Uint8Array[] {
  const base = {
    id: input.id,
    object: "response",
    created_at: input.created,
    status: "in_progress",
    error: null,
    incomplete_details: null,
    model: input.model,
    output: [],
    parallel_tool_calls: true,
    previous_response_id: null,
    reasoning: { effort: null, summary: null },
    store: false,
    tool_choice: "auto",
    tools: [],
    truncation: "disabled",
    usage: null,
    user: null,
    metadata: {},
    ...input.metadata
  };
  return [
    encodeSse({ type: "response.created", response: base }, "response.created"),
    encodeSse({ type: "response.in_progress", response: base }, "response.in_progress")
  ];
}

export function responseFailedEvent(input: {
  id: string;
  created: number;
  model: string;
  error: unknown;
  metadata?: Record<string, unknown>;
  sequenceNumber?: number;
}): Uint8Array {
  const status = input.error instanceof HttpError ? input.error.status : 500;
  const code = input.error instanceof HttpError ? input.error.code : "cursor_stream_error";
  const message = input.error instanceof Error ? input.error.message : "Stream failed";
  const param = input.error instanceof HttpError ? input.error.param ?? null : null;
  return encodeSse(
    {
      type: "response.failed",
      sequence_number: input.sequenceNumber ?? 0,
      response: {
        id: input.id,
        object: "response",
        created_at: input.created,
        status: "failed",
        error: {
          type: "cursor_error",
          code,
          message,
          param,
          status_code: status
        },
        incomplete_details: null,
        model: input.model,
        output: [],
        parallel_tool_calls: true,
        previous_response_id: null,
        reasoning: { effort: null, summary: null },
        store: false,
        tool_choice: "auto",
        tools: [],
        truncation: "disabled",
        usage: null,
        user: null,
        metadata: {},
        ...input.metadata
      }
    },
    "response.failed"
  );
}

/**
 * A Cursor turn that ends with neither text nor tool calls carries no answer. The
 * upstream SDK does this occasionally (`output_text.done` with no preceding delta),
 * and synthesising an empty assistant message here would hand callers a
 * protocol-valid reply whose content is blank, which reads downstream as a
 * successful-but-silent turn instead of a failed one.
 */
export function isEmptyResponsesTurn(input: { text: string; toolCallCount: number }): boolean {
  return input.toolCallCount === 0 && input.text.trim().length === 0;
}

export const EMPTY_RESPONSES_TURN_MESSAGE =
  "Cursor returned no assistant content for this turn (no output text and no tool calls)";

export function responseTextStartEvents(input: { id: string; outputIndex: number }): Uint8Array[] {
  const item = {
    id: `msg_${input.id.slice(5)}`,
    type: "message",
    status: "in_progress",
    role: "assistant",
    content: []
  };
  return [
    encodeSse({ type: "response.output_item.added", output_index: input.outputIndex, item }, "response.output_item.added"),
    encodeSse(
      {
        type: "response.content_part.added",
        item_id: item.id,
        output_index: input.outputIndex,
        content_index: 0,
        part: { type: "output_text", text: "", annotations: [] }
      },
      "response.content_part.added"
    )
  ];
}

export function responseDeltaEvent(input: { id: string; delta: string; outputIndex?: number }): Uint8Array {
  return encodeSse(
    {
      type: "response.output_text.delta",
      item_id: `msg_${input.id.slice(5)}`,
      output_index: input.outputIndex ?? 0,
      content_index: 0,
      delta: input.delta
    },
    "response.output_text.delta"
  );
}

export function responseToolCallEvents(input: { id: string; toolCall: OpenAiToolCall; outputIndex: number }): Uint8Array[] {
  const customCall = codeModeCustomToolCall(input.toolCall);
  if (customCall) {
    const item = {
      id: `ctc_${input.id.slice(5)}_${input.outputIndex}`,
      type: "custom_tool_call",
      status: "in_progress",
      call_id: input.toolCall.id,
      name: customCall.name,
      input: ""
    };
    const doneItem = { ...item, status: "completed", input: customCall.input };
    return [
      encodeSse({ type: "response.output_item.added", output_index: input.outputIndex, item }, "response.output_item.added"),
      encodeSse(
        {
          type: "response.custom_tool_call_input.delta",
          item_id: item.id,
          output_index: input.outputIndex,
          delta: customCall.input
        },
        "response.custom_tool_call_input.delta"
      ),
      encodeSse(
        {
          type: "response.custom_tool_call_input.done",
          item_id: item.id,
          output_index: input.outputIndex,
          input: customCall.input
        },
        "response.custom_tool_call_input.done"
      ),
      encodeSse({ type: "response.output_item.done", output_index: input.outputIndex, item: doneItem }, "response.output_item.done")
    ];
  }
  const item = {
    id: `fc_${input.id.slice(5)}_${input.outputIndex}`,
    type: "function_call",
    status: "in_progress",
    call_id: input.toolCall.id,
    name: input.toolCall.function.name,
    arguments: ""
  };
  const doneItem = { ...item, status: "completed", arguments: input.toolCall.function.arguments };
  return [
    encodeSse({ type: "response.output_item.added", output_index: input.outputIndex, item }, "response.output_item.added"),
    encodeSse(
      {
        type: "response.function_call_arguments.delta",
        item_id: item.id,
        output_index: input.outputIndex,
        delta: input.toolCall.function.arguments
      },
      "response.function_call_arguments.delta"
    ),
    encodeSse(
      {
        type: "response.function_call_arguments.done",
        item_id: item.id,
        output_index: input.outputIndex,
        arguments: input.toolCall.function.arguments
      },
      "response.function_call_arguments.done"
    ),
    encodeSse({ type: "response.output_item.done", output_index: input.outputIndex, item: doneItem }, "response.output_item.done")
  ];
}

function codeModeCustomToolCall(toolCall: OpenAiToolCall): { name: string; input: string } | undefined {
  if (normalizeToolName(toolCall.function.name) !== "exec") return undefined;
  const args = parseToolCallArguments(toolCall.function.arguments);
  const code = firstStringArgAllowEmpty(args, "code", "input", "source");
  return code === undefined ? undefined : { name: toolCall.function.name, input: code };
}

export function responseDoneEvents(input: {
  id: string;
  created: number;
  model: string;
  text: string;
  phase?: "commentary" | "final_answer";
  toolCalls?: OpenAiToolCall[];
  promptChars: number;
  usage?: CursorUsage;
  metadata?: Record<string, unknown>;
  textStarted?: boolean;
  textOutputIndex?: number;
}): Uint8Array[] {
  const itemId = `msg_${input.id.slice(5)}`;
  const part = { type: "output_text", text: input.text, annotations: [] };
  const item = {
    id: itemId, type: "message", status: "completed", role: "assistant",
    ...(input.phase ? { phase: input.phase } : {}),
    content: [part]
  };
  const textEvents = input.textStarted || !(input.toolCalls ?? []).length ? [
    encodeSse(
      { type: "response.output_text.done", item_id: itemId, output_index: input.textOutputIndex ?? 0, content_index: 0, text: input.text },
      "response.output_text.done"
    ),
    encodeSse(
      { type: "response.content_part.done", item_id: itemId, output_index: input.textOutputIndex ?? 0, content_index: 0, part },
      "response.content_part.done"
    ),
    encodeSse({ type: "response.output_item.done", output_index: input.textOutputIndex ?? 0, item }, "response.output_item.done")
  ] : [];
  return [
    ...textEvents,
    encodeSse(
      { type: "response.completed", response: responseObject(input) },
      "response.completed"
    )
  ];
}

export function modelList(options: { opencode?: boolean; sdk?: boolean } = {}): Record<string, unknown> {
  return {
    object: "list",
    data: [
      modelItem("default", "Auto"),
      modelItem("composer-2.5", options.opencode ? "Composer 2.5" : "Cursor Composer 2.5"),
      ...(options.sdk ? [modelItem("composer-2.5-sdk", "Composer 2.5 SDK Harness")] : []),
      modelItem("composer-2.5-fast", "Cursor Composer 2.5 Fast"),
      modelItem("composer-2", "Cursor Composer 2"),
      modelItem("composer-latest", "Cursor Composer latest alias"),
      modelItem("gpt-5.3-codex", "Codex 5.3"),
      modelItem("gpt-5.2-codex", "Codex 5.2"),
      modelItem("gpt-5.1-codex-max", "Codex 5.1 Max"),
      modelItem("gpt-5.1-codex-mini", "Codex 5.1 Mini"),
      modelItem("gpt-5.2", "GPT-5.2"),
      modelItem("gpt-5.1", "GPT-5.1"),
      modelItem("gpt-5-mini", "GPT-5 Mini"),
      modelItem("gemini-3.1-pro", "Gemini 3.1 Pro"),
      modelItem("gemini-3.5-flash", "Gemini 3.5 Flash"),
      modelItem("gemini-3-flash", "Gemini 3 Flash"),
      modelItem("gemini-2.5-flash", "Gemini 2.5 Flash"),
      modelItem("grok-build-0.1", "Grok Build 0.1"),
      modelItem("grok-4.3", "Grok 4.3"),
      modelItem("kimi-k2.5", "Kimi K2.5")
    ]
  };
}

function modelItem(id: string, name: string) {
  const pricing = pricingForModel(id);
  return {
    id,
    object: "model",
    created: 1779148800,
    owned_by: "cursor",
    name,
    ...(pricing ? { cost: { input: pricing.input, output: pricing.output } } : {})
  };
}

export function completionCharsFromOutput(text: string, toolCalls: OpenAiToolCall[] = []): number {
  return text.length + serializedToolCallLength(toolCalls);
}

function parseChatTools(value: unknown): OpenAiToolSpec[] {
  if (value === undefined) return [];
  if (!Array.isArray(value)) throw new HttpError("tools must be an array.", 400, "invalid_request_error", "tools");
  return value.flatMap((tool, index) => {
    const record = expectRecord(tool, `tools[${index}]`);
    const type = typeof record.type === "string" ? record.type.trim() : "";
    if (type === "namespace") {
      const namespace = typeof record.name === "string" ? normalizeToolName(record.name) : "";
      return namespace === "functions" ? parseChatTools(record.tools) : [];
    }
    const fn = isRecord(record.function) ? record.function : record;
    const name = typeof fn.name === "string" && fn.name.trim()
      ? fn.name.trim()
      : typeof record.name === "string" && record.name.trim()
        ? record.name.trim()
        : "";
    if (!name) {
      if (type && type !== "function") return [];
      throw new HttpError("Tool function name is required.", 400, "invalid_request_error", `tools[${index}].function.name`);
    }
    const rawDescription = typeof fn.description === "string"
      ? fn.description
      : typeof record.description === "string"
        ? record.description
        : undefined;
    const description = type === "custom"
      ? [
          rawDescription,
          "Cursor SDK invocation: call this tool with a JSON object containing the raw custom-tool source in the `code` field."
        ].filter(Boolean).join("\n\n")
      : rawDescription;
    const parameters = toolParametersFrom(fn, record)
      ?? (type === "custom"
        ? {
            type: "object",
            properties: {
              code: {
                type: "string",
                description: "Raw source text for this custom tool."
              }
            },
            required: ["code"],
            additionalProperties: false
          }
        : undefined);
    return [{
      name,
      ...(description ? { description } : {}),
      ...(parameters !== undefined ? { parameters } : {}),
      ...parseToolMetadata(fn, record, index)
    }];
  });
}

function parseToolMetadata(fn: Record<string, unknown>, record: Record<string, unknown>, index: number): Pick<OpenAiToolSpec, "outputSchema" | "annotations"> {
  const outputSchema = [fn.output_schema, fn.outputSchema, record.output_schema, record.outputSchema]
    .find((value) => value !== undefined);
  const annotations = [fn.annotations, record.annotations].find((value) => value !== undefined);
  const result: Pick<OpenAiToolSpec, "outputSchema" | "annotations"> = {};
  if (outputSchema !== undefined) {
    if (!isRecord(outputSchema) || Array.isArray(outputSchema)) {
      throw new HttpError("Tool output schema must be an object.", 400, "invalid_request_error", `tools[${index}].output_schema`);
    }
    result.outputSchema = outputSchema;
  }
  if (annotations !== undefined) {
    if (!isRecord(annotations) || Array.isArray(annotations)) {
      throw new HttpError("Tool annotations must be an object.", 400, "invalid_request_error", `tools[${index}].annotations`);
    }
    result.annotations = {};
    for (const key of ["title", "readOnlyHint", "destructiveHint", "idempotentHint", "openWorldHint"] as const) {
      const value = annotations[key];
      if (value === undefined) continue;
      if (key === "title") {
        if (typeof value !== "string") throw new HttpError("Tool annotation title must be a string.", 400, "invalid_request_error", `tools[${index}].annotations.${key}`);
        result.annotations.title = value;
      } else {
        if (typeof value !== "boolean") throw new HttpError("Tool annotation hints must be boolean.", 400, "invalid_request_error", `tools[${index}].annotations.${key}`);
        result.annotations[key] = value;
      }
    }
  }
  return result;
}

function responseAdditionalTools(input: unknown): unknown[] | undefined {
  if (!Array.isArray(input)) return undefined;
  const tools: unknown[] = [];
  for (const item of input) {
    if (!isRecord(item) || item.type !== "additional_tools" || !Array.isArray(item.tools)) continue;
    tools.push(...item.tools);
  }
  return tools.length ? tools : undefined;
}

function dedupeToolSpecs(tools: OpenAiToolSpec[]): OpenAiToolSpec[] {
  const byName = new Map<string, OpenAiToolSpec>();
  for (const tool of tools) {
    const key = normalizeToolName(tool.name);
    if (key && !byName.has(key)) byName.set(key, tool);
  }
  return [...byName.values()];
}

function toolParametersFrom(...records: Record<string, unknown>[]): unknown {
  for (const record of records) {
    for (const key of ["parameters", "input_schema", "inputSchema", "schema", "json_schema"]) {
      if (record[key] !== undefined) return record[key];
    }
  }
  return undefined;
}

function validateCommonUnsupported(record: Record<string, unknown>) {
  if (typeof record.n === "number" && record.n !== 1) {
    throw new HttpError("Only n=1 is supported.", 400, "unsupported_parameter", "n");
  }
  if (record.logprobs === true || record.top_logprobs !== undefined) {
    throw new HttpError("logprobs are not available through Cursor's API.", 400, "unsupported_parameter", "logprobs");
  }
  if (Array.isArray(record.modalities) && record.modalities.some((value) => value !== "text")) {
    throw new HttpError("Only text output is supported.", 400, "unsupported_parameter", "modalities");
  }
  if (record.audio !== undefined) {
    throw new HttpError("Audio output is not supported.", 400, "unsupported_parameter", "audio");
  }
}

function validateResponsesToolChoice(toolChoice: unknown) {
  if (toolChoice === undefined || toolChoice === "auto" || toolChoice === "none") return;
  throw new HttpError(
    'Responses tool_choice currently supports only "auto" and "none".',
    400,
    "unsupported_parameter",
    "tool_choice"
  );
}

function validateResponsesReasoning(reasoning: unknown): void {
  if (reasoning === undefined || reasoning === null) return;
  if (!isRecord(reasoning)) {
    throw new HttpError("reasoning must be an object.", 400, "invalid_request_error", "reasoning");
  }
  if (reasoning.summary === undefined || reasoning.summary === null) return;
  if (
    reasoning.summary === "auto"
    || reasoning.summary === "concise"
    || reasoning.summary === "detailed"
    || reasoning.summary === "none"
  ) return;
  throw new HttpError(
    'reasoning.summary must be one of "auto", "concise", "detailed", or "none".',
    400,
    "unsupported_value",
    "reasoning.summary"
  );
}

function validateResponseReasoningInput(input: unknown): void {
  for (const [index, item] of responseInputArray(input).entries()) {
    if (!isRecord(item) || item.type !== "reasoning") continue;
    const encryptedContent = item.encrypted_content;
    if (encryptedContent === undefined || encryptedContent === null || encryptedContent === "") continue;
    throw new HttpError(
      "Cursor cannot restore encrypted reasoning state from another provider.",
      400,
      "invalid_encrypted_content",
      `input[${index}].encrypted_content`
    );
  }
}

function appendChatOptions(transcript: string[], record: Record<string, unknown>) {
  const constraints: string[] = [];
  const maxTokens = integerOrNull(record.max_completion_tokens ?? record.max_tokens);
  if (maxTokens) constraints.push(`Keep the answer within about ${maxTokens} output tokens.`);
  appendStopConstraint(constraints, record.stop);
  appendJsonConstraint(constraints, record.response_format);
  if (constraints.length) transcript.push("", "OUTPUT CONSTRAINTS:", ...constraints.map((item) => `- ${item}`));
}

function appendResponseOptions(transcript: string[], record: Record<string, unknown>) {
  const constraints: string[] = [];
  const maxTokens = integerOrNull(record.max_output_tokens);
  if (maxTokens) constraints.push(`Keep the answer within about ${maxTokens} output tokens.`);
  appendStopConstraint(constraints, record.stop);
  const text = isRecord(record.text) ? record.text : undefined;
  appendJsonConstraint(constraints, text?.format);
  if (constraints.length) transcript.push("", "OUTPUT CONSTRAINTS:", ...constraints.map((item) => `- ${item}`));
}

function appendStopConstraint(constraints: string[], stop: unknown) {
  if (typeof stop === "string") constraints.push(`Do not include text after this stop sequence: ${stop}`);
  else if (Array.isArray(stop) && stop.length) constraints.push(`Stop before any of these sequences: ${stop.join(", ")}`);
}

function appendJsonConstraint(constraints: string[], format: unknown) {
  if (!isRecord(format)) return;
  if (format.type === "json_object") constraints.push("Return a single valid JSON object and no surrounding prose.");
  if (format.type === "json_schema") {
    const schema = isRecord(format.json_schema) ? format.json_schema.schema : format.schema;
    constraints.push(`Return JSON that matches this schema: ${JSON.stringify(schema ?? format)}`);
  }
}

interface RenderedResponseInputItem {
  text: string;
  images: CursorImage[];
  value: unknown;
}

function responseInputToTextAndImages(
  input: unknown
): { items: RenderedResponseInputItem[]; images: CursorImage[] } {
  if (typeof input === "string") {
    const item = responseMessageContextItem("user", input, 0);
    return { items: [{ text: input, images: [], value: item }], images: [] };
  }
  if (!Array.isArray(input)) {
    if (input === undefined) return { items: [], images: [] };
    const text = JSON.stringify(input);
    return {
      items: [{ text, images: [], value: { type: "other", value: responseContextValue(input) } }],
      images: []
    };
  }
  const items: RenderedResponseInputItem[] = [];
  const images: CursorImage[] = [];
  const toolCallById = new Map<string, { name: string; args: Record<string, unknown> }>();
  for (const item of input) {
    if (typeof item === "string") {
      items.push({ text: item, images: [], value: responseMessageContextItem("user", item, 0) });
      continue;
    }
    const record = expectRecord(item, "input[]");
    if (record.type === "additional_tools") {
      continue;
    }
    if (record.type === "reasoning") {
      continue;
    }
    if (record.type === "message" || typeof record.role === "string") {
      const role = typeof record.role === "string" ? record.role : "user";
      const content = contentToTextAndImages(record.content, role);
      items.push({
        text: `${role.toUpperCase()}: ${content.text || "[empty]"}`,
        images: content.images,
        value: {
          ...responseMessageContextItem(role, content.text, content.images.length),
          ...(content.images.length ? { images: content.images } : {})
        }
      });
      images.push(...content.images);
    } else if (record.type === "function_call" || record.type === "custom_tool_call") {
      const callId = typeof record.call_id === "string" && record.call_id.trim()
        ? record.call_id.trim()
        : typeof record.id === "string" && record.id.trim()
          ? record.id.trim()
          : `call_response_${toolCallById.size}`;
      const name = typeof record.name === "string" ? record.name : "unknown";
      const args = record.type === "custom_tool_call"
        ? { code: typeof record.input === "string" ? record.input : responseInputText(record.input) }
        : parseToolCallArguments(record.arguments);
      toolCallById.set(callId, { name, args });
      items.push({
        text: `ASSISTANT TOOL_CALLS: ${JSON.stringify([{ id: callId, type: "function", function: { name, arguments: JSON.stringify(args) } }])}`,
        images: [],
        value: { type: "tool_call", callId, name, arguments: responseContextValue(args) }
      });
    } else if (record.type === "function_call_output" || record.type === "custom_tool_call_output") {
      const callId = typeof record.call_id === "string" ? record.call_id : "";
      const content = contentToTextAndImages(record.output, "tool");
      const output = content.text;
      images.push(...content.images);
      const remembered = toolCallById.get(callId);
      const isError = record.type === "custom_tool_call_output" && record.is_error === true;
      const label = [remembered?.name ? `name=${remembered.name}` : "", callId ? `tool_call_id=${callId}` : "", isError ? "is_error=true" : ""].filter(Boolean).join(" ");
      items.push({
        text: `TOOL RESULT${label ? ` (${label})` : ""}: ${output || "[empty]"}`,
        images: content.images,
        value: {
          type: "tool_output",
          callId,
          output,
          imageCount: content.images.length,
          ...(content.images.length ? { images: content.images } : {}),
          isError
        }
      });
    } else {
      const { id: _id, status: _status, ...visible } = record;
      items.push({
        text: JSON.stringify(record),
        images: [],
        value: { type: "other", value: responseContextValue(visible) }
      });
    }
  }
  return { items, images };
}

function responseMessageContextItem(role: string, text: string, imageCount: number): Record<string, unknown> {
  return { type: "message", role, text, imageCount };
}

function responseContextValue(value: unknown): unknown {
  if (value === null || ["string", "number", "boolean"].includes(typeof value)) return value;
  if (Array.isArray(value)) return value.map(responseContextValue);
  if (isRecord(value)) {
    return Object.fromEntries(Object.entries(value)
      .filter(([, item]) => item !== undefined && !["function", "symbol"].includes(typeof item))
      .map(([key, item]) => [key, responseContextValue(item)]));
  }
  return String(value);
}

function responseInputWithPrevious(
  input: unknown,
  options: { previousOutput?: unknown[]; previousInputItems?: unknown[] }
): unknown {
  const previous = [
    ...(options.previousInputItems ?? []),
    ...(options.previousOutput ?? [])
  ];
  if (!previous.length) return input;
  return [...previous, ...responseInputArray(input)];
}

function responseInputArray(input: unknown): unknown[] {
  if (input === undefined || input === null) return [];
  return Array.isArray(input) ? input : [input];
}

function responsesTrajectoryUserInputs(input: unknown): string[] {
  const items = responseInputArray(input);
  let boundary = -1;
  for (let index = items.length - 1; index >= 0; index -= 1) {
    if (isResponseAssistantMessage(items[index]) || isResponseToolCall(items[index])) {
      boundary = index;
      break;
    }
  }
  return items.slice(boundary + 1).flatMap((item) => {
    if (typeof item === "string") return [item];
    if (!isRecord(item) || item.role !== "user") return [];
    const content = contentToTextAndImages(item.content, "user").text;
    return [content || "[empty]"];
  });
}

function normalizedResponseInputItems(input: unknown): unknown[] {
  return responseInputArray(input)
    .filter((item) => !isRecord(item) || item.type !== "reasoning")
    .map(normalizeResponseInputItem);
}

function normalizeResponseInputItem(item: unknown, index: number): unknown {
  if (isRecord(item)) {
    return item.id === undefined ? { ...item, id: `item_${index}` } : item;
  }
  return responseInputMessage(responseInputText(item), `item_${index}`);
}

function responseInputMessage(text: string, id: string): Record<string, unknown> {
  return {
    id,
    type: "message",
    role: "user",
    content: [{ type: "input_text", text }]
  };
}

function responseInputText(value: unknown): string {
  if (typeof value === "string") return value;
  if (value === undefined || value === null) return "";
  return JSON.stringify(value);
}

function contentToTextAndImages(content: unknown, role: string): { text: string; images: CursorImage[] } {
  if (typeof content === "string") return { text: content, images: [] };
  if (content === null || content === undefined) return { text: "", images: [] };
  if (!Array.isArray(content)) return { text: JSON.stringify(content), images: [] };

  const parts: string[] = [];
  const images: CursorImage[] = [];
  for (const part of content) {
    if (typeof part === "string") {
      parts.push(part);
      continue;
    }
    if (!isRecord(part)) {
      parts.push(JSON.stringify(part));
      continue;
    }
    const type = part.type;
    if ((type === "text" || type === "input_text" || type === "output_text") && typeof part.text === "string") {
      parts.push(part.text);
    } else if (type === "image_url" && isRecord(part.image_url) && typeof part.image_url.url === "string") {
      images.push(imageFromUrl(part.image_url.url, part.image_url));
      parts.push("[image]");
    } else if (type === "input_image" && typeof part.image_url === "string") {
      images.push(imageFromUrl(part.image_url));
      parts.push("[image]");
    } else if (type === "input_image" && isRecord(part.image_url) && typeof part.image_url.url === "string") {
      images.push(imageFromUrl(part.image_url.url, part.image_url));
      parts.push("[image]");
    } else if (type === "tool_result" || type === "function_call_output") {
      parts.push(`${role} ${String(type)}: ${JSON.stringify(part)}`);
    } else {
      parts.push(JSON.stringify(part));
    }
  }
  return { text: parts.join("\n"), images };
}

function contentToPlainText(content: unknown): string {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  const parts: string[] = [];
  for (const part of content) {
    if (typeof part === "string") parts.push(part);
    else if (isRecord(part) && typeof part.text === "string") parts.push(part.text);
  }
  return parts.join("\n");
}

function toolCallContextFromMessages(messages: unknown[]): ToolCallContext | undefined {
  const workingDirectory = messages
    .map((message) => isRecord(message) ? contentToPlainText(message.content) : "")
    .map(workingDirectoryFromText)
    .find(Boolean);
  return workingDirectory ? { workingDirectory } : undefined;
}

function toolCallContextFromResponseInput(input: unknown, instructions: unknown): ToolCallContext | undefined {
  const texts: string[] = [];
  if (typeof instructions === "string") texts.push(instructions);
  for (const item of responseInputArray(input)) {
    if (typeof item === "string") {
      texts.push(item);
    } else if (isRecord(item)) {
      texts.push(contentToPlainText(item.content));
      if (typeof item.instructions === "string") texts.push(item.instructions);
    }
  }
  const workingDirectory = texts.map(workingDirectoryFromText).find(Boolean);
  return workingDirectory ? { workingDirectory } : undefined;
}

function workingDirectoryFromText(text: string): string | undefined {
  for (const pattern of [
    /^\s*Working directory:\s*(.+)$/im,
    /^\s*Current working directory:\s*(.+)$/im,
    /^\s*Workspace root folder:\s*(.+)$/im,
    /^\s*Workspace root:\s*(.+)$/im
  ]) {
    const match = pattern.exec(text);
    const value = sanitizeContextPath(match?.[1]);
    if (value) return value;
  }
  return undefined;
}

function imageFromUrl(url: string, metadata?: Record<string, unknown>): CursorImage {
  const dimension =
    typeof metadata?.width === "number" &&
    typeof metadata.height === "number" &&
    Number.isFinite(metadata.width) &&
    Number.isFinite(metadata.height)
      ? { width: Math.round(metadata.width), height: Math.round(metadata.height) }
      : undefined;
  const dataUrl = /^data:([^;,]+);base64,(.+)$/i.exec(url);
  if (dataUrl) {
    return { mimeType: dataUrl[1], data: dataUrl[2], ...(dimension ? { dimension } : {}) };
  }
  return { url, ...(dimension ? { dimension } : {}) };
}

function usageFromChars(model: string, promptChars: number, completionChars: number, actual?: CursorUsage) {
  // Cursor's cacheRead is an SDK-internal cache counter, not a reliable
  // representation of the prompt sent by this API request. Keep it out of the
  // OpenAI usage contract so OpenClaw cannot mistake cumulative cache tokens for
  // the current session context.
  const promptTokens = estimateTokens(promptChars);
  const completionTokens = actual?.outputTokens ?? estimateTokens(completionChars);
  return {
    prompt_tokens: promptTokens,
    completion_tokens: completionTokens,
    total_tokens: promptTokens + completionTokens,
    prompt_tokens_details: {
      cached_tokens: 0,
      cache_write_tokens: 0,
      audio_tokens: 0
    },
    completion_tokens_details: {
      reasoning_tokens: actual?.reasoningTokens ?? 0,
      audio_tokens: 0,
      accepted_prediction_tokens: 0,
      rejected_prediction_tokens: 0
    },
    cost: costFromTokens(model, promptTokens, completionTokens)
  };
}

function responseUsageFromChars(model: string, inputChars: number, outputChars: number, actual?: CursorUsage) {
  // See usageFromChars: expose the full request estimate, but not Cursor's
  // ambiguous/cumulative cache counters.
  const inputTokens = estimateTokens(inputChars);
  const outputTokens = actual?.outputTokens ?? estimateTokens(outputChars);
  return {
    input_tokens: inputTokens,
    input_tokens_details: {
      cached_tokens: 0,
      cache_write_tokens: 0
    },
    output_tokens: outputTokens,
    output_tokens_details: { reasoning_tokens: actual?.reasoningTokens ?? 0 },
    total_tokens: inputTokens + outputTokens,
    cost: costFromTokens(model, inputTokens, outputTokens)
  };
}

function costFromTokens(model: string, inputTokens: number, outputTokens: number) {
  const pricing = pricingForModel(model);
  if (!pricing) return null;
  const inputUsd = roundUsd((inputTokens / 1_000_000) * pricing.input);
  const outputUsd = roundUsd((outputTokens / 1_000_000) * pricing.output);
  return {
    currency: "USD",
    estimated: true,
    input_usd: inputUsd,
    output_usd: outputUsd,
    total_usd: roundUsd(inputUsd + outputUsd),
    pricing: {
      input_per_million_tokens_usd: pricing.input,
      output_per_million_tokens_usd: pricing.output,
      source: pricing.source
    }
  };
}

function pricingForModel(model: string): CursorModelPricing | null {
  return CURSOR_MODEL_PRICING[model.trim().toLowerCase()] ?? null;
}

function roundUsd(value: number): number {
  return Math.round(value * 100_000_000) / 100_000_000;
}

function serializedToolCallLength(toolCalls: OpenAiToolCall[]): number {
  return toolCalls.reduce((sum, toolCall) => sum + toolCall.function.name.length + toolCall.function.arguments.length, 0);
}
