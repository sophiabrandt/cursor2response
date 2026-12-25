import { describe, expect, it } from "vitest";
import { HttpError } from "./http.ts";
import { EMPTY_RESPONSES_TURN_MESSAGE, chatCompletionResponse, chatUsageChunk, isEmptyResponsesTurn, prepareChatRequest, prepareResponsesFollowUpPrompt, prepareResponsesRequest, responseDoneEvents, responseFailedEvent, responseObject, responseToolContinuation, responseToolResults, responseToolResultsCanReplay } from "./openai.ts";

describe("Responses assistant phases", () => {
  it.each([undefined, "commentary", "final_answer"] as const)(
    "preserves the confirmed phase %s without inferring it from tools",
    (phase) => {
      const input = {
        id: "resp_phase", created: 1, model: "cursor-grok", text: "Workspace checked.",
        promptChars: 1, phase
      };
      const response = responseObject(input);
      const events = responseDoneEvents(input).map((bytes) => {
        const data = new TextDecoder().decode(bytes).split("\n")
          .find((line) => line.startsWith("data: "))!;
        return JSON.parse(data.slice(6));
      });
      const message = events.find((event) => event.type === "response.output_item.done").item;
      expect(message).toEqual((response.output as unknown[])[0]);
      expect(events.find((event) => event.type === "response.completed").response).toEqual(response);
      if (phase) expect(message.phase).toBe(phase);
      else expect(message).not.toHaveProperty("phase");
    }
  );
});


describe("empty Responses turn detection", () => {
  it("flags a turn with neither text nor tool calls", () => {
    expect(isEmptyResponsesTurn({ text: "", toolCallCount: 0 })).toBe(true);
    expect(isEmptyResponsesTurn({ text: "   \n", toolCallCount: 0 })).toBe(true);
  });

  it("leaves real answers and tool-call turns alone", () => {
    expect(isEmptyResponsesTurn({ text: "done", toolCallCount: 0 })).toBe(false);
    expect(isEmptyResponsesTurn({ text: "", toolCallCount: 1 })).toBe(false);
  });

  it("surfaces the empty turn as a terminal failed response", () => {
    const event = new TextDecoder().decode(responseFailedEvent({
      id: "resp_empty",
      created: 1_782_371_200,
      model: "cursor-grok",
      error: new Error(EMPTY_RESPONSES_TURN_MESSAGE)
    }));
    const data = JSON.parse(event.match(/^data: (.+)$/m)?.[1] ?? "{}");

    expect(event).toContain("event: response.failed");
    expect(data.type).toBe("response.failed");
    expect(data.response.status).toBe("failed");
    expect(data.response.error.message).toBe(EMPTY_RESPONSES_TURN_MESSAGE);
  });
});


describe("OpenAI compatibility adapter", () => {
  it("collects only the contiguous trailing Responses tool results", () => {
    expect(responseToolResults({
      input: [
        { type: "function_call_output", call_id: "old", output: "old result" },
        { role: "user", content: "continue" },
        { type: "function_call_output", call_id: "call-1", output: "first" },
        { type: "custom_tool_call_output", call_id: "call-2", output: "second", is_error: true }
      ]
    })).toEqual([
      { callId: "call-1", output: "first", isError: false },
      { callId: "call-2", output: "second", isError: true }
    ]);
  });
  it("collects the latest Responses tool results before a dynamic instruction suffix", () => {
    expect(responseToolResults({
      input: [
        { type: "function_call_output", call_id: "old", output: "old result" },
        { role: "user", content: "continue" },
        { type: "function_call", call_id: "call-1", name: "read", arguments: "{}" },
        { type: "function_call", call_id: "call-2", name: "read", arguments: "{}" },
        { type: "function_call_output", call_id: "call-1", output: "first" },
        { type: "function_call_output", call_id: "call-2", output: "second" },
        { type: "message", role: "developer", content: "dynamic runtime context" }
      ]
    })).toEqual([
      { callId: "call-1", output: "first", isError: false },
      { callId: "call-2", output: "second", isError: false }
    ]);
  });
  it("classifies a tool result followed by a new user message as a superseding turn", () => {
    const aborted = { type: "message", role: "assistant", content: "Reply operation aborted by user." };
    const runtime = { type: "message", role: "developer", content: "<turn_aborted>" };
    const user = { type: "message", role: "user", content: "Start the SSH tunnel properly." };

    expect(responseToolContinuation({
      input: [
        { type: "message", role: "user", content: "Inspect the service." },
        { type: "function_call", call_id: "call-exec", name: "exec", arguments: "{}" },
        { type: "function_call_output", call_id: "call-exec", output: "aborted" },
        aborted,
        runtime,
        user
      ]
    })).toEqual({
      results: [{ callId: "call-exec", output: "aborted", isError: false }],
      followUpInput: [aborted, runtime, user],
      supersedePendingRun: true,
      supersedingTurnAborted: true,
      supersededToolCallIds: ["call-exec"]
    });
  });
  it("classifies assistant commentary before a tool result as a superseding turn", () => {
    const commentary = { type: "message", role: "assistant", content: "Checking the service." };
    const user = { type: "message", role: "user", content: "Inspect the tunnel instead." };

    expect(responseToolContinuation({
      input: [
        { type: "message", role: "user", content: "Inspect the service." },
        { type: "function_call", call_id: "call-exec", name: "exec", arguments: "{}" },
        commentary,
        { type: "function_call_output", call_id: "call-exec", output: "done" },
        user
      ]
    })).toEqual({
      results: [{ callId: "call-exec", output: "done", isError: false }],
      followUpInput: [user],
      supersedePendingRun: true,
      supersedingTurnAborted: false,
      supersededToolCallIds: ["call-exec"]
    });
  });
  it("keeps interleaved assistant commentary inside a parallel tool batch", () => {
    const commentary = { type: "message", role: "assistant", content: "Checking both services." };
    const user = { type: "message", role: "user", content: "Inspect the tunnel instead." };

    expect(responseToolContinuation({
      input: [
        { type: "message", role: "user", content: "Inspect both services." },
        { type: "function_call", call_id: "call-read", name: "read", arguments: "{}" },
        commentary,
        { type: "function_call", call_id: "call-exec", name: "exec", arguments: "{}" },
        { type: "function_call_output", call_id: "call-read", output: "config" },
        { type: "function_call_output", call_id: "call-exec", output: "done" },
        user
      ]
    })).toEqual({
      results: [
        { callId: "call-read", output: "config", isError: false },
        { callId: "call-exec", output: "done", isError: false }
      ],
      followUpInput: [user],
      supersedePendingRun: true,
      supersedingTurnAborted: false,
      supersededToolCallIds: ["call-read", "call-exec"]
    });
  });
  it("supersedes only the latest tool batch after earlier batches settled", () => {
    expect(responseToolContinuation({
      input: [
        { type: "message", role: "user", content: "Inspect the service." },
        { type: "function_call", call_id: "call-1", name: "read", arguments: "{}" },
        { type: "function_call_output", call_id: "call-1", output: "config" },
        { type: "function_call", call_id: "call-2", name: "exec", arguments: "{}" },
        { type: "function_call_output", call_id: "call-2", output: "ports" },
        { type: "function_call", call_id: "call-3", name: "exec", arguments: "{}" },
        { type: "function_call_output", call_id: "call-3", output: "aborted" },
        { type: "message", role: "user", content: "Handle the tunnel instead." }
      ]
    })).toEqual({
      results: [{ callId: "call-3", output: "aborted", isError: false }],
      followUpInput: [{ type: "message", role: "user", content: "Handle the tunnel instead." }],
      supersedePendingRun: true,
      supersedingTurnAborted: false,
      supersededToolCallIds: ["call-3"]
    });
  });
  it("treats a new user after a terminal assistant answer as a normal follow-up", () => {
    expect(responseToolContinuation({
      input: [
        { type: "message", role: "user", content: "Inspect the service." },
        { type: "function_call", call_id: "call-1", name: "read", arguments: "{}" },
        { type: "function_call_output", call_id: "call-1", output: "config" },
        { type: "message", role: "assistant", content: "The service is healthy." },
        { type: "message", role: "user", content: "Bind it to 192.0.2.1." }
      ]
    })).toEqual({
      results: [],
      followUpInput: [],
      supersedePendingRun: false,
      supersedingTurnAborted: false,
      supersededToolCallIds: []
    });
  });
  it("classifies a missing tool result only when a new user follows that call", () => {
    expect(responseToolContinuation({
      input: [
        { type: "message", role: "user", content: "Inspect the service." },
        { type: "function_call", call_id: "call-exec", name: "exec", arguments: "{}" },
        { type: "message", role: "user", content: "Stop and handle the tunnel instead." }
      ]
    })).toEqual({
      results: [],
      followUpInput: [{ type: "message", role: "user", content: "Stop and handle the tunnel instead." }],
      supersedePendingRun: true,
      supersedingTurnAborted: false,
      supersededToolCallIds: ["call-exec"]
    });

    expect(responseToolContinuation({
      input: [
        { type: "message", role: "user", content: "Inspect the service." },
        { type: "function_call", call_id: "call-exec", name: "exec", arguments: "{}" },
        { type: "function_call_output", call_id: "call-exec", output: "done" },
        { type: "message", role: "developer", content: "dynamic runtime context" }
      ]
    })).toEqual({
      results: [{ callId: "call-exec", output: "done", isError: false }],
      followUpInput: [],
      supersedePendingRun: false,
      supersedingTurnAborted: false,
      supersededToolCallIds: []
    });
  });
  it("keeps a deferred user turn out of a later tool-result continuation", () => {
    expect(responseToolContinuation({
      input: [
        { type: "message", role: "user", content: "Inspect the service." },
        { type: "function_call", call_id: "call-1", name: "exec", arguments: "{}" },
        { type: "function_call_output", call_id: "call-1", output: "aborted" },
        { type: "message", role: "user", content: "Handle the tunnel instead." },
        { type: "function_call", call_id: "call-2", name: "read", arguments: "{}" },
        { type: "function_call_output", call_id: "call-2", output: "contents" }
      ]
    })).toEqual({
      results: [{ callId: "call-2", output: "contents", isError: false }],
      followUpInput: [],
      supersedePendingRun: false,
      supersedingTurnAborted: false,
      supersededToolCallIds: []
    });
  });
  it("uses previous Responses state to identify a superseding user-only input", () => {
    expect(responseToolContinuation(
      { input: "Handle the tunnel instead." },
      {
        previousInputItems: [{ type: "message", role: "user", content: "Inspect the service." }],
        previousOutput: [{ type: "function_call", call_id: "call-exec", name: "exec", arguments: "{}" }]
      }
    )).toEqual({
      results: [],
      followUpInput: ["Handle the tunnel instead."],
      supersedePendingRun: true,
      supersedingTurnAborted: false,
      supersededToolCallIds: ["call-exec"]
    });
  });
  it("allows tool-result replay only when every trailing output matches an earlier call", () => {
    const matchingInput = [
      { type: "function_call", call_id: "call-1", name: "read", arguments: "{}" },
      { type: "custom_tool_call", call_id: "call-2", name: "exec", input: "pwd" },
      { type: "function_call_output", call_id: "call-1", output: "contents" },
      { type: "custom_tool_call_output", call_id: "call-2", output: "/workspace" }
    ];

    expect(responseToolResultsCanReplay({ input: matchingInput })).toBe(true);
    expect(responseToolResultsCanReplay({
      input: [{ type: "function_call_output", call_id: "call-orphan", output: "done" }]
    })).toBe(false);
    expect(responseToolResultsCanReplay({
      input: [
        ...matchingInput,
        { type: "function_call_output", call_id: "call-orphan", output: "done" }
      ]
    })).toBe(false);
    expect(responseToolResultsCanReplay({
      input: [
        { type: "function_call", call_id: "call-duplicate", name: "read", arguments: "{}" },
        { type: "function_call", call_id: "call-duplicate", name: "read", arguments: "{}" },
        { type: "function_call_output", call_id: "call-duplicate", output: "done" }
      ]
    })).toBe(false);
    expect(responseToolResultsCanReplay(
      { input: [{ type: "function_call_output", call_id: "call-previous", output: "done" }] },
      { previousOutput: [{ type: "function_call", call_id: "call-previous", name: "read", arguments: "{}" }] }
    )).toBe(true);
  });
  it("preserves bridge status and code in terminal Responses failures", () => {
    const event = new TextDecoder().decode(responseFailedEvent({
      id: "resp_auth",
      created: 1_782_371_200,
      model: "cursor-grok",
      error: new HttpError("Missing or invalid authorization", 401, "unauthorized"),
      sequenceNumber: 2
    }));
    const data = JSON.parse(event.match(/^data: (.+)$/m)?.[1] ?? "{}");

    expect(event).toContain("event: response.failed");
    expect(data).toEqual({
      type: "response.failed",
      sequence_number: 2,
      response: expect.objectContaining({
        id: "resp_auth",
        object: "response",
        created_at: 1_782_371_200,
        model: "cursor-grok",
        status: "failed",
        error: {
          type: "cursor_error",
          code: "unauthorized",
          message: "Missing or invalid authorization",
          param: null,
          status_code: 401
        }
      })
    });
  });
  it("uses a deterministic fallback for unknown Responses stream failures", () => {
    const event = new TextDecoder().decode(responseFailedEvent({
      id: "resp_unknown",
      created: 1_782_371_200,
      model: "cursor-grok",
      error: "boom"
    }));
    const data = JSON.parse(event.match(/^data: (.+)$/m)?.[1] ?? "{}");

    expect(data.response.error).toEqual({
      type: "cursor_error",
      code: "cursor_stream_error",
      message: "Stream failed",
      param: null,
      status_code: 500
    });
  });
  it("extracts image tool outputs without replaying data URLs as text", () => {
    const prepared = prepareResponsesRequest(
      {
        model: "cursor-grok",
        input: [
          { type: "custom_tool_call", call_id: "call_image", name: "inspect", input: "return image" },
          {
            type: "custom_tool_call_output",
            call_id: "call_image",
            output: [
              { type: "input_text", text: "screenshot captured" },
              { type: "input_image", image_url: "data:image/png;base64,AQID" }
            ]
          }
        ]
      },
      { id: "cursor-grok" }
    );

    expect(prepared.prompt.text.split("screenshot captured")).toHaveLength(2);
    expect(prepared.prompt.text).toContain("[image]");
    expect(prepared.prompt.text).not.toContain("data:image");
    expect(prepared.prompt.text).not.toContain("AQID");
    expect(prepared.prompt.images).toEqual([
      { mimeType: "image/png", data: "AQID" }
    ]);
  });
  it("converts chat messages and image URLs into Cursor prompts", () => {
    const prepared = prepareChatRequest(
      {
        model: "composer-2.5",
        messages: [
          { role: "system", content: "Be terse." },
          {
            role: "user",
            content: [
              { type: "text", text: "What is this?" },
              { type: "image_url", image_url: { url: "https://example.com/image.png", width: 640, height: 480 } }
            ]
          }
        ],
        max_tokens: 50
      },
      { id: "composer-2.5" }
    );
    expect(prepared.prompt.text).toContain("SYSTEM: Be terse.");
    expect(prepared.prompt.text).toContain("USER: What is this?");
    expect(prepared.prompt.text).toContain("within about 50 output tokens");
    expect(prepared.prompt.images).toEqual([{ url: "https://example.com/image.png", dimension: { width: 640, height: 480 } }]);
  });
  it("converts Responses input images into Cursor prompts", () => {
    const prepared = prepareResponsesRequest(
      {
        model: "composer-2.5",
        input: [
          {
            role: "user",
            content: [
              { type: "input_text", text: "What is in this image?" },
              {
                type: "input_image",
                image_url: {
                  url: "data:image/jpeg;base64,AQID",
                  width: 320,
                  height: 240
                }
              }
            ]
          }
        ]
      },
      { id: "composer-2.5" }
    );

    expect(prepared.prompt.text).toContain("USER: What is in this image?");
    expect(prepared.prompt.images).toEqual([
      { mimeType: "image/jpeg", data: "AQID", dimension: { width: 320, height: 240 } }
    ]);
  });
  it("keeps only follow-up content, images and output constraints in incremental prompts", () => {
    const followUp = [{ role: "user", content: [
      { type: "input_text", text: "NEW_USER_INPUT" },
      { type: "input_image", image_url: "data:image/png;base64,AQID" }
    ] }];
    const prompt = prepareResponsesFollowUpPrompt({
      model: "cursor-grok", instructions: "STABLE_INSTRUCTIONS".repeat(1000),
      input: [{ type: "additional_tools", tools: [{ type: "function", name: "read", parameters: { type: "object" } }] }],
      max_output_tokens: 200
    }, { id: "cursor-grok" }, followUp)!;
    expect(prompt.text).toMatch(/^INPUT:\nUSER: NEW_USER_INPUT\n\[image\]/);
    expect(prompt.text).not.toContain("STABLE_INSTRUCTIONS");
    expect(prompt.text).not.toContain("You are serving");
    expect(prompt.text).toContain("Keep the answer within about 200 output tokens.");
    expect(prompt.images).toEqual([{ mimeType: "image/png", data: "AQID" }]);
  });
  it("converts Responses input arrays", () => {
    const prepared = prepareResponsesRequest(
      {
        model: "composer-2.5",
        instructions: "Use JSON.",
        input: [{ role: "user", content: [{ type: "input_text", text: "hello" }] }],
        text: { format: { type: "json_object" } }
      },
      { id: "composer-2.5" }
    );
    expect(prepared.prompt.text).toContain("INSTRUCTIONS:");
    expect(prepared.prompt.text).toContain("USER: hello");
    expect(prepared.prompt.text).toContain("valid JSON object");
    expect(prepared.trajectoryUserInputs).toEqual(["hello"]);
  });
  it("records canonical Responses transcript items at their rendered prompt offsets", () => {
    const prepared = prepareResponsesRequest({
      model: "composer-2.5",
      instructions: "Keep the bootstrap stable.",
      input: [
        { type: "message", id: "msg_transport", status: "completed", role: "user", content: "inspect" },
        { type: "reasoning", summary: [] },
        { type: "function_call", id: "fc_transport", call_id: "call_read", name: "read", arguments: "{\"path\":\"README.md\"}" },
        { type: "function_call_output", call_id: "call_read", output: "contents" },
        { type: "message", role: "assistant", content: "done" }
      ],
      max_output_tokens: 200
    }, { id: "composer-2.5" });

    const context = prepared.agentContext;
    expect(context?.bootstrap).toMatch(/INSTRUCTIONS:\nKeep the bootstrap stable\.\n\nINPUT:\n$/);
    expect(context?.transcriptItems.map((item) => item.value)).toEqual([
      { type: "message", role: "user", text: "inspect", imageCount: 0 },
      { type: "tool_call", callId: "call_read", name: "read", arguments: { path: "README.md" } },
      { type: "tool_output", callId: "call_read", output: "contents", imageCount: 0, isError: false },
      { type: "message", role: "assistant", text: "done", imageCount: 0 }
    ]);
    expect(prepared.trajectoryUserInputs).toEqual([]);
    expect(context?.transcriptItems.map((item, index, items) => prepared.prompt.text.slice(
      item.offset,
      index + 1 < items.length ? items[index + 1].offset - 1 : context.transcriptEndOffset
    ))).toEqual([
      "USER: inspect",
      'ASSISTANT TOOL_CALLS: [{"id":"call_read","type":"function","function":{"name":"read","arguments":"{\\\"path\\\":\\\"README.md\\\"}"}}]',
      expect.stringContaining("TOOL RESULT (name=read tool_call_id=call_read): contents"),
      "ASSISTANT: done"
    ]);
    expect(prepared.prompt.text.slice(context?.transcriptEndOffset)).toContain("OUTPUT CONSTRAINTS:");
    expect(context?.promptTextChars).toBe(prepared.prompt.text.length);
  });
  it("rejects a non-object reasoning configuration", () => {
    expect(() => prepareResponsesRequest({
      model: "cursor-grok",
      input: "Inspect the repository",
      reasoning: "detailed"
    }, { id: "cursor-grok" })).toThrowError(expect.objectContaining({
      status: 400,
      code: "invalid_request_error",
      param: "reasoning"
    }));
  });
  it("rejects unknown reasoning summary values", () => {
    expect(() => prepareResponsesRequest({
      model: "cursor-grok",
      input: "Inspect the repository",
      reasoning: { summary: "verbose" }
    }, { id: "cursor-grok" })).toThrowError(expect.objectContaining({
      status: 400,
      code: "unsupported_value",
      param: "reasoning.summary"
    }));
  });
  it("drops portable reasoning history from fresh-Agent prompt reconstruction", () => {
    const prepared = prepareResponsesRequest({
      model: "cursor-grok",
      input: [
        { type: "message", role: "user", content: "Inspect the repository" },
        {
          type: "reasoning",
          id: "rs_previous",
          summary: [{ type: "summary_text", text: "Private prior trace" }],
          encrypted_content: null
        },
        { type: "message", role: "assistant", content: "I found the entry point." }
      ]
    }, { id: "cursor-grok" });

    expect(prepared.prompt.text).not.toContain("Private prior trace");
    expect(prepared.responseInputItems).not.toContainEqual(expect.objectContaining({ type: "reasoning" }));
    expect(prepared.prompt.text).toContain("I found the entry point.");
  });
  it("rejects non-empty encrypted reasoning before starting a Responses run", () => {
    expect(() => prepareResponsesRequest({
      model: "cursor-grok",
      stream: true,
      input: [{
        type: "reasoning",
        summary: [{ type: "summary_text", text: "Prior trace" }],
        encrypted_content: "opaque-provider-state"
      }]
    }, { id: "cursor-grok" })).toThrowError(expect.objectContaining({
      status: 400,
      code: "invalid_encrypted_content",
      param: "input[0].encrypted_content"
    }));
  });
  it("accepts Responses function tools with auto and carries function outputs into the prompt", () => {
    const prepared = prepareResponsesRequest(
      {
        model: "composer-2.5",
        input: [
          { role: "user", content: [{ type: "input_text", text: "build a todo app in vite 8 and react" }] },
          { type: "function_call", call_id: "call_1", name: "glob", arguments: "{\"pattern\":\"*\"}" },
          { type: "function_call_output", call_id: "call_1", output: "[]" }
        ],
        tools: [
          {
            type: "function",
            name: "glob",
            description: "Find files",
            parameters: { type: "object", properties: { pattern: { type: "string" } }, required: ["pattern"] }
          }
        ],
        tool_choice: "auto"
      },
      { id: "composer-2.5" }
    );

    expect(prepared.tools).toEqual([
      {
        name: "glob",
        description: "Find files",
        parameters: { type: "object", properties: { pattern: { type: "string" } }, required: ["pattern"] }
      }
    ]);
    expect(prepared.prompt.mode).toBe("agent");
    expect(prepared.prompt.text).not.toContain("LOCAL TOOL INVENTORY:");
    expect(prepared.prompt.text).not.toContain("SDK TOOL ROUTING MAP:");
    expect(prepared.prompt.text).toContain("TOOL RESULT (name=glob tool_call_id=call_1): []");
    expect(prepared.prompt.text).not.toContain("TOOL CHOICE:");
    expect(prepared.responseMetadata.tools).toEqual([
      {
        type: "function",
        name: "glob",
        description: "Find files",
        parameters: { type: "object", properties: { pattern: { type: "string" } }, required: ["pattern"] }
      }
    ]);
  });
  it("accepts Responses tool_choice none", () => {
    const prepared = prepareResponsesRequest(
      {
        model: "composer-2.5",
        input: "hello",
        tools: [{
          type: "function",
          name: "glob",
          parameters: { type: "object", properties: { pattern: { type: "string" } } }
        }],
        tool_choice: "none"
      },
      { id: "composer-2.5" }
    );

    expect(prepared.tools).toEqual([]);
    expect(prepared.prompt.mode).toBe("ask");
  });
  it("does not advertise unsupported response storage", () => {
    const prepared = prepareResponsesRequest(
      { model: "composer-2.5", input: "hello" },
      { id: "composer-2.5" }
    );
    expect(prepared.responseMetadata.store).toBe(false);

    let caught: unknown;
    try {
      prepareResponsesRequest(
        { model: "composer-2.5", input: "hello", store: true },
        { id: "composer-2.5" }
      );
    } catch (error) {
      caught = error;
    }
    expect(caught).toMatchObject({
      status: 400,
      code: "unsupported_parameter",
      param: "store"
    });
  });
  it("rejects unsupported Responses tool_choice values", () => {
    const unsupported = [
      "required",
      { type: "function", name: "glob" },
      { type: "allowed_tools", mode: "required", tools: [{ type: "function", name: "glob" }] }
    ];

    for (const toolChoice of unsupported) {
      let caught: unknown;
      try {
        prepareResponsesRequest(
          {
            model: "composer-2.5",
            input: "hello",
            tools: [{ type: "function", name: "glob", parameters: { type: "object" } }],
            tool_choice: toolChoice
          },
          { id: "composer-2.5" }
        );
      } catch (error) {
        caught = error;
      }

      expect(caught).toMatchObject({
        status: 400,
        code: "unsupported_parameter",
        param: "tool_choice"
      });
    }
  });
  it.each(["read", "exec", "write", "edit", "unknown_tool"])(
    "renders large %s results once without repeating call arguments",
    (name) => {
      const output = "UNIQUE_RESULT_PAYLOAD " + "large result line\n".repeat(10000);
      const args = { path: "UNIQUE_ARGUMENT_PATH", body: "input body" };
      const prepared = prepareResponsesRequest({
        model: "cursor-grok",
        input: [
          { type: "function_call", call_id: "call_large", name, arguments: JSON.stringify(args) },
          { type: "function_call_output", call_id: "call_large", output }
        ],
        tools: [{ type: "function", name, parameters: { type: "object" } }]
      }, { id: "cursor-grok" });

      expect(prepared.prompt.text.split("UNIQUE_RESULT_PAYLOAD")).toHaveLength(2);
      expect(prepared.prompt.text.split("UNIQUE_ARGUMENT_PATH")).toHaveLength(2);
      const context = prepared.agentContext!;
      expect(prepared.prompt.text.slice(context.transcriptItems[1].offset, context.transcriptEndOffset))
        .toBe(`TOOL RESULT (name=${name} tool_call_id=call_large): ${output}`);
      expect(prepared.promptChars).toBeLessThan(output.length + 2000);
      expect(context.transcriptItems[1].value).toEqual({
        type: "tool_output", callId: "call_large", output, imageCount: 0, isError: false
      });
    }
  );
  it("preserves raw JSON, empty results and custom errors with their call identity", () => {
    const jsonOutput = '{"exitCode":1,"stdout":"","stderr":"permission denied"}';
    const prepared = prepareResponsesRequest({
      model: "cursor-grok",
      input: [
        { type: "function_call", call_id: "call_shell", name: "bash", arguments: '{"command":"npm test","timeout":120}' },
        { type: "function_call_output", call_id: "call_shell", output: jsonOutput },
        { type: "custom_tool_call", call_id: "call_custom", name: "exec", input: "unique_custom_input()" },
        { type: "custom_tool_call_output", call_id: "call_custom", output: "custom failure", is_error: true },
        { type: "function_call_output", call_id: "call_without_history", output: "" }
      ]
    }, { id: "cursor-grok" });
    const context = prepared.agentContext!;
    const resultText = (index: number) => prepared.prompt.text.slice(
      context.transcriptItems[index].offset,
      index + 1 < context.transcriptItems.length ? context.transcriptItems[index + 1].offset - 1 : context.transcriptEndOffset
    );
    expect(resultText(1)).toBe(`TOOL RESULT (name=bash tool_call_id=call_shell): ${jsonOutput}`);
    expect(resultText(3)).toBe("TOOL RESULT (name=exec tool_call_id=call_custom is_error=true): custom failure");
    expect(resultText(4)).toBe("TOOL RESULT (tool_call_id=call_without_history): [empty]");
    expect(prepared.prompt.text.split("unique_custom_input()")).toHaveLength(2);
    expect(context.transcriptItems[3].value).toMatchObject({ isError: true, output: "custom failure" });
  });
  it("returns OpenAI-shaped response objects", () => {
    const chat = chatCompletionResponse({
      id: "chatcmpl_test",
      created: 1,
      model: "composer-2.5",
      text: "hello",
      promptChars: 20
    });
    expect(chat).toMatchObject({
      object: "chat.completion",
      choices: [{ message: { role: "assistant", content: "hello" } }],
      usage: {
        cost: {
          estimated: true,
          pricing: {
            input_per_million_tokens_usd: 0.5,
            output_per_million_tokens_usd: 2.5
          }
        }
      }
    });

    const response = responseObject({
      id: "resp_test",
      created: 1,
      model: "composer-2.5",
      text: "hello",
      promptChars: 20
    });
    expect(response).toMatchObject({
      object: "response",
      output: [{ type: "message", content: [{ type: "output_text", text: "hello" }] }],
      usage: {
        cost: {
          estimated: true,
          pricing: {
            input_per_million_tokens_usd: 0.5,
            output_per_million_tokens_usd: 2.5
          }
        }
      }
    });

  });
  it("keeps Cursor SDK cache usage out of OpenAI context accounting", () => {
    const usage = {
      inputTokens: 12000,
      outputTokens: 80,
      cacheReadTokens: 10000,
      cacheWriteTokens: 1500,
      totalTokens: 12080,
      reasoningTokens: 20
    };
    const chat = chatCompletionResponse({
      id: "chatcmpl_cache",
      created: 1,
      model: "grok-4.6[fast=true,effort=high]",
      text: "done",
      promptChars: 10,
      usage
    });
    expect(chat).toMatchObject({
      usage: {
        prompt_tokens: 3,
        completion_tokens: 80,
        total_tokens: 83,
        prompt_tokens_details: { cached_tokens: 0, cache_write_tokens: 0 },
        completion_tokens_details: { reasoning_tokens: 20 }
      }
    });

    const response = responseObject({
      id: "resp_cache",
      created: 1,
      model: "grok-4.6[fast=true,effort=high]",
      text: "done",
      promptChars: 10,
      usage
    });
    expect(response).toMatchObject({
      usage: {
        input_tokens: 3,
        output_tokens: 80,
        total_tokens: 83,
        input_tokens_details: { cached_tokens: 0, cache_write_tokens: 0 },
        output_tokens_details: { reasoning_tokens: 20 }
      }
    });
  });
  it("emits an OpenAI-style final usage chunk for streamed chat", () => {
    const chunk = new TextDecoder().decode(
      chatUsageChunk({
        id: "chatcmpl_test",
        created: 1,
        model: "composer-2.5",
        promptChars: 20,
        completionChars: 5
      })
    );

    expect(chunk).toContain('"choices":[]');
    expect(chunk).toContain('"usage"');
    expect(chunk).toContain('"total_tokens"');
    expect(chunk).toContain('"total_usd"');
  });
});
