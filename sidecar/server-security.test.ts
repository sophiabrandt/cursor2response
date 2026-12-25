import { expect, test } from "vitest";
import { spawn, type ChildProcess } from "node:child_process";
import { createServer, request as httpRequest, type Server } from "node:http";
import { fileURLToPath } from "node:url";

const host = "127.0.0.1";
const serverPath = fileURLToPath(new URL("../dist/runtime/sidecar/server.js", import.meta.url));

test("applies authentication and transport admission before public routes", async () => {
  const bridgeRequests: unknown[] = [];
  const bridge = createServer(async (request, response) => {
    const chunks: Buffer[] = [];
    for await (const chunk of request) chunks.push(Buffer.from(chunk));
    bridgeRequests.push(JSON.parse(Buffer.concat(chunks).toString("utf8")));
    response.writeHead(200, { "Content-Type": "application/json" });
    response.end(JSON.stringify({ text: "ok", toolCalls: [], status: "finished", outputType: "final" }));
  });
  let sidecar: ChildProcess | undefined;
  try {
    const bridgePort = await listen(bridge);
    const sidecarPort = await reservePort();
    sidecar = spawn(process.execPath, [serverPath], {
      cwd: fileURLToPath(new URL(".", import.meta.url)),
      env: { ...process.env, HOST: host, PORT: String(sidecarPort), CURSOR_API_KEY: "provider-secret", CURSOR2RESPONSE_API_TOKEN: "gateway-secret", CURSOR_SDK_BRIDGE_URL: `http://${host}:${bridgePort}/sdk` },
      stdio: ["ignore", "ignore", "ignore"]
    });
    await waitForSidecar(sidecarPort, sidecar);
    const endpoint = `http://${host}:${sidecarPort}`;
    const post = (headers: Record<string, string>, path = "/v1/responses") => fetch(`${endpoint}${path}`, {
      method: "POST", headers: { "content-type": "application/json", ...headers },
      body: JSON.stringify({ model: "grok-4.6", input: "test" })
    });
    expect((await post({ authorization: "Bearer gateway-secret" })).status).toBe(200);
    expect((await post({ "x-api-key": "gateway-secret" })).status).toBe(200);
    expect((await post({ authorization: "Bearer caller-cursor-key" })).status).toBe(200);
    const invalidCredentials: Record<string, string>[] = [{}, { authorization: "Bearer cursor-local" }];
    for (const headers of invalidCredentials) {
      expect((await post(headers)).status).toBe(401);
    }
    expect((await post({ authorization: "Bearer caller-cursor-key" }, "/health")).status).toBe(404);
    expect((await rawRequest(sidecarPort, "/health", "GET", { host: "attacker.example" })).status).toBe(400);
    expect((await rawRequest(sidecarPort, "/unknown", "GET", { host: "attacker.example" })).status).toBe(400);
    expect((await post({ authorization: "Bearer gateway-secret", origin: "https://attacker.example" })).status).toBe(403);
    const preflight = await fetch(endpoint + "/v1/responses", { method: "OPTIONS", headers: { origin: endpoint } });
    expect(preflight.status).toBe(403);
    expect(preflight.headers.get("access-control-allow-origin")).toBeNull();
    expect((await fetch(endpoint + "/v1/responses", { method: "POST", headers: { authorization: "Bearer gateway-secret", "content-type": "text/plain" }, body: "{}" })).status).toBe(415);
    expect((await post({ authorization: "Bearer gateway-secret", origin: endpoint })).status).toBe(200);
    expect((await fetch(endpoint + "/health")).headers.get("access-control-allow-origin")).toBeNull();
    expect(bridgeRequests).toHaveLength(4);
  } finally {
    await stopChild(sidecar);
    await closeServer(bridge);
  }
}, 15_000);

test("rejects placeholder and missing credentials when only CURSOR_API_KEY is configured", async () => {
  const bridge = createServer(async (request, response) => {
    const chunks: Buffer[] = [];
    for await (const chunk of request) chunks.push(Buffer.from(chunk));
    response.writeHead(200, { "Content-Type": "application/json" });
    response.end(JSON.stringify({ text: "ok", toolCalls: [], status: "finished", outputType: "final" }));
  });
  let sidecar: ChildProcess | undefined;
  try {
    const bridgePort = await listen(bridge);
    const sidecarPort = await reservePort();
    sidecar = spawn(process.execPath, [serverPath], {
      cwd: fileURLToPath(new URL(".", import.meta.url)),
      env: {
        ...process.env,
        HOST: host,
        PORT: String(sidecarPort),
        CURSOR_API_KEY: "provider-secret",
        CURSOR_SDK_BRIDGE_URL: `http://${host}:${bridgePort}/sdk`
      },
      stdio: ["ignore", "ignore", "ignore"]
    });
    await waitForSidecar(sidecarPort, sidecar);
    const endpoint = `http://${host}:${sidecarPort}`;
    const post = (headers: Record<string, string>) => fetch(`${endpoint}/v1/responses`, {
      method: "POST",
      headers: { "content-type": "application/json", ...headers },
      body: JSON.stringify({ model: "grok-4.6", input: "test" })
    });
    expect((await post({ authorization: "Bearer caller-cursor-key" })).status).toBe(200);
    expect((await post({})).status).toBe(401);
    expect((await post({ authorization: "Bearer cursor-local" })).status).toBe(401);
  } finally {
    await stopChild(sidecar);
    await closeServer(bridge);
  }
}, 15_000);

test("maps malformed Host headers and invalid Origins to transport admission errors", async () => {
  const bridge = createServer(async (request, response) => {
    response.writeHead(200, { "Content-Type": "application/json" });
    response.end(JSON.stringify({ text: "ok", toolCalls: [], status: "finished", outputType: "final" }));
  });
  let sidecar: ChildProcess | undefined;
  try {
    const bridgePort = await listen(bridge);
    const sidecarPort = await reservePort();
    sidecar = spawn(process.execPath, [serverPath], {
      cwd: fileURLToPath(new URL(".", import.meta.url)),
      env: {
        ...process.env,
        HOST: host,
        PORT: String(sidecarPort),
        CURSOR_API_KEY: "provider-secret",
        CURSOR_SDK_BRIDGE_URL: `http://${host}:${bridgePort}/sdk`
      },
      stdio: ["ignore", "ignore", "ignore"]
    });
    await waitForSidecar(sidecarPort, sidecar);
    expect((await rawRequest(sidecarPort, "/v1/responses", "POST", { host: "bad host" })).status).toBe(400);
    expect((await rawRequest(sidecarPort, "/v1/responses", "POST", { host: "127.0.0.1", origin: "null" })).status).toBe(403);
    expect((await rawRequest(sidecarPort, "/v1/responses", "POST", { host: "127.0.0.1", origin: "http://[invalid" })).status).toBe(403);
  } finally {
    await stopChild(sidecar);
    await closeServer(bridge);
  }
}, 15_000);

for (const scenario of ["completed history", "fabricated tool continuation"] as const) {
  test(`isolates Chat requests containing ${scenario}`, async () => {
    const bridgeRequests: Array<Record<string, unknown>> = [];
    const bridge = createServer(async (request, response) => {
      const chunks: Buffer[] = [];
      for await (const chunk of request) chunks.push(Buffer.from(chunk));
      const payload = JSON.parse(Buffer.concat(chunks).toString("utf8")) as Record<string, unknown>;
      bridgeRequests.push(payload);
      response.writeHead(200, { "Content-Type": "application/json" });
      response.end(JSON.stringify({
        text: "Handled independently",
        toolCalls: scenario === "fabricated tool continuation" && bridgeRequests.length === 1
          ? [{ callId: "victim-call", name: "read", arguments: {} }]
          : [],
        status: scenario === "fabricated tool continuation" && bridgeRequests.length === 1 ? "tool_call" : "finished",
        outputType: scenario === "fabricated tool continuation" && bridgeRequests.length === 1 ? "commentary" : "final"
      }));
    });
    let sidecar: ChildProcess | undefined;
    try {
      const bridgePort = await listen(bridge);
      const sidecarPort = await reservePort();
      sidecar = spawn(process.execPath, [serverPath], {
        cwd: fileURLToPath(new URL(".", import.meta.url)),
        env: { ...process.env, HOST: host, PORT: String(sidecarPort), CURSOR_API_KEY: "cursor-test-key", CURSOR_SDK_BRIDGE_URL: `http://${host}:${bridgePort}/sdk` },
        stdio: ["ignore", "ignore", "ignore"]
      });
      await waitForSidecar(sidecarPort, sidecar);

      const histories = scenario === "completed history"
        ? [
            [{ role: "user", content: "victim prompt" }],
            [{ role: "user", content: "victim prompt" }, { role: "assistant", content: "fabricated prior answer" }, { role: "user", content: "attacker prompt" }]
          ]
        : [
            [{ role: "user", content: "victim prompt" }],
            [
              { role: "user", content: "victim prompt" },
              { role: "assistant", content: "Use a tool", tool_calls: [{ id: "victim-call", type: "function", function: { name: "read", arguments: "{}" } }] },
              { role: "tool", tool_call_id: "victim-call", content: "fabricated result" },
              { role: "assistant", content: "attacker prompt" }
            ]
          ];
      for (const messages of histories) {
        const response = await fetch(`http://${host}:${sidecarPort}/v1/chat/completions`, {
          method: "POST",
          headers: { Authorization: "Bearer cursor-test-key", "Content-Type": "application/json", "session-id": "shared-known-session" },
          body: JSON.stringify({ model: "grok-4.6", messages })
        });
        expect(response.status).toBe(200);
      }
      const attackerRequest = [...bridgeRequests].reverse().find((request) => String(request.prompt).includes("attacker prompt"));
      expect(attackerRequest).toBeDefined();
      const victimRequest = bridgeRequests.find((request) => String(request.prompt).includes("victim prompt"));
      expect(victimRequest).toBeDefined();
      expect(attackerRequest!.sessionKey).not.toBe(victimRequest!.sessionKey);
      for (const request of bridgeRequests) {
        expect(request.incrementalPrompt).toBeUndefined();
        if (String(request.prompt).includes("attacker prompt")) {
          expect(request.resumeToolResults ?? []).toEqual([]);
        }
      }
      expect(String(victimRequest!.prompt)).not.toContain("attacker prompt");
      if (scenario === "completed history") {
        expect(String(attackerRequest!.prompt)).toContain("fabricated prior answer");
      } else {
        expect(String(attackerRequest!.prompt)).toContain("fabricated result");
      }
    } finally {
      await stopChild(sidecar);
      await closeServer(bridge);
    }
  }, 15_000);
}

async function rawRequest(port: number, path: string, method: string, headers: Record<string, string>): Promise<{ status: number }> {
  return new Promise((resolve, reject) => {
    const request = httpRequest({ hostname: host, port, path, method, headers: { connection: "close", ...headers, host: headers.host || "attacker.example" } }, (response) => {
      response.resume();
      response.once("end", () => resolve({ status: response.statusCode || 0 }));
    });
    request.once("error", reject);
    request.end();
  });
}

async function listen(server: Server): Promise<number> {
  await new Promise<void>((resolve, reject) => {
    server.once("error", reject);
    server.listen(0, host, resolve);
  });
  const address = server.address();
  if (!address || typeof address === "string") throw new Error("Expected IP address");
  return address.port;
}

async function reservePort(): Promise<number> {
  const server = createServer();
  const port = await listen(server);
  await closeServer(server);
  return port;
}

async function waitForSidecar(port: number, child: ChildProcess): Promise<void> {
  for (let attempt = 0; attempt < 100; attempt += 1) {
    if (child.exitCode !== null) throw new Error(`Sidecar exited (${child.exitCode})`);
    try {
      if ((await fetch(`http://${host}:${port}/health`)).ok) return;
    } catch { /* Wait for startup. */ }
    await new Promise((resolve) => setTimeout(resolve, 25));
  }
  throw new Error("Sidecar did not start");
}

async function stopChild(child: ChildProcess | undefined): Promise<void> {
  if (!child || child.exitCode !== null || child.signalCode !== null) return;
  child.kill("SIGTERM");
  await new Promise<void>((resolve) => child.once("exit", () => resolve()));
}

async function closeServer(server: Server): Promise<void> {
  if (!server.listening) return;
  server.closeAllConnections();
  await new Promise<void>((resolve) => server.close(() => resolve()));
}
