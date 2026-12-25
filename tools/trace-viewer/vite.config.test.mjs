import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";
import test from "node:test";

import { resolveConfig } from "vite";

const require = createRequire(import.meta.url);
const packageJsonPath = fileURLToPath(new URL("../../package.json", import.meta.url));
const configPath = fileURLToPath(new URL("./vite.config.mjs", import.meta.url));

test("Vite development config binds to loopback and keeps viewer API proxies", async () => {
  const config = await resolveConfig({ configFile: configPath }, "serve");

  assert.equal(config.server.host, "127.0.0.1");
  assert.equal(config.server.proxy["/api"], "http://127.0.0.1:4319");
  assert.equal(config.server.proxy["/health"], "http://127.0.0.1:4319");
});

test("direct Vite dependency includes the patched development server release", async () => {
  const packageJson = JSON.parse(await readFile(packageJsonPath, "utf8"));
  const installedVite = require("vite/package.json").version;
  const [major, minor, patch] = installedVite.split(".").map(Number);

  assert.match(packageJson.devDependencies.vite, /^\^8\.1\.7$/);
  assert.ok(major > 8 || (major === 8 && (minor > 1 || (minor === 1 && patch >= 7))),
    `expected Vite >=8.1.7, got ${installedVite}`);
});
