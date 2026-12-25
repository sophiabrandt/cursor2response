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

function parseSemver(specifier) {
  const match = /^(?:\^|~|>=)?(\d+)\.(\d+)\.(\d+)(?:[-+].*)?$/.exec(String(specifier || "").trim());
  assert.ok(match, `expected semver specifier, got ${JSON.stringify(specifier)}`);
  return match.slice(1).map(Number);
}

function isAtLeastVersion(actual, minimum) {
  const [actualMajor, actualMinor, actualPatch] = parseSemver(actual);
  const [minMajor, minMinor, minPatch] = minimum;
  if (actualMajor !== minMajor) return actualMajor > minMajor;
  if (actualMinor !== minMinor) return actualMinor > minMinor;
  return actualPatch >= minPatch;
}

test("direct Vite dependency includes the patched development server release", async () => {
  const packageJson = JSON.parse(await readFile(packageJsonPath, "utf8"));
  const declaredVite = packageJson.devDependencies.vite;
  const installedVite = require("vite/package.json").version;
  const minimumPatchedVite = [8, 1, 7];

  assert.ok(isAtLeastVersion(declaredVite, minimumPatchedVite),
    `expected declared Vite >=8.1.7 (GHSA-p4f5-76q4-ffq7), got ${declaredVite}`);
  assert.ok(isAtLeastVersion(installedVite, minimumPatchedVite),
    `expected installed Vite >=8.1.7 (GHSA-p4f5-76q4-ffq7), got ${installedVite}`);
});
