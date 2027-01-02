// Feasibility test only (docs/demo-plan.md). Chromium is what limit 6 names: "desktop Chrome".
import { defineConfig } from "@playwright/test";

export default defineConfig({
  testDir: "./tests",
  testMatch: /browser\.spec\.mjs/,
  timeout: 15 * 60 * 1000, // a 568 MB model over a local server, plus a cold WASM start
  fullyParallel: false,
  workers: 1,
  reporter: [["list"]],
  use: {
    baseURL: "http://127.0.0.1:8123",
    trace: "off",
    video: "off",
    // DEMO_WEBGPU=1 drives the machine's own Chrome, which has a real WebGPU adapter; Playwright's
    // headless shell has none, with or without the unsafe-webgpu flags. Limit 6 is judged on the
    // default run, which is what the limit names: desktop Chrome with no GPU.
    channel: process.env.DEMO_WEBGPU === "1" ? "chrome" : undefined,
  },
  webServer: {
    command: "node tests/serve.mjs",
    url: "http://127.0.0.1:8123/health",
    reuseExistingServer: false,
    timeout: 60 * 1000,
  },
});
