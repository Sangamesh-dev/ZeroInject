// Feasibility test only (docs/demo-plan.md). Chromium is what limit 6 names: "desktop Chrome".
import { defineConfig } from "@playwright/test";

export default defineConfig({
  testDir: "./tests",
  testMatch: /(browser|demo)\.spec\.mjs/,
  timeout: 15 * 60 * 1000, // a 568 MB model over a local server, plus a cold WASM start
  fullyParallel: false,
  workers: 1,
  reporter: [["list"]],
  use: {
    baseURL: "http://127.0.0.1:8123",
    trace: "off",
    video: "off",
    // DEMO_CHROME=1 drives the machine's own Chrome rather than Playwright's headless shell, which
    // is what limit 6 names: desktop Chrome. WebGPU is not used either way -- it was dropped.
    channel: process.env.DEMO_CHROME === "1" ? "chrome" : undefined,
  },
  webServer: {
    command: "node tests/serve.mjs",
    url: "http://127.0.0.1:8123/health",
    reuseExistingServer: false,
    timeout: 60 * 1000,
  },
});
