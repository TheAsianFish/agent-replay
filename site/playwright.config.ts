import { defineConfig, devices } from "@playwright/test";

const port = Number(process.env["SITE_PORT"] ?? 4173);
const executablePath = process.env["PLAYWRIGHT_CHROMIUM_EXECUTABLE"];

/** Tests of the built site (`vite build` first), served as GitHub Pages would. */
export default defineConfig({
  testDir: "./e2e",
  forbidOnly: Boolean(process.env["CI"]),
  retries: 0,
  workers: 3,
  reporter: [["list"]],
  timeout: 60_000,
  use: {
    ...devices["Desktop Chrome"],
    baseURL: process.env["SITE_URL"] ?? `http://127.0.0.1:${port}/`,
    trace: "retain-on-failure",
    launchOptions: executablePath ? { executablePath } : {},
  },
  ...(process.env["SITE_URL"]
    ? {}
    : { webServer: { command: `node scripts/serve.mjs ${port}`, port, reuseExistingServer: false } }),
  projects: [
    { name: "smoke", testMatch: /smoke\.spec\.ts/, fullyParallel: true },
    // One at a time: it times things.
    { name: "measure", testMatch: /measure\.spec\.ts/, fullyParallel: false },
    { name: "screenshot", testMatch: /screenshot\.spec\.ts/, use: { viewport: { width: 1280, height: 1000 }, deviceScaleFactor: 1 } },
  ],
});
