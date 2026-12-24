import { expect, test } from "@playwright/test";

/** The README's picture of the page: the default pair, as a visitor first sees it. */
test("screenshot", async ({ page }) => {
  await page.goto("./");
  await expect(page.locator(".row")).toHaveCount(2);
  await page.screenshot({ path: "../docs/screenshots/trace-viewer.png" });
});
