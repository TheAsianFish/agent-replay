import { expect, test, type Page } from "@playwright/test";

function watch(page: Page): { errors: string[]; origins: Set<string> } {
  const seen = { errors: [] as string[], origins: new Set<string>() };
  page.on("console", (message) => {
    if (message.type() === "error") seen.errors.push(message.text());
  });
  page.on("pageerror", (error) => seen.errors.push(error.message));
  page.on("request", (request) => {
    if (request.url().startsWith("http")) seen.origins.add(new URL(request.url()).origin);
  });
  return seen;
}

const ops = (page: Page) => page.locator(".row").evaluateAll((rows) => rows.map((r) => (r as HTMLElement).dataset["op"]));

test("the default pair shows a passing recording beside a failing run", async ({ page }) => {
  const seen = watch(page);
  await page.goto("./");
  await expect(page.locator("#lede")).toContainText("the same agent passed 10");
  await expect(page.locator("#lede")).toContainText("9 never booked the right flight; 1 had booked it and was stopped");
  await expect(page.locator("#lede")).toContainText("0.043");
  await expect(page.locator("#left-info")).toContainText("committed recording");
  await expect(page.locator("#right-info")).toContainText("committed run");
  await expect(page.locator("#runs button")).toHaveCount(20);
  await expect(page.locator(".row").first()).toContainText("search_flights");
  expect(await ops(page)).toEqual(["same", "removed"]);
  await expect(page.getByTestId("score")).toHaveText("10 / 20 passed");
  await expect(page.getByTestId("interval")).toContainText("Wald interval [0.28, 0.72]");
  await expect(page.getByTestId("decision")).toContainText("The gate fails: fixed 20 runs");
  await expect(page.locator("#reference")).toContainText("pass^8 <25% in retail");
  expect(seen.errors).toEqual([]);
  expect([...seen.origins]).toHaveLength(1);
});

test("another arm and run change the rows and the verdict", async ({ page }) => {
  await page.goto("./");
  await page.getByRole("button", { name: "Run 4, passed" }).click();
  await expect.poll(() => ops(page)).toEqual(["same", "same"]);
  await expect(page.locator("#verdict")).toContainText("Every check passed.");

  await page.getByRole("button", { name: /Smaller model/ }).click();
  await expect.poll(() => ops(page)).toEqual(["same", "changed"]);
  await expect(page.locator(".row").nth(1)).toContainText("AS330");
  await expect(page.locator("#verdict")).toContainText("rule:writes_match");
  await expect(page.getByTestId("score")).toHaveText("0 / 20 passed");
  await expect(page.getByTestId("interval")).toContainText("Not informative");

  // A run on the left instead of the recording, and the address reproduces the pair.
  await page.locator("#left").selectOption({ label: "Nothing changed, run 1 (failed)" });
  await expect.poll(() => ops(page)).toEqual(["same", "added"]);
  await page.reload();
  await expect(page.locator("#left-info")).toContainText("failed");
  await expect.poll(() => ops(page)).toEqual(["same", "added"]);
});

test("a retail task shows full steps and labels the scripted side", async ({ page }) => {
  const seen = watch(page);
  await page.goto("./");
  await page.locator("#scenario").selectOption("cancel_pending_laptop");
  await expect(page.locator("#left-info")).toContainText("scripted stand-in, not a model");
  await expect(page.locator(".row")).toHaveCount(11);
  await expect(page.getByTestId("score")).toHaveText("5 / 5 passed");
  await page.locator(".change summary").first().click();
  await expect(page.locator(".change pre").first()).toBeVisible();
  expect(seen.errors).toEqual([]);
});

test("recomputing in the browser matches the build, from this origin only", async ({ page }) => {
  const seen = watch(page);
  await page.goto("./");
  await expect(page.locator(".row")).toHaveCount(2);
  await page.getByRole("button", { name: /Recompute in your browser/ }).click();
  await expect(page.locator("#recompute-status")).toContainText("matches the build", { timeout: 45_000 });
  expect(seen.errors).toEqual([]);
  expect([...seen.origins]).toHaveLength(1);
});

test("a diff that does not match is reported, not hidden", async ({ page }) => {
  // One cost altered in the served file: the recomputed text must be called different.
  await page.route("**/data/diffs/*.json", async (route) => {
    const response = await route.fetch();
    await route.fulfill({ response, body: (await response.text()).replace('"distance":1.0', '"distance":1.5') });
  });
  await page.goto("./");
  await expect(page.locator("#summary")).toContainText("distance 1.5");
  await page.getByRole("button", { name: /Recompute in your browser/ }).click();
  await expect(page.locator("#recompute-status")).toContainText("differs from the build", { timeout: 45_000 });
});

test("a diff that cannot load leaves no other pair's rows under the new verdict", async ({ page }) => {
  await page.goto("./");
  await expect(page.locator(".row")).toHaveCount(2);
  await page.route("**/data/diffs/*.json", (route) => route.abort());
  await page.locator("#scenario").selectOption("cancel_pending_laptop");
  await expect(page.locator("#summary")).toContainText("Could not load the traces");
  await expect(page.locator(".row")).toHaveCount(0);
  await expect(page.locator("#recompute")).toBeDisabled();

  await page.unrouteAll();
  await page.locator("#scenario").selectOption("book_earliest_flight");
  await expect(page.locator(".row")).toHaveCount(2);
  await expect(page.locator("#recompute")).toBeEnabled();
});

test("a broken address falls back to the default pair", async ({ page }) => {
  await page.goto("./#%E0%A4%A");
  await expect(page.locator(".row")).toHaveCount(2);
  await expect(page.locator("#left-info")).toContainText("committed recording");
});
