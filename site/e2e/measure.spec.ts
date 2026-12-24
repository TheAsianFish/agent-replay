/** H20.2 to H20.4: bytes for first paint and for the recompute, click to diff, equality per pair. */
import { cpus } from "node:os";
import { mkdirSync, writeFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { expect, test, type Page } from "@playwright/test";
import type { Index } from "../src/data";

const REPEATS = 5;
const OUT = resolve(process.env["SITE_MEASURE_OUT"] ?? "../.replay/site_measure.json");

/** Response body bytes as transferred (compressed), workers included. */
async function transferred(page: Page): Promise<() => { bytes: number; requests: number }> {
  let bytes = 0;
  let requests = 0;
  const pending: Promise<void>[] = [];
  page.context().on("requestfinished", (request) => {
    pending.push(
      request.sizes().then((s) => {
        bytes += s.responseBodySize + s.responseHeadersSize;
        requests += 1;
      }),
    );
  });
  return () => ({ bytes, requests });
}

const median = (values: number[]) => [...values].sort((a, b) => a - b)[Math.floor(values.length / 2)] ?? NaN;

async function recompute(page: Page) {
  const status = page.locator("#recompute-status");
  await page.locator("#recompute").click();
  await expect(status).toHaveClass(/match|mismatch/, { timeout: 60_000 });
  return {
    equal: (await status.getAttribute("class")) === "match",
    clickMs: Number(await status.getAttribute("data-click-ms")),
    importMs: Number(await status.getAttribute("data-import-ms")),
    diffMs: Number(await status.getAttribute("data-diff-ms")),
  };
}

test("measure", async ({ browser, baseURL }) => {
  test.setTimeout(180_000);
  const cold = [];
  for (let i = 0; i < REPEATS; i++) {
    const context = await browser.newContext(baseURL ? { baseURL } : {}); // an empty cache each time
    const page = await context.newPage();
    const total = await transferred(page);
    await page.goto("./");
    await expect(page.locator(".row")).toHaveCount(2);
    await page.waitForLoadState("networkidle");
    const paint = total();
    const { equal, clickMs, importMs } = await recompute(page);
    expect(equal).toBe(true);
    await page.waitForLoadState("networkidle");
    const after = total();
    cold.push({ paint, recomputeBytes: after.bytes - paint.bytes, clickMs, importMs });
    await context.close();
  }

  const context = await browser.newContext(baseURL ? { baseURL } : {});
  const page = await context.newPage();
  const index = (await (await page.request.get("data/index.json")).json()) as Index;
  const pairs: Record<string, { equal: boolean; diff_ms: number }> = {};
  let selectable = 0;
  await page.goto("./");
  for (const scenario of index.scenarios) {
    const runs = scenario.arms.flatMap((a) => a.runs);
    const lefts = [...scenario.left, ...(scenario.left_any_run ? runs : [])];
    selectable += lefts.length * runs.length;
    for (const [sides, id] of Object.entries(scenario.diffs)) {
      const [base, head] = sides.split("|");
      const left = lefts.find((r) => r.side === base);
      const run = runs.find((r) => r.side === head);
      if (!left || !run) throw new Error(`${sides} is not reachable from the page`);
      await page.evaluate((hash) => {
        location.hash = hash;
      }, [scenario.id, run.id, left.id].map(encodeURIComponent).join("|"));
      await expect(page.locator("#main")).toHaveAttribute("data-pair", id);
      const { equal, diffMs } = await recompute(page);
      pairs[id] = { equal, diff_ms: diffMs };
    }
  }
  expect(Object.keys(pairs).sort()).toEqual(Object.keys(index.diffs).sort());

  const result = {
    environment: { cpu: cpus()[0]?.model, logical_cpus: cpus().length, chromium: browser.version(), node: process.version },
    first_diff: { transferred_bytes: cold[0]?.paint.bytes, requests: cold[0]?.paint.requests },
    recompute: {
      transferred_bytes: cold[0]?.recomputeBytes,
      click_to_diff_ms: cold.map((c) => Math.round(c.clickMs)),
      click_to_diff_median_ms: Math.round(median(cold.map((c) => c.clickMs))),
      import_median_ms: Math.round(median(cold.map((c) => c.importMs))),
    },
    equality: { selectable_pairs: selectable, distinct_diffs: Object.keys(pairs).length, equal: Object.values(pairs).filter((p) => p.equal).length, pairs },
  };
  mkdirSync(dirname(OUT), { recursive: true });
  writeFileSync(OUT, `${JSON.stringify(result, null, 2)}\n`);
  console.log(JSON.stringify({ ...result, equality: { ...result.equality, pairs: undefined } }, null, 2), `\nwrote ${OUT}`);
  expect(result.equality.equal).toBe(result.equality.distinct_diffs);
});
