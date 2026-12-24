import { chromium } from "playwright-core";
import assert from "node:assert/strict";
import fs from "node:fs";
const dir = "../../work/";
const results = [];
const b = await chromium.launch({ channel: "chrome" });
const p = await b.newPage({
  viewport: { width: 1366, height: 812 },
  acceptDownloads: true,
});
const errors = [];
p.on("pageerror", (e) => errors.push(e.message));
const btn = (name) => p.getByRole("button", { name, exact: true });
const capture = async (name) =>
  p.screenshot({ path: dir + name + ".png", fullPage: true });
const upload = (f) => p.locator("#video").setInputFiles(f);
try {
  await p.goto(process.env.ADFUSION_URL || "http://127.0.0.1:17334/");
  await p.waitForSelector("h1");
  await p.evaluate(() => document.fonts.ready);
  await capture("start33");
  for (const [file, msg] of [["big33.mp4", "720p"]]) {
    await upload(dir + file);
    await p
      .getByText(new RegExp(msg, "i"))
      .filter({ visible: true })
      .last()
      .waitFor({ timeout: 6000 });
    assert.match(
      await p.locator("[role=alert]").innerText(),
      new RegExp(msg, "i"),
    );
    console.log("Rejected", file);
  }
  for (const key of process.argv.length > 2
    ? process.argv.slice(2)
    : ["S01", "P03", "K03", "P04", "P02", "portrait"]) {
    const file = ["portrait", "vertical", "small", "extended", "long"].includes(
      key,
    )
      ? dir + key + "33.mp4"
      : "../../outputs/v03/v03/" + key + "/motion_original.mp4";
    if (key === "S01") {
      const transfer = await p.evaluateHandle(
        (bytes) => {
          const dt = new DataTransfer();
          dt.items.add(
            new File(
              [Uint8Array.from(atob(bytes), (c) => c.charCodeAt(0))],
              "Basketball.mp4",
              { type: "video/mp4" },
            ),
          );
          return dt;
        },
        fs.readFileSync(file, "base64"),
      );
      await p
        .locator(".drop")
        .dispatchEvent("drop", { dataTransfer: transfer });
    } else await upload(file);
    await p.waitForFunction(
      () => document.querySelector("video")?.readyState >= 2,
      null,
      { timeout: 10000 },
    );
    if (["portrait", "vertical", "small"].includes(key))
      await p.locator("#art").setInputFiles(dir + "adtest.jpg");
    if (key === "extended") await p.getByText(/Using the first 20/).waitFor();
    if (key === "long") {
      assert.equal(await p.locator("video").evaluate((v) => v.duration), 20);
      await btn("Reset").click();
      continue;
    }
    await btn("Generate").click();
    await p.locator("[role=status]").waitFor({ timeout: 5000 });
    const logs = [];
    for (let i = 0; i < 240; i++) {
      if (await p.locator(".alert,a[download]").count()) break;
      const t = await p.locator("[role=status]").allInnerTexts();
      logs.push(t[0]);
      if (i === 7) await capture("running33");
      await p.waitForTimeout(500);
    }
    console.log(key, logs.length, logs[4], await p.locator("body").innerText());
    if (await p.locator(".alert").count()) {
      assert.ok(["portrait", "P02", "small"].includes(key));
      assert.ok(await p.getByText("No suitable placement").count());
      await capture("reject33" + key);
      results.push({ key, reason: await p.locator(".alert").innerText() });
    } else {
      assert.notEqual(key, "P02");
      await p.waitForFunction(
        () =>
          [...document.querySelectorAll("video")].filter(
            (x) => x.readyState >= 2,
          ).length === 2,
      );
      await btn("Play").click();
      await p.waitForFunction(() =>
        [...document.querySelectorAll("video")].every(
          (v) => v.currentTime > 0.45,
        ),
      );
      await btn("Pause").click();
      const times = await p
        .locator("video")
        .evaluateAll((xs) => xs.map((v) => v.currentTime));
      assert.ok(Math.abs(times[0] - times[1]) < 0.1);
      await p.locator("input[type=range]").press("End");
      await p.locator("input[type=range]").press("Home");
      await btn("Fullscreen").click();
      await p.waitForFunction(() => !!document.fullscreenElement);
      await btn("Fullscreen").click();
      await p.waitForFunction(() => !document.fullscreenElement);
      await p.locator("summary").filter({ hasText: "Technical diagnostics" }).click();
      await p.waitForTimeout(300);
      await capture("result33" + key);
      for (const kind of ["tracking", "mask", "result"]) {
        await p.getByLabel("Processed view").selectOption(kind);
        await p.waitForFunction((k) => {
          const v = document.querySelectorAll("video")[1];
          return v?.currentSrc.endsWith(k) && v.readyState >= 2;
        }, kind);
      }
      const [download] = await Promise.all([
        p.waitForEvent("download"),
        p.locator("a[download]").click(),
      ]);
      await download.saveAs(dir + "browser-" + key + ".mp4");
      results.push({
        key,
        times,
        bytes: fs.statSync(dir + "browser-" + key + ".mp4").size,
        progress: logs,
        metrics: await p.locator("details").filter({ hasText: "Technical diagnostics" }).locator("dl").innerText(),
      });
      await p.locator("summary").filter({ hasText: "Technical diagnostics" }).click();
    }
    const [del] = await Promise.all([
      p.waitForResponse((r) => r.request().method() === "DELETE"),
      btn("Reset").click(),
    ]);
    assert.equal(del.status(), 200);
    await btn("Browse files").waitFor();
    fs.writeFileSync(dir + "browser33.json", JSON.stringify(results, null, 2));
  }
  assert.deepEqual(errors, []);
  console.log("BROWSER PASS");
} catch (e) {
  await capture("browsererr");
  console.log(errors, await p.locator("body").innerText());
  throw e;
} finally {
  await b.close();
}
