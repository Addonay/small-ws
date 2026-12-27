// Records docs/demo.gif from a running `sws serve`.
// Needs puppeteer-core and a Chromium (here @sparticuz/chromium), plus ffmpeg:
//   npm i puppeteer-core @sparticuz/chromium
//   node scripts/record_demo.mjs http://127.0.0.1:8080 docs/demo.gif
import chromium from "@sparticuz/chromium";
import puppeteer from "puppeteer-core";
import { execFileSync } from "node:child_process";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const base = process.argv[2] ?? "http://127.0.0.1:8080";
const out = process.argv[3] ?? "docs/demo.gif";
const queries = (process.argv[4] ?? "sourdough starter|writing a compiler|mechanical keyboard").split("|");
const dir = mkdtempSync(join(tmpdir(), "demo-"));
const browser = await puppeteer.launch({ executablePath: await chromium.executablePath(), args: chromium.args, headless: true });
const page = await browser.newPage();
await page.setViewport({ width: 1000, height: 720, deviceScaleFactor: 1 });
await page.goto(base, { waitUntil: "networkidle0" });
let frame = 0;
const shot = async (repeat = 1) => {
  const path = join(dir, `f${String(frame).padStart(4, "0")}.png`);
  await page.screenshot({ path });
  frame++;
  for (let i = 1; i < repeat; i++) {
    execFileSync("cp", [path, join(dir, `f${String(frame).padStart(4, "0")}.png`)]);
    frame++;
  }
};
await shot(8);
for (const q of queries) {
  await page.click("#q", { clickCount: 3 });
  await page.keyboard.press("Backspace");
  for (const ch of q) {
    await page.keyboard.type(ch);
    await shot();
  }
  await page.keyboard.press("Enter");
  await page.waitForFunction(() => document.querySelectorAll("#results li").length > 0 || document.getElementById("meta").textContent.length > 0);
  await new Promise((r) => setTimeout(r, 150));
  await shot(28);
}
await browser.close();
execFileSync("ffmpeg", ["-y", "-loglevel", "error", "-framerate", "12", "-i", join(dir, "f%04d.png"),
  "-vf", "fps=12,scale=900:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96[p];[b][p]paletteuse=dither=bayer:bayer_scale=4", out]);
rmSync(dir, { recursive: true });
console.log(`wrote ${out} (${frame} frames)`);
