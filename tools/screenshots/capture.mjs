// Capture marketing screenshots of DocuChat with a scripted demo conversation.
//
// Search and sources are real (they come from the running server); only the answer text,
// citations, timings and model name are scripted, so the shots look like a Claude-backed
// deployment even when the server runs without an API key.
//
// Usage:  node tools/screenshots/capture.mjs [baseUrl]      (default http://localhost:8001)
// Needs:  Node 22+, Google Chrome, and a DocuChat server with the sample documents indexed.
import { spawn } from "node:child_process";
import { mkdirSync, writeFileSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const BASE = process.argv[2] || "http://localhost:8001";
const OUT = join(dirname(fileURLToPath(import.meta.url)), "../../docs/marketing/screenshots");
const CHROME = process.env.CHROME || "C:/Program Files/Google/Chrome/Application/chrome.exe";
const PORT = 9333;
const MODEL = "claude-opus-5-5";

const Q1 = "What does error E-4012 mean and what is the heaviest parcel I can send?";
const Q2 = "What happens if a parcel is delivered late?";
const Q3 = "How many days of annual leave do I get, and can I carry them over?";

// Answers quote the sample documents word for word, so the highlights land on real sentences.
const ANSWERS = [
  {
    q: Q1, ms: 2840, search: 212, inTok: 1876, outTok: 96,
    a: "**E-4012** means the parcel weight is missing from the booking, or it is above the **30 kg** limit [1].\n\n" +
       "That 30 kg is also the heaviest single parcel you can send, and no side may be longer than **120 cm** [2]. " +
       "For anything heavier or larger, book through Kohsar Freight, which quotes separately [2].",
    quotes: {
      1: ["E-4012 means the parcel weight is missing or is above the 30 kg limit."],
      2: ["The maximum weight for a single parcel is 30 kg.", "No side of the parcel may be longer than 120 cm.",
          "Heavier or larger shipments go through Kohsar Freight, which quotes separately."],
    },
  },
  {
    q: Q2, ms: 3120, search: 188, inTok: 2214, outTok: 118,
    a: "If a Zone A or Zone B parcel arrives **more than 2 working days** after the promised date, you get **50% of the shipping fee** back [1].\n\n" +
       "Two things to keep in mind:\n" +
       "- Delays caused by weather, strikes or road closures don't qualify [1].\n" +
       "- With no tracking scan for **10 days**, the parcel counts as lost, and the claim must be filed within **21 days** of booking [4].",
    quotes: {
      1: ["When a Zone A or Zone B parcel is delivered more than 2 working days after the promised date, the merchant receives a 50 percent refund of the shipping fee.",
          "Delays caused by weather, strikes or road closures are excluded."],
      4: ["A parcel is treated as lost when it has had no tracking scan for 10 days.",
          "Merchants must file a lost parcel claim within 21 days of the booking date."],
    },
  },
  {
    q: Q3, ms: 2510, search: 176, inTok: 1702, outTok: 88,
    a: "You get **21 days** of paid annual leave each calendar year [1].\n\n" +
       "Up to **7 unused days** carry over to the next year; anything beyond that lapses on **31 March** [1]. " +
       "Apply on form `HR-12` at least 10 working days before your leave starts [1].",
    quotes: {
      1: ["Confirmed employees receive 21 days of paid annual leave per calendar year.",
          "Leave requests must be submitted on form HR-12 at least 10 working days before the first day of leave.",
          "Up to 7 unused days carry over to the next year; any remaining balance lapses on 31 March."],
    },
  },
];

// [file name, css width, css height, device pixel ratio, theme, questions, hover point or null, mobile]
const SHOTS = [
  ["01-website-hero-dark", 1440, 900, 2, "dark", [Q1, Q2], [1230, 330]],
  ["02-website-hero-light", 1440, 900, 2, "light", [Q1, Q2], [1230, 330]],
  ["03-welcome-dark", 1440, 900, 2, "dark", [], [720, 380]],
  ["04-welcome-light", 1440, 900, 2, "light", [], [720, 380]],
  ["05-og-1200x630-dark", 1200, 630, 2, "dark", [Q1], [1010, 300]],
  ["06-og-1200x630-light", 1200, 630, 2, "light", [Q1], [1010, 300]],
  ["07-x-1600x900-dark", 1600, 900, 2, "dark", [Q1, Q2], [1370, 330]],
  ["08-square-1080-dark", 1440, 1440, 1.5, "dark", [Q1, Q2], [1230, 420]],
  ["09-portrait-1080x1350-dark", 1440, 1800, 1.5, "dark", [Q1, Q2, Q3], [1230, 420]],
  ["10-hr-leave-dark", 1440, 900, 2, "dark", [Q3], [1230, 300]],
  ["11-mobile-dark", 390, 844, 3, "dark", [Q1, Q3], null, true],
  ["12-mobile-light", 390, 844, 3, "light", [Q1, Q3], null, true],
];

// Runs in the page before its own scripts: sets the theme and scripts the chat replies.
function stage(cfg) {
  localStorage.setItem("docuchat-theme", cfg.theme);
  const realFetch = window.fetch.bind(window);
  window.fetch = async (url, opts) => {
    if (url === "/api/health") {
      const h = await (await realFetch(url)).json();
      h.llm.model = cfg.model;
      return new Response(JSON.stringify(h));
    }
    if (url === "/api/chat") {
      const demo = cfg.answers.find((a) => a.q === JSON.parse(opts.body).question);
      const raw = await (await realFetch(url, opts)).text();
      if (!demo) return new Response(raw);
      const ev = (name, data) => `event: ${name}\ndata: ${JSON.stringify(data)}\n\n`;
      let out = ev("sources", JSON.parse(raw.match(/^event: sources\ndata: (.*)$/m)[1])) + ev("token", { text: demo.a });
      for (const [n, quotes] of Object.entries(demo.quotes)) for (const quote of quotes) out += ev("citation", { n: Number(n), quote });
      out += ev("done", { total_ms: demo.ms, retrieval_ms: demo.search, usage: { input_tokens: demo.inTok, output_tokens: demo.outTok }, model: cfg.model });
      return new Response(out);
    }
    return realFetch(url, opts);
  };
}

// ---------- minimal Chrome DevTools Protocol client ----------
function connect(wsUrl) {
  const ws = new WebSocket(wsUrl);
  let id = 0;
  const pending = new Map();
  ws.onmessage = (m) => {
    const msg = JSON.parse(m.data);
    if (msg.id && pending.has(msg.id)) {
      const { resolve, reject } = pending.get(msg.id);
      pending.delete(msg.id);
      msg.error ? reject(new Error(msg.error.message)) : resolve(msg.result);
    }
  };
  const send = (method, params = {}) => new Promise((resolve, reject) => {
    pending.set(++id, { resolve, reject });
    ws.send(JSON.stringify({ id, method, params }));
  });
  return new Promise((resolve) => { ws.onopen = () => resolve({ send, close: () => ws.close() }); });
}
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function shoot([name, width, height, dpr, theme, questions, hover, mobile = false]) {
  const target = await (await fetch(`http://127.0.0.1:${PORT}/json/new?about:blank`, { method: "PUT" })).json();
  const page = await connect(target.webSocketDebuggerUrl);
  await page.send("Page.enable");
  await page.send("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: dpr, mobile });
  const cfg = { theme, model: MODEL, answers: ANSWERS };
  await page.send("Page.addScriptToEvaluateOnNewDocument", { source: `(${stage})(${JSON.stringify(cfg)})` });
  await page.send("Page.navigate", { url: BASE });
  await page.send("Runtime.evaluate", {
    awaitPromise: true,
    expression: `(async () => {
      const wait = (ms) => new Promise((r) => setTimeout(r, ms));
      while (!document.querySelector(".doc")) await wait(100);
      for (const q of ${JSON.stringify(questions)}) await ask(q);
      document.activeElement.blur();
      await wait(1500);
      document.getAnimations().forEach((a) => { if (a.effect.getTiming().iterations !== Infinity) a.finish(); });
    })()`,
  });
  if (hover) {
    await page.send("Input.dispatchMouseEvent", { type: "mouseMoved", x: hover[0], y: hover[1] });
    await sleep(900);
  }
  const { data } = await page.send("Page.captureScreenshot", { format: "png" });
  writeFileSync(join(OUT, `${name}.png`), Buffer.from(data, "base64"));
  console.log(`saved ${name}.png  (${width * dpr}x${height * dpr})`);
  page.close();
  await fetch(`http://127.0.0.1:${PORT}/json/close/${target.id}`);
}

mkdirSync(OUT, { recursive: true });
const profile = mkdtempSync(join(tmpdir(), "docuchat-shots-"));
const chrome = spawn(CHROME, [`--remote-debugging-port=${PORT}`, `--user-data-dir=${profile}`, "--headless=new",
  "--hide-scrollbars", "--no-first-run", "--no-default-browser-check", "about:blank"], { stdio: "ignore" });
try {
  for (let i = 0; ; i++) {
    try { await fetch(`http://127.0.0.1:${PORT}/json/version`); break; } catch { if (i > 50) throw new Error("Chrome did not start"); await sleep(200); }
  }
  for (const shot of SHOTS) await shoot(shot);
} finally {
  chrome.kill();
  await sleep(500);
  rmSync(profile, { recursive: true, force: true });
}
