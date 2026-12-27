"use strict";
const $ = (id) => document.getElementById(id);
const form = $("f"), input = $("q"), rerank = $("rerank");
const results = $("results"), meta = $("meta"), intro = $("intro");
let seq = 0;

function el(tag, attrs = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  for (const k of kids) e.append(k);
  return e;
}

function render(data, ms) {
  results.replaceChildren();
  intro.hidden = true;
  const n = data.results.length;
  meta.textContent = n
    ? `${n} results from ${data.n_docs.toLocaleString()} pages · ${(data.micros / 1000).toFixed(1)} ms in the engine, ${ms} ms total`
    : `No results among ${data.n_docs.toLocaleString()} pages. The small web is small; try fewer or broader words.`;
  const moved = (r, i) => {
    if (!r.cosine || !r.bm25_rank || r.bm25_rank === i + 1) return "";
    return r.bm25_rank > i + 1 ? ` · ↑ from #${r.bm25_rank}` : ` · ↓ from #${r.bm25_rank}`;
  };
  data.results.forEach((r, i) => {
    const snip = el("p", { class: "snippet" });
    for (const [text, hit] of r.snippet) snip.append(hit ? el("mark", {}, text) : text);
    const title = r.title || r.url;
    const display = r.url.replace(/^https?:\/\//, "").replace(/\/$/, "");
    results.append(el("li", {},
      el("a", { class: "title", href: r.url, rel: "noopener" }, title),
      el("div", { class: "url" }, display),
      snip,
      el("div", { class: "scores", title: "BM25 score, cosine similarity of page and query embeddings, and the rank BM25 alone gave" },
        `bm25 ${r.bm25.toFixed(2)}${r.cosine ? ` · cos ${r.cosine.toFixed(3)}` : ""}${moved(r, i)}`)));
  });
}

async function run(push = true) {
  const q = input.value.trim();
  if (!q) { results.replaceChildren(); meta.textContent = ""; intro.hidden = false; return; }
  const id = ++seq;
  const params = new URLSearchParams({ q, k: "10", rerank: rerank.checked ? "1" : "0" });
  if (push) history.pushState(null, "", `?q=${encodeURIComponent(q)}${rerank.checked ? "" : "&rerank=0"}`);
  document.title = `${q} · small-ws`;
  const t0 = performance.now();
  try {
    const res = await fetch(`/api/search?${params}`);
    const data = await res.json();
    if (id === seq) render(data, Math.round(performance.now() - t0));
  } catch (e) {
    if (id === seq) meta.textContent = "The search server did not answer.";
  }
}

form.addEventListener("submit", (e) => { e.preventDefault(); run(); });
rerank.addEventListener("change", () => run());
document.addEventListener("keydown", (e) => {
  if (e.key === "/" && document.activeElement !== input) { e.preventDefault(); input.focus(); input.select(); }
});
function fromUrl() {
  const p = new URLSearchParams(location.search);
  input.value = p.get("q") || "";
  rerank.checked = p.get("rerank") !== "0";
  run(false);
}
window.addEventListener("popstate", fromUrl);
fromUrl();
fetch("/api/search?q=&k=1").then((r) => r.json()).then((d) => {
  $("stats").textContent = `${d.n_docs.toLocaleString()} pages indexed`;
}).catch(() => {});
