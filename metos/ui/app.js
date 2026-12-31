const $ = (id) => document.getElementById(id);
const el = (tag, props = {}, ...kids) => {
  const { class: cls, ...rest } = props;
  const n = Object.assign(document.createElement(tag), rest);
  if (cls) n.className = cls;
  n.append(...kids.filter((k) => k != null && k !== false));
  return n;
};
const FIT = { memory: "Fits in memory", streamed: "Bigger than memory, streamed by Metos", no: "Too big for this Mac" };
const gb = (n) => `${n.toFixed(1)} GB`;

let status = {}, installed = [], catalog = [], busy = null;
let chats = load("metos.chats", []), current = chats[0]?.id ?? null;

function load(key, fallback) { try { return JSON.parse(localStorage.getItem(key)) ?? fallback; } catch { return fallback; } }
function save() { try { localStorage.setItem("metos.chats", JSON.stringify(chats.slice(0, 100))); } catch { /* full or blocked */ } }

let toastTimer;
function toast(text) { $("toast").textContent = text; clearTimeout(toastTimer); toastTimer = setTimeout(() => ($("toast").textContent = ""), 6000); }

async function api(path, body) {
  const r = await fetch(`/metos/${path}`, body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {});
  const data = await r.json();
  if (!r.ok) throw new Error(data.error);
  return data;
}
const attempt = async (fn) => { try { return await fn(); } catch (e) { toast(e.message === "Failed to fetch" ? "Metos is not running. Start it with: metos app" : e.message); } };

/* ---- views ---- */
function show(view) {
  for (const v of document.querySelectorAll(".view")) v.hidden = v.id !== view;
  for (const t of document.querySelectorAll(".tab")) t.toggleAttribute("aria-current", t.dataset.view === view);
  if (location.hash.slice(1) !== view) history.replaceState(null, "", `#${view}`);
  if (view === "chat") $("input").focus();
}
for (const t of document.querySelectorAll(".tab")) t.onclick = () => show(t.dataset.view);

/* ---- models ---- */
async function refreshModels() {
  ({ installed, catalog } = await api("models"));
  const chosen = $("model").value || localStorage.getItem("metos.model");
  $("model").replaceChildren(...(installed.length
    ? installed.map((m) => el("option", { value: m.name, textContent: `${m.name} (${gb(m.size_gb)})`, disabled: m.fit === "no" }))
    : [el("option", { value: "", textContent: "No models yet" })]));
  if (installed.some((m) => m.name === chosen)) $("model").value = chosen;
  $("installed").replaceChildren(...(installed.length ? installed.map(ownRow) : [
    el("p", {}, "Nothing here yet. "), el("button", { class: "primary", textContent: "Find a model", onclick: () => show("discover") })]));
  if (!$("query").value) $("results").replaceChildren(...catalog.map(catalogRow));
  if (!busy) renderThread();
}
const facts = (parts, fit) => el("div", { class: "facts" }, parts.filter(Boolean).join(", "), fit ? ". " : "", fit && el("span", { class: fit, textContent: FIT[fit] }));

function ownRow(m) {
  return el("div", { class: "model" }, el("b", { textContent: m.name }),
    m.name !== m.repo && el("p", { textContent: m.repo }),
    facts([gb(m.size_gb), m.bits && `${m.bits}-bit`, m.linked && "linked folder"], m.fit),
    el("div", { class: "do" },
      el("button", { textContent: m.linked ? "Unlink" : "Delete", class: "quiet", onclick: () => attempt(async () => {
        if (!confirm(m.linked ? `Unlink ${m.name}? The files stay on your Mac.` : `Delete ${m.name}? This frees ${gb(m.size_gb)}. You would have to download it again.`)) return;
        await api("delete", { model: m.repo }); await refreshModels();
      }) }),
      el("button", { textContent: "Chat", class: "primary", disabled: m.fit === "no", onclick: () => { $("model").value = m.name; pickModel(); show("chat"); } })));
}
function pullButton(repo, have) {
  const active = status.pulls?.some((p) => p.repo === repo && ["starting", "downloading"].includes(p.state));
  return el("button", { textContent: have ? "Downloaded" : active ? "Downloading" : "Download", disabled: have || active, class: have || active ? "quiet" : "primary",
    onclick: (e) => attempt(async () => { e.target.disabled = true; try { await api("pull", { model: repo }); e.target.textContent = "Downloading"; await tick(); } catch (x) { e.target.disabled = false; throw x; } }) });
}
const catalogRow = (m) => el("div", { class: "model" }, el("b", { textContent: m.name }), el("p", { textContent: m.about }),
  facts([m.params, gb(m.gb)], m.fit), el("div", { class: "do" }, pullButton(m.repo, m.installed)));
const foundRow = (m) => el("div", { class: "model" }, el("b", { textContent: m.repo }),
  facts([m.architecture, `${m.downloads.toLocaleString()} downloads`, m.gated && "needs a Hugging Face login"]),
  el("div", { class: "do" }, pullButton(m.repo, installed.some((i) => i.repo === m.repo))));

$("search").onsubmit = (e) => { e.preventDefault(); attempt(async () => {
  const q = $("query").value.trim();
  if (!q) return $("results").replaceChildren(...catalog.map(catalogRow));
  $("results").replaceChildren(el("p", { textContent: "Searching..." }));
  try {
    const { models } = await api(`search?q=${encodeURIComponent(q)}`);
    $("results").replaceChildren(...(models.length ? models.map(foundRow) : [el("p", { textContent: `No MLX models match "${q}".` })]));
  } catch (x) { $("results").replaceChildren(); throw x; }
}); };
function pickModel() { localStorage.setItem("metos.model", $("model").value); renderStatus(); }
$("model").onchange = pickModel;
$("eject").onclick = () => attempt(async () => { await api("unload", {}); await tick(); });

/* ---- status ---- */
function renderStatus() {
  const m = status.model, name = $("model").value;
  $("state").textContent = status.state === "preparing" ? `First use: repacking for speed, ${Math.round(100 * status.progress)}%`
    : status.state === "loading" ? "Loading, this can take a minute"
    : m && m.name === name ? (status.state === "busy" ? "Answering" : "Loaded")
    : name ? "Loads when you send a message" : "";
  $("eject").hidden = !m || status.state !== "ready";
  $("mode").hidden = installed.find((i) => i.name === name)?.fit !== "streamed";

  const s = status.last, box = $("engine"), kids = [];
  if (s && m) {
    kids.push(el("div", { class: "speed" }, s.tokens_per_second.toFixed(1), el("small", { textContent: " tokens/s" })));
    const rows = [["Answer", `${s.tokens} tokens`]];
    if (s.drafted) rows.push(["Guesses that held", `${s.accepted} of ${s.drafted}`]);
    if (s.passes) rows.push(["Second looks", s.second_looks]);
    if (s.audits) rows.push(["Audits", s.audits], ["Mistakes repaired", s.rewinds]);
    if (s.picks) rows.push(["Experts ready in time", `${(100 * s.hit_rate).toFixed(0)}%`]);
    if (s.prompt_seconds) rows.push(["Reading the prompt", `${s.prompt_seconds.toFixed(1)} s`]);
    kids.push(el("dl", {}, ...rows.flatMap(([a, b]) => [el("dt", { textContent: a }), el("dd", { textContent: b })])));
  }
  if (status.resident_by_layer) {
    const top = Math.max(...status.resident_by_layer, 1), held = status.resident_by_layer.reduce((a, b) => a + b, 0);
    const bars = el("div", { class: "layers" }, ...status.resident_by_layer.map((n) => { const i = el("i"); i.style.height = `${(100 * n) / top}%`; return i; }));
    bars.setAttribute("role", "img");
    bars.setAttribute("aria-label", "Experts in memory for each layer");
    kids.push(bars, el("div", { class: "note", textContent: `${held.toLocaleString()} of ${(status.experts * status.resident_by_layer.length).toLocaleString()} experts in memory, by layer` }));
  }
  box.replaceChildren(...kids);
  box.hidden = !kids.length;
}
function renderPulls() {
  $("pulls").replaceChildren(...(status.pulls || []).filter((p) => p.state !== "done" && p.state !== "cancelled").map((p) => {
    const left = p.speed > 1e5 ? (p.total - p.done) / p.speed : 0;
    const eta = left > 5400 ? `${(left / 3600).toFixed(1)} h left` : left > 90 ? `${Math.round(left / 60)} min left` : left ? "almost done" : "";
    return p.state === "failed"
      ? el("div", {}, el("div", { class: "row" }, el("b", { textContent: p.name }), el("button", { textContent: "Retry", onclick: () => attempt(() => api("pull", { model: p.repo })) })), el("div", { class: "error", textContent: p.error }))
      : el("div", {}, el("div", { class: "row" }, el("b", { textContent: p.name }), el("button", { textContent: "Stop", onclick: () => attempt(() => api("cancel", { model: p.repo })) })),
        el("progress", { max: p.total || 1, value: p.done }), el("div", { class: "note", textContent: p.total ? `${gb(p.done / 1e9)} of ${gb(p.total / 1e9)}${eta && `, ${eta}`}` : "Starting" }));
  }));
}
let finished = 0;
async function tick() {
  status = await api("status");
  renderStatus(); renderPulls();
  const done = status.pulls.filter((p) => ["done", "cancelled"].includes(p.state)).length;
  if (done !== finished) { finished = done; await refreshModels(); }
}

/* ---- markdown: a small safe subset, built from text nodes only ---- */
function inline(parent, text) {
  for (const part of text.split(/(`[^`\n]+`|\*\*[^*\n]+\*\*)/)) {
    if (/^`.+`$/.test(part)) parent.append(el("code", { textContent: part.slice(1, -1) }));
    else if (/^\*\*.+\*\*$/.test(part)) parent.append(el("strong", { textContent: part.slice(2, -2) }));
    else if (part) parent.append(part);
  }
  return parent;
}
function markdown(text, checked) {
  const out = document.createDocumentFragment();
  let at = 0, pre = null, list = null, para = null;
  for (const line of text.split("\n")) {
    const end = at + line.length, late = end > checked;
    at = end + 1;
    const mark = (n) => { if (late) n.classList.add("pending"); return n; };
    if (/^\s*```/.test(line)) {
      if (pre) pre = null;
      else {
        const code = (pre = el("code")), button = el("button", { class: "copy-btn", textContent: "Copy", type: "button" });
        button.onclick = () => copy(code.textContent, button);
        out.append(el("pre", {}, code, button));
      }
      list = para = null;
    } else if (pre) pre.append(mark(el("span", { textContent: line + "\n" })));
    else if (/^#{1,6}\s/.test(line)) { out.append(mark(inline(el("h3"), line.replace(/^#+\s/, "")))); list = para = null; }
    else if (/^\s*([-*]|\d+\.)\s/.test(line)) {
      const kind = /^\s*\d/.test(line) ? "OL" : "UL";
      if (list?.tagName !== kind) { list = el(kind); if (kind === "OL") list.start = parseInt(line); out.append(list); }
      list.append(mark(inline(el("li"), line.replace(/^\s*([-*]|\d+\.)\s/, "")))); para = null;
    } else if (!line.trim()) { para = null; if (!/^\s*$/.test(text.slice(at, at + 1))) list = /^\s*([-*]|\d+\.)\s/.test(text.slice(at).split("\n")[0]) ? list : null; }
    else {
      if (!para) out.append((para = el("p"))); else para.append(el("br"));
      para.append(mark(inline(el("span"), line))); list = null;
    }
  }
  return out;
}
async function copy(text, button) { try { await navigator.clipboard.writeText(text); button.textContent = "Copied"; setTimeout(() => (button.textContent = "Copy"), 1500); } catch { toast("Copying was blocked by the browser."); } }

/* ---- chat ---- */
const chat = () => chats.find((c) => c.id === current);
function renderChats() {
  $("chat-list").replaceChildren(...chats.map((c) => {
    const li = el("li", {}, el("button", { textContent: c.title, title: c.title, onclick: () => { if (busy) return toast("Stop the current answer first."); current = c.id; renderChats(); renderThread(); show("chat"); } }),
      el("button", { class: "drop", textContent: "×", ariaLabel: `Delete chat ${c.title}`, onclick: () => { if (busy) return toast("Stop the current answer first."); chats = chats.filter((x) => x !== c); if (current === c.id) current = chats[0]?.id ?? null; save(); renderChats(); renderThread(); } }));
    li.toggleAttribute("aria-current", c.id === current);
    return li;
  }));
}
function fill(node, m) {
  node.replaceChildren(markdown(m.content, m.checked ?? Infinity));
  if (m.repaired) node.append(el("div", { class: "note fixed", textContent: m.repaired === 1 ? "1 mistake found and repaired" : `${m.repaired} mistakes found and repaired` }));
  if (m.error) node.append(el("p", { class: "error", textContent: m.error }));
  if (m.note) node.append(el("div", { class: "note", textContent: m.note }));
}
function renderThread() {
  const c = chat(), t = $("thread");
  if (!c?.messages.length) {
    return t.replaceChildren(el("div", { class: "empty" }, ...(installed.length
      ? [el("h1", { textContent: "Ask something" }), el("p", { textContent: "In Audited mode, new text is lighter until the full model has checked it." })]
      : [el("h1", { textContent: "Download a model to start" }), el("button", { class: "primary", textContent: "Find a model", onclick: () => show("discover") })])));
  }
  t.replaceChildren(...c.messages.map((m) => { const n = el("div", { class: `msg ${m.role}` }); if (m.role === "user") n.textContent = m.content; else fill(n, m); return n; }));
  t.scrollTop = t.scrollHeight;
}
$("new-chat").onclick = () => { if (busy) return toast("Stop the current answer first."); current = null; renderChats(); renderThread(); show("chat"); };

async function send(text) {
  const model = $("model").value;
  if (!model) return show("discover");
  let c = chat();
  if (!c) { c = { id: crypto.randomUUID(), title: text.slice(0, 60), messages: [] }; chats.unshift(c); current = c.id; }
  c.messages.push({ role: "user", content: text });
  const system = $("system").value.trim();
  const messages = [...(system ? [{ role: "system", content: system }] : []), ...c.messages.filter((m) => m.content).map(({ role, content }) => ({ role, content }))];
  const reply = { role: "assistant", content: "", checked: Infinity, note: "Reading your message" };
  c.messages.push(reply);
  renderChats(); renderThread();
  const node = $("thread").lastElementChild, mode = document.querySelector("[name=mode]:checked").value;
  const draw = () => { const t = $("thread"), low = t.scrollHeight - t.scrollTop - t.clientHeight < 80; fill(node, reply); if (low) t.scrollTop = t.scrollHeight; };
  let queued = false;
  const later = () => { if (!queued) { queued = true; requestAnimationFrame(() => { queued = false; draw(); }); } };

  busy = new AbortController();
  $("send").textContent = "Stop";
  try {
    const r = await fetch("/metos/chat", { method: "POST", signal: busy.signal, headers: { "Content-Type": "application/json" }, body: JSON.stringify({
      model, messages, temperature: +$("temperature").value, max_tokens: Math.max(1, Math.round(+$("max-tokens").value) || 2048), audit: mode === "audit", careful: mode !== "fast", exact: mode === "exact" }) });
    if (!r.ok) throw new Error((await r.json()).error);
    const reader = r.body.pipeThrough(new TextDecoderStream()).getReader();
    for (let rest = ""; ;) {
      const { value, done } = await reader.read();
      if (done) break;
      const parts = (rest + value).split("\n");
      rest = parts.pop();
      for (const e of parts.map((p) => JSON.parse(p))) {
        if (e.type === "prompt") { if (mode === "audit") reply.checked = 0; }
        else if (e.type === "text") { reply.content += e.text; reply.note = null; }
        else if (e.type === "rewind") { reply.content = Array.from(reply.content).slice(0, e.keep).join(""); reply.repaired = (reply.repaired || 0) + 1; }
        else if (e.type === "verified") reply.checked = Array.from(reply.content).slice(0, e.chars).join("").length;
        else if (e.type === "error") reply.error = e.message;
        else if (e.type === "done") { reply.checked = Infinity; reply.note = `${e.stats.tokens} tokens at ${e.stats.tokens_per_second.toFixed(1)} tokens/s${e.reason === "length" ? ". Stopped at the length limit" : ""}`; }
      }
      later();
    }
  } catch (e) {
    if (e.name !== "AbortError") reply.error = e.message === "Failed to fetch" ? "Lost the connection to Metos." : e.message;
    else reply.note = reply.checked < reply.content.length ? "Stopped. The lighter text was not checked" : "Stopped";
  }
  if (reply.note === "Reading your message") reply.note = null;
  busy = null;
  $("send").textContent = "Send";
  draw(); save();
  attempt(tick);
}
$("composer").onsubmit = (e) => { e.preventDefault(); if (busy) return busy.abort(); const text = $("input").value.trim(); if (!text) return; $("input").value = ""; grow(); send(text); };
const grow = () => { const i = $("input"); i.style.height = "auto"; i.style.height = `${i.scrollHeight}px`; };
$("input").oninput = grow;
$("input").onkeydown = (e) => { if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); if (!busy) $("composer").requestSubmit(); } };
$("temperature").oninput = (e) => ($("temp-out").textContent = e.target.value);

/* ---- start ---- */
$("openai-url").textContent = `${location.origin}/v1`;
$("ollama-url").textContent = location.origin;
$("curl").textContent = `curl ${location.origin}/v1/chat/completions \\\n  -H "Content-Type: application/json" \\\n  -d '{"model": "qwen3-coder-next", "messages": [{"role": "user", "content": "Hello"}]}'`;
for (const p of document.querySelectorAll(".copy")) { const b = el("button", { class: "copy-btn", textContent: "Copy" }); b.onclick = () => copy(p.firstElementChild.textContent, b); p.append(b); }
for (const c of chats) for (const m of c.messages) if (m.checked === null) m.checked = Infinity; // JSON has no Infinity
renderChats();
show(["chat", "discover", "models", "connect"].includes(location.hash.slice(1)) ? location.hash.slice(1) : "chat");
await attempt(async () => { status = await api("status"); await refreshModels(); await tick(); });
renderThread();
setInterval(() => { if (!document.hidden) tick().catch(() => ($("state").textContent = "Metos is not running")); }, 1500);
