// bib2boolsearch web UI.  All computation happens in assets/worker.js
// (Rust compiled to WebAssembly); this file only handles input and display.

const MODEL_INFO = {
  science: { title: "Scientific", desc: "potion-science-8M – distilled on arXiv + PubMed text" },
  biomed: { title: "Biomedical", desc: "pubmedbert-base-embeddings-8M – PubMedBERT distilled" },
  general: { title: "General-purpose", desc: "potion-base-8M – general English" },
  scholar: { title: "All fields", desc: "scholar – trained for bib2boolsearch on 195k OpenAlex abstracts from every field: sciences, medicine, social sciences, humanities, law, complex systems" },
};

const PARAM_HELP = {
  min_df: "min seed papers a phrase must occur in (tags exempt; 1 for < 4 seeds)",
  max_ngram: "max words per phrase (hyphenated compounds count as one)",
  max_candidates: "cap on candidate terms, by number of seeds",
  fragment_ratio: "min share of occurrences outside a longer candidate",
  context_weight: "weight of the context embedding for ordinary terms",
  short_context_weight: "… for short terms, acronyms and tag-only terms",
  max_contexts: "context sentences / abstracts embedded per term",
  cooc_window: "± words for the co-occurrence signal",
  gate_quantile: "per-signal percentile a similarity must reach",
  neighbors: "neighbours per term and signal fed into RRF",
  rrf_k: "Reciprocal Rank Fusion constant",
  min_cluster_size: "HDBSCAN minimum cluster size",
  min_samples: "HDBSCAN min_samples (includes the point itself)",
  cluster_selection: "HDBSCAN cluster selection",
  anchor_threshold: "fused similarity to the block anchor to stay in a block",
  attach_threshold: "fused similarity to attach an unclustered term",
  repair_threshold: "fused similarity for a seed-repair addition",
  max_blocks: "max AND-ed concept blocks",
  min_block_coverage: "share of seeds a block must match on its own",
  target_recall: "share of seeds the whole query must keep",
  max_block_similarity: "max embedding similarity between two blocks",
  tag_prefix: "prefix for the canonical Zotero tags",
};

const DIALECT_NAMES = { generic: "Generic", pubmed: "PubMed", scopus: "Scopus", wos: "Web of Science" };

// ---------------------------------------------------------------- helpers
const $ = (s) => document.querySelector(s);
function h(tag, attrs = {}, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === false || v == null) continue;
    if (k === "class") el.className = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k === "text") el.textContent = v;
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const kid of kids.flat()) {
    if (kid == null || kid === false) continue;
    el.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
  }
  return el;
}
const mb = (n) => (n / 1048576).toFixed(1) + " MB";
function download(name, text, type) {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const a = h("a", { href: url, download: name });
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
function setStatus(msg, bad = false) {
  const s = $("#status");
  s.textContent = msg;
  s.classList.toggle("bad", bad);
}
function countEntries(text) {
  const m = text.match(/@\s*[A-Za-z]+\s*[{(]/g) || [];
  return m.filter((x) => !/@\s*(comment|string|preamble)/i.test(x)).length;
}

// ---------------------------------------------------------------- worker RPC
const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
let nextId = 1;
const pending = new Map();
const TERMINAL = new Set(["ready", "status", "loaded", "result", "verified", "decoded", "error"]);
let progressHandler = null;
worker.onmessage = (ev) => {
  const m = ev.data;
  if (m.type === "progress" || m.type === "model-loaded") {
    if (progressHandler) progressHandler(m);
    return;
  }
  if (m.type === "status" && m.id == null) {
    state.modelStatus = m.status;
    renderModels();
    return;
  }
  const p = pending.get(m.id);
  if (!p || !TERMINAL.has(m.type)) return;
  pending.delete(m.id);
  if (m.type === "error") p.reject(new Error(m.message));
  else p.resolve(m);
};
worker.onerror = (e) => {
  $("#boot").textContent = "Could not start the WebAssembly worker: " + (e.message || "unknown error") +
    ". Please use a current version of Firefox, Chrome, Edge or Safari.";
  $("#boot").className = "banner bad";
};
function call(msg, transfer = []) {
  const id = nextId++;
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject });
    worker.postMessage({ ...msg, id }, transfer);
  });
}

// ---------------------------------------------------------------- state
const state = {
  registry: [],
  defaults: {},
  params: {},
  inputs: [], // {name, text, entries}
  modelStatus: {},
  selected: new Set(), // filled with the registry's default models
  local: {}, // name -> {tokenizer: File, model: File}
  result: null, // {report, reportText, bib, zotero_js, inputs, models, params}
  terms: null, // current (possibly edited) OR-blocks
  origTerms: null,
  manual: new Set(), // terms added by hand
  verification: null,
  query: null,
  querySha: null,
  dialect: "generic",
  busy: false,
};

// ---------------------------------------------------------------- inputs
function renderFiles() {
  const ul = $("#files");
  ul.replaceChildren(
    ...state.inputs.map((f, i) =>
      h("li", {},
        h("span", { class: "name" }, f.name),
        h("span", { class: "meta" }, `${f.entries} entr${f.entries === 1 ? "y" : "ies"} · ${(f.text.length / 1024).toFixed(1)} kB`),
        h("button", { class: "btn small", type: "button", "aria-label": `Remove ${f.name}`, onclick: () => {
          state.inputs.splice(i, 1);
          renderFiles();
        } }, "Remove"))
    )
  );
  updateRun();
}
async function addFile(name, bytes) {
  const { text } = await call({ type: "decode", bytes }, [bytes]);
  let base = name;
  let k = 2;
  while (state.inputs.some((f) => f.name === name)) name = base.replace(/(\.\w+)?$/, `-${k++}$1`);
  state.inputs.push({ name, text, entries: countEntries(text) });
  renderFiles();
}
async function addFiles(files) {
  for (const f of files) await addFile(f.name, await f.arrayBuffer());
}
function setupInputs() {
  const drop = $("#drop");
  const input = $("#file-input");
  drop.addEventListener("click", () => input.click());
  drop.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      input.click();
    }
  });
  input.addEventListener("change", async () => {
    await addFiles([...input.files]);
    input.value = "";
  });
  drop.addEventListener("dragover", (e) => {
    e.preventDefault();
    drop.classList.add("over");
  });
  drop.addEventListener("dragleave", () => drop.classList.remove("over"));
  drop.addEventListener("drop", async (e) => {
    e.preventDefault();
    drop.classList.remove("over");
    await addFiles([...e.dataTransfer.files]);
  });
  $("#add-paste").addEventListener("click", async () => {
    const t = $("#paste").value;
    if (!t.trim()) return;
    const bytes = new TextEncoder().encode(t).buffer;
    await addFile("pasted.bib", bytes);
    $("#paste").value = "";
  });
  for (const b of document.querySelectorAll("[data-example]")) {
    b.addEventListener("click", async () => {
      const name = b.dataset.example;
      setStatus(`Loading example ${name}.bib…`);
      try {
        const res = await fetch(`examples/${name}.bib`);
        if (!res.ok) throw new Error(res.statusText);
        state.inputs = [];
        await addFile(`${name}.bib`, await res.arrayBuffer());
        setStatus("");
      } catch (e) {
        setStatus(`Could not load the example: ${e.message}`, true);
      }
    });
  }
}

// ---------------------------------------------------------------- models
function renderModels() {
  const box = $("#models");
  box.replaceChildren(
    ...state.registry.map((m) => {
      const st = state.modelStatus[m.name] || {};
      const local = state.local[m.name];
      const hasLocal = local && local.tokenizer && local.model;
      let label = m.path ? "downloads ≈40 MB from this site" : "downloads ≈30 MB from huggingface.co";
      let cls = "muted";
      if (st.loaded) {
        label = "loaded";
        cls = "pill ok";
      } else if (hasLocal) {
        label = "from local files";
        cls = "pill";
      } else if (st.cached) {
        label = "cached in this browser";
        cls = "pill ok";
      }
      const info = MODEL_INFO[m.name] || { title: m.name, desc: m.repo };
      const cb = h("input", { type: "checkbox", checked: state.selected.has(m.name), "aria-label": info.title });
      cb.addEventListener("change", () => {
        if (cb.checked) state.selected.add(m.name);
        else state.selected.delete(m.name);
        updateRun();
      });
      return h("label", { class: "model" }, cb,
        h("div", {},
          h("div", { class: "title" }, info.title, " ", h("span", { class: "muted small" }, `(${m.name})`)),
          h("div", { class: "desc" }, info.desc),
          h("div", { class: "desc" }, m.path
            ? h("a", { href: `https://github.com/${m.repo}/tree/main/${m.path}`, target: "_blank", rel: "noopener" }, `${m.repo}/${m.path}`)
            : h("a", { href: `https://huggingface.co/${m.repo}/tree/${m.revision}`, target: "_blank", rel: "noopener" }, `${m.repo}@${m.revision.slice(0, 7)}`), ` · ${m.license}`),
          h("div", { class: "state" }, h("span", { class: cls }, label))));
    })
  );
  const lm = $("#local-models");
  lm.replaceChildren(
    ...state.registry.map((m) => {
      const mk = (field, accept, label) => {
        const inp = h("input", { type: "file", accept });
        inp.addEventListener("change", () => {
          state.local[m.name] = state.local[m.name] || {};
          state.local[m.name][field] = inp.files[0] || null;
          renderModels();
        });
        return h("label", {}, label, " ", inp);
      };
      return h("div", { class: "lm" }, h("strong", {}, m.name), mk("tokenizer", ".json", "tokenizer.json"), mk("model", ".safetensors", "model.safetensors"));
    })
  );
}

// ---------------------------------------------------------------- params
function renderParams() {
  const form = $("#params");
  form.replaceChildren(
    ...Object.entries(state.defaults).map(([k, def]) => {
      let input;
      if (k === "cluster_selection") {
        input = h("select", { id: `p-${k}` }, h("option", { value: "eom" }, "eom"), h("option", { value: "leaf" }, "leaf"));
        input.value = state.params[k];
      } else {
        const isInt = Number.isInteger(def) && !["rrf_k"].includes(k) && typeof def === "number";
        input = h("input", {
          id: `p-${k}`,
          type: typeof def === "number" ? "number" : "text",
          step: typeof def === "number" ? (isInt ? "1" : "any") : null,
          value: String(state.params[k]),
        });
      }
      const sync = () => {
        let v = input.value;
        if (typeof def === "number") v = v === "" ? def : Number(v);
        state.params[k] = v;
        input.classList.toggle("changed", String(v) !== String(def));
      };
      input.addEventListener("input", sync);
      input.addEventListener("change", sync);
      input.classList.toggle("changed", String(state.params[k]) !== String(def));
      return h("div", { class: "param" },
        h("label", { for: `p-${k}` }, k, input),
        h("div", { class: "help" }, PARAM_HELP[k] || "", ` (default ${def === "" ? "empty" : def})`));
    })
  );
}

// ---------------------------------------------------------------- run
function updateRun() {
  $("#run").disabled = state.busy || state.inputs.length === 0 || !state.registry.length;
}
function showProgress(frac, label) {
  const p = $("#progress");
  p.hidden = frac == null;
  if (frac == null) return;
  p.querySelector(".bar span").style.width = `${Math.round(Math.min(1, Math.max(0, frac)) * 100)}%`;
  p.querySelector(".label").textContent = label;
}

async function run() {
  if (state.busy) return;
  state.busy = true;
  updateRun();
  const models = state.registry.map((m) => m.name).filter((n) => state.selected.has(n));
  try {
    // 1. models
    const need = models.filter((n) => !(state.modelStatus[n] || {}).loaded);
    if (need.length) {
      const local = {};
      const transfer = [];
      for (const n of need) {
        const l = state.local[n];
        if (l && l.tokenizer && l.model) {
          local[n] = { tokenizer: await l.tokenizer.arrayBuffer(), model: await l.model.arrayBuffer() };
          transfer.push(local[n].tokenizer, local[n].model);
        }
      }
      progressHandler = (m) => {
        if (m.type === "progress") {
          const verb = m.cached ? "Reading cached" : "Downloading";
          const known = m.total && m.loaded <= m.total; // compressed transfers report a smaller total
          const tot = known ? ` / ${mb(m.total)}` : "";
          showProgress(known ? m.loaded / m.total : 0.5, `${verb} ${m.name}/${m.file}: ${mb(m.loaded)}${tot}`);
        } else if (m.type === "model-loaded") {
          showProgress(1, `Model ${m.name} ready`);
        }
      };
      setStatus("Preparing models…");
      const res = await call({ type: "load", names: need, local }, transfer);
      state.modelStatus = res.status;
      renderModels();
    }
    // 2. pipeline
    showProgress(null);
    setStatus("Extracting terms, embedding, fusing and clustering…");
    const inputs = state.inputs.map((f) => ({ name: f.name, text: f.text }));
    const params = { ...state.params };
    const res = await call({ type: "run", inputs, params, models });
    const report = JSON.parse(res.report);
    state.result = { report, reportText: res.report, bib: res.bib, zotero_js: res.zotero_js, inputs, models, params };
    state.origTerms = report.blocks.map((b) => [...b.terms]);
    state.terms = report.blocks.map((b) => [...b.terms]);
    state.manual = new Set();
    state.verification = report.verification;
    state.query = report.query;
    state.querySha = report.query_sha256;
    renderResults();
    const v = report.verification;
    setStatus(`Done in ${(res.ms / 1000).toFixed(2)} s · ${v.matched}/${v.total} seeds matched.`);
    $("#results").hidden = false;
    $("#summary").scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (e) {
    setStatus(e.message, true);
  } finally {
    progressHandler = null;
    showProgress(null);
    state.busy = false;
    updateRun();
  }
}

// ---------------------------------------------------------------- results
function edited() {
  return JSON.stringify(state.terms) !== JSON.stringify(state.origTerms);
}

async function reverify() {
  const res = await call({ type: "verify", inputs: state.result.inputs, blocks: state.terms });
  state.verification = res.verification;
  state.query = res.query;
  state.querySha = res.query_sha256;
  renderQuery();
  renderSummary();
  renderBlocks();
  renderVerification();
}

function renderSummary() {
  const r = state.result.report;
  const v = state.verification;
  const okRecall = v.total && v.matched / v.total >= r.params.target_recall;
  const stat = (val, key, cls = "") => h("div", { class: `stat ${cls}` }, h("div", { class: "v" }, val), h("div", { class: "k" }, key));
  $("#summary").replaceChildren(
    stat(`${v.matched}/${v.total}`, "seed papers matched", okRecall ? "ok" : "warn"),
    stat(String(state.terms.filter((b) => b.length).length), "concept blocks"),
    stat(String(state.terms.reduce((a, b) => a + b.length, 0)), "query terms"),
    stat(String(r.candidates.length), "candidate terms"),
    stat(String(r.corpus.documents), `seeds used${r.corpus.duplicates.length ? ` (${r.corpus.duplicates.length} duplicates removed)` : ""}`)
  );
}

function renderQuery() {
  const tabs = $("#dialects");
  tabs.replaceChildren(
    ...Object.keys(DIALECT_NAMES).map((d) =>
      h("button", { type: "button", role: "tab", "aria-selected": String(d === state.dialect), onclick: () => {
        state.dialect = d;
        renderQuery();
      } }, DIALECT_NAMES[d]))
  );
  $("#query").textContent = state.query[state.dialect] || "(no query: no concept block reached the coverage thresholds)";
  $("#fingerprint").textContent = `Fingerprint (SHA-256 of the generic query): ${state.querySha.slice(0, 16)}…`;
  $("#fingerprint").title = state.querySha;
  const ed = edited();
  $("#edited").hidden = !ed;
  $("#reset-edits").hidden = !ed;
}

function termIndex(report) {
  // variant display -> candidate (for provenance and seed counts)
  const byTerm = new Map(report.candidates.map((c) => [c.term, c]));
  const idx = new Map();
  for (const b of report.blocks) {
    for (const n of b.nodes) {
      const c = byTerm.get(n.term);
      if (!c) continue;
      for (const v of [c.term, ...c.variants]) if (!idx.has(v)) idx.set(v, { node: n, cand: c });
    }
  }
  return { idx, byTerm };
}

function renderBlocks() {
  const r = state.result.report;
  const { idx, byTerm } = termIndex(r);
  const v = state.verification;
  const cards = r.blocks.map((b, bi) => {
    const terms = state.terms[bi];
    const missed = v.documents.filter((d) => !d.blocks[bi] || d.blocks[bi].term == null).length;
    const chips = terms.map((t) => {
      const info = idx.get(t);
      const prov = state.manual.has(`${bi}\u0000${t}`) ? "manual" : info ? info.node.provenance : "cluster";
      const ev = info && info.node.evidence;
      const title = [`provenance: ${prov}`, info ? `in ${info.node.df} seed(s)` : null,
        ev ? `evidence: “${ev.hypernym} … ${ev.hyponym}” (${ev.key})` : null].filter(Boolean).join(" · ");
      return h("span", { class: `chip prov-${prov}`, title },
        t, info ? h("span", { class: "df" }, String(info.node.df)) : null,
        h("button", { type: "button", "aria-label": `Remove ${t}`, title: "remove from the query", onclick: async () => {
          state.terms[bi] = state.terms[bi].filter((x) => x !== t);
          await reverify();
        } }, "×"));
    });
    const sugg = (b.suggestions || []).filter((s) => !terms.includes(s.term));
    const pruned = b.pruned || [];
    return h("article", { class: "card block" },
      h("div", { class: "and" }, bi === 0 ? "BLOCK 1" : `AND · BLOCK ${bi + 1}`),
      h("h3", {}, b.label || `Block ${bi + 1}`),
      h("div", { class: "cov" }, `${v.total - missed}/${v.total} seeds matched by this block`),
      h("div", { class: "chips" }, chips.length ? chips : h("span", { class: "muted small" }, "(empty – dropped from the query)")),
      sugg.length ? h("div", { class: "sub" },
        h("div", { class: "h" }, "Could recover unmatched seeds"),
        h("div", { class: "sugg" }, sugg.map((s) =>
          h("span", { class: "chip", title: `fused similarity to the block ${s.fused} · recovers ${s.recovers} seed(s) at generation time` },
            s.term, h("span", { class: "df" }, `+${s.recovers}`),
            h("button", { type: "button", "aria-label": `Add ${s.term}`, title: "add to this block", onclick: async () => {
              state.terms[bi] = [...state.terms[bi], s.term];
              state.manual.add(`${bi}\u0000${s.term}`);
              await reverify();
            } }, "+"))))) : null,
      pruned.length ? h("details", { class: "sub" },
        h("summary", { class: "h" }, `${pruned.length} longer phrase(s) already covered`),
        h("div", { class: "muted" }, pruned.map((p) => `${p.term} ⊃ ${p.subsumed_by}`).join(" · "))) : null);
  });
  $("#blocks").replaceChildren(...(cards.length ? cards : [h("p", { class: "banner warn" },
    "No concept block reached the coverage thresholds. Add more seed papers (with abstracts), or lower min_block_coverage / min_df.")]));
  void byTerm;
}

function renderVerification() {
  const v = state.verification;
  const only = $("#only-missed").checked;
  const nb = state.terms.length;
  const head = h("tr", {}, h("th", {}, "#"), h("th", {}, "Seed paper"),
    ...state.terms.map((_, i) => h("th", {}, `Block ${i + 1}`)), h("th", {}, "Matched"));
  const rows = v.documents.map((d, i) => ({ d, i })).filter(({ d }) => !only || !d.matched).map(({ d, i }) =>
    h("tr", { class: d.matched ? "" : "miss" },
      h("td", { class: "n" }, String(i + 1)),
      h("td", {}, d.title || "(no title)", h("div", { class: "key" }, d.key)),
      ...Array.from({ length: nb }, (_, b) => {
        const e = d.blocks[b];
        return e && e.term != null ? h("td", {}, e.term, h("div", { class: "field" }, e.field)) : h("td", { class: "none" }, "—");
      }),
      h("td", {}, d.matched ? h("span", { class: "pill ok" }, "yes") : h("span", { class: "pill bad" }, "no"))));
  $("#verify").replaceChildren(h("thead", {}, head), h("tbody", {}, rows.length ? rows : [h("tr", {}, h("td", { colspan: String(nb + 3) }, "Every seed paper is matched."))]));
}

function renderTags() {
  const z = state.result.report.zotero;
  const head = h("tr", {}, h("th", {}, "Tag"), h("th", {}, "Concept"), h("th", {}, "Papers"), h("th", {}, "Grounded in terms"));
  const rows = z.concepts.map((c) =>
    h("tr", {}, h("td", {}, h("strong", {}, c.tag)),
      h("td", {}, c.block != null ? `block ${c.block + 1}` : `cluster ${c.cluster}`),
      h("td", { class: "n" }, String(c.documents)),
      h("td", { class: "muted" }, c.terms.slice(0, 10).join(", ") + (c.terms.length > 10 ? ", …" : ""))));
  $("#tags").replaceChildren(h("thead", {}, head), h("tbody", {}, rows));
}

function renderCandidates() {
  const r = state.result.report;
  const head = h("tr", {}, h("th", {}, "Term"), h("th", {}, "Seeds"), h("th", {}, "Tag"), h("th", {}, "Cluster"), h("th", {}, "Block"), h("th", {}, "Closest fused neighbours (per-signal ranks)"));
  const rows = [...r.candidates].sort((a, b) => b.df - a.df || a.term.localeCompare(b.term)).map((c) =>
    h("tr", {},
      h("td", {}, h("strong", {}, c.term), c.variants.length > 1 || c.aliases.length ? h("div", { class: "field" }, [...new Set([...c.variants, ...c.aliases])].filter((x) => x !== c.term).join(", ")) : null),
      h("td", { class: "n" }, String(c.df)),
      h("td", {}, c.tag ? "yes" : ""),
      h("td", { class: "n" }, c.cluster >= 0 ? String(c.cluster) : "–"),
      h("td", { class: "n" }, c.block != null ? String(c.block + 1) : ""),
      h("td", { class: "small" }, c.neighbors.map((n) => {
        const rk = Object.entries(n.ranks).filter(([, v]) => v != null).map(([k, v]) => `${k} #${v}`).join(", ");
        return `${n.term} ${n.fused.toFixed(2)}${rk ? ` (${rk})` : ""}`;
      }).join(" · "))));
  $("#cands").replaceChildren(h("thead", {}, head), h("tbody", {}, rows));
}

function shellQuote(s) {
  return /^[\w.,=/:@+-]+$/.test(s) ? s : `'${s.replace(/'/g, `'\\''`)}'`;
}

function renderRepro() {
  const { report: r, models, params } = state.result;
  const changed = Object.entries(params).filter(([k, v]) => String(v) !== String(state.defaults[k]));
  const files = r.inputs.map((i) => shellQuote(i.name)).join(" ");
  const args = [files, `--models ${models.length ? models.join(",") : "none"}`,
    ...changed.map(([k, v]) => `--param ${shellQuote(`${k}=${v}`)}`),
    "-o report.json --bib-out seeds-tagged.bib --zotero-js zotero.js"].join(" ");
  $("#repro").replaceChildren(
    h("p", { class: "muted small" }, "The same inputs, models and parameters give byte-identical results with the website, the Python reference implementation and the native Rust CLI."),
    h("dl", {},
      h("dt", {}, "bib2boolsearch"), h("dd", {}, r.version),
      ...r.inputs.flatMap((i) => [h("dt", {}, i.name), h("dd", {}, `${i.entries} entries · SHA-256 ${i.sha256}`)]),
      ...r.models.flatMap((m) => [h("dt", {}, `model ${m.name}`), h("dd", {}, `${m.repo}@${m.revision}`)]),
      h("dt", {}, "parameters"), h("dd", {}, changed.length ? changed.map(([k, v]) => `${k}=${v}`).join(", ") : "defaults"),
      h("dt", {}, "query SHA-256"), h("dd", {}, r.query_sha256)),
    h("p", {}, "Python (needs numpy; downloads and caches the pinned models):"),
    h("pre", {}, `python bib2boolsearch.py ${args}`),
    h("p", {}, "Rust (from rust/; reads the models from --model-dir or the cache filled by the Python CLI):"),
    h("pre", {}, `cargo run --release -- ${args}`));
}

function renderWarnings() {
  const r = state.result.report;
  const items = [...r.warnings];
  if (r.corpus.skipped.length) items.push(`Skipped (no title or abstract): ${r.corpus.skipped.join(", ")}`);
  for (const d of r.corpus.duplicates) items.push(`Duplicate: ${d.key} = ${d.duplicate_of}`);
  if (r.corpus.with_abstract < r.corpus.documents) items.push(`${r.corpus.documents - r.corpus.with_abstract} seed(s) have no abstract; terms are then extracted from titles and keywords only.`);
  $("#warnings").replaceChildren(...(items.length ? [h("div", { class: "card" }, h("h2", {}, "Notes"), h("ul", { class: "small" }, items.map((w) => h("li", {}, w))))] : []));
}

function renderResults() {
  renderSummary();
  renderQuery();
  renderBlocks();
  renderVerification();
  renderTags();
  renderCandidates();
  renderRepro();
  renderWarnings();
}

// ---------------------------------------------------------------- boot
async function main() {
  setupInputs();
  $("#run").addEventListener("click", run);
  $("#copy").addEventListener("click", async () => {
    const text = state.query[state.dialect];
    try {
      await navigator.clipboard.writeText(text);
      $("#copy").textContent = "Copied";
    } catch (_) {
      const r = document.createRange();
      r.selectNodeContents($("#query"));
      const sel = getSelection();
      sel.removeAllRanges();
      sel.addRange(r);
      $("#copy").textContent = "Selected – press Ctrl+C";
    }
    setTimeout(() => ($("#copy").textContent = "Copy"), 1500);
  });
  $("#reset-edits").addEventListener("click", async () => {
    state.terms = state.origTerms.map((b) => [...b]);
    state.manual = new Set();
    await reverify();
  });
  $("#only-missed").addEventListener("change", renderVerification);
  $("#dl-report").addEventListener("click", () => download("bib2boolsearch-report.json", state.result.reportText, "application/json"));
  $("#dl-bib").addEventListener("click", () => download("seeds-tagged.bib", state.result.bib, "text/x-bibtex"));
  $("#dl-zotero").addEventListener("click", () => download("bib2boolsearch-zotero.js", state.result.zotero_js, "text/javascript"));
  $("#reset-params").addEventListener("click", () => {
    state.params = { ...state.defaults };
    renderParams();
  });
  try {
    const ready = await call({ type: "init" });
    state.registry = ready.registry;
    state.selected = new Set(ready.registry.filter((m) => m.default).map((m) => m.name));
    state.defaults = ready.params;
    state.params = { ...ready.params };
    $("#version").textContent = `v${ready.version}`;
    renderModels();
    renderParams();
    $("#boot").hidden = true;
    updateRun();
  } catch (e) {
    $("#boot").textContent = `Could not start the WebAssembly engine: ${e.message}`;
    $("#boot").className = "banner bad";
  }
}
main();
