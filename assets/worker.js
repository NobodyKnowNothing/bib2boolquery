// bib2boolsearch web worker: runs the Rust/WebAssembly pipeline off the main
// thread, downloads the pinned embedding models (from Hugging Face, or from
// this site for a model shipped in the repository), verifies their SHA-256 and
// keeps them in the browser's Cache Storage.
import init, { Engine, registry, default_params, version, verify, decode_bytes } from "../pkg/bib2boolsearch.js";

const CACHE = "bib2boolsearch-models-v1";
let engine = null;
let REGISTRY = [];

const post = (msg) => self.postMessage(msg);

function fileUrl(spec, file) {
  if (spec.path) return new URL(`../${spec.path}/${file}`, import.meta.url).href;
  if (spec.url) return spec.url.replace("{file}", file);
  return `https://huggingface.co/${spec.repo}/resolve/${spec.revision}/${file}`;
}

async function sha256Hex(buf) {
  const h = await crypto.subtle.digest("SHA-256", buf);
  return [...new Uint8Array(h)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

async function openCache() {
  try {
    if (self.caches) return await caches.open(CACHE);
  } catch (_) {
    /* storage unavailable (private mode, insecure context) */
  }
  return null;
}

async function fetchWithProgress(url, onProgress) {
  const res = await fetch(url, { mode: "cors", credentials: "omit" });
  if (!res.ok) throw new Error(`download failed (${res.status}) for ${url}`);
  const total = Number(res.headers.get("content-length")) || 0;
  if (!res.body || !res.body.getReader) {
    const buf = await res.arrayBuffer();
    onProgress(buf.byteLength, buf.byteLength);
    return buf;
  }
  const reader = res.body.getReader();
  const chunks = [];
  let loaded = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.byteLength;
    onProgress(loaded, total);
  }
  const out = new Uint8Array(loaded);
  let off = 0;
  for (const c of chunks) {
    out.set(c, off);
    off += c.byteLength;
  }
  return out.buffer;
}

// Get one model file: cache -> network; always SHA-256 verified.
async function getFile(spec, file, id) {
  const url = fileUrl(spec, file);
  const expected = spec.files[file];
  const cache = await openCache();
  if (cache) {
    const hit = await cache.match(url);
    if (hit) {
      const buf = await hit.arrayBuffer();
      if ((await sha256Hex(buf)) === expected) {
        post({ type: "progress", id, name: spec.name, file, loaded: buf.byteLength, total: buf.byteLength, cached: true });
        return buf;
      }
      await cache.delete(url);
    }
  }
  const buf = await fetchWithProgress(url, (loaded, total) =>
    post({ type: "progress", id, name: spec.name, file, loaded, total, cached: false })
  );
  const got = await sha256Hex(buf);
  if (got !== expected) throw new Error(`${spec.name}/${file}: checksum ${got} does not match the pinned revision`);
  if (cache) {
    try {
      await cache.put(url, new Response(buf, { headers: { "content-type": "application/octet-stream" } }));
    } catch (_) {
      /* quota exceeded: keep going without caching */
    }
  }
  return buf;
}

async function cachedStatus() {
  const cache = await openCache();
  const out = {};
  for (const spec of REGISTRY) {
    let ok = !!cache;
    if (cache) {
      for (const f of Object.keys(spec.files)) {
        if (!(await cache.match(fileUrl(spec, f)))) ok = false;
      }
    }
    out[spec.name] = { cached: ok, loaded: engine.has_model(spec.name) };
  }
  return out;
}

async function handle(msg) {
  const { type, id } = msg;
  if (type === "init") {
    await init({ module_or_path: new URL("../pkg/bib2boolsearch_bg.wasm", import.meta.url) });
    engine = new Engine();
    REGISTRY = JSON.parse(registry());
    post({ type: "ready", id, version: version(), registry: REGISTRY, params: JSON.parse(default_params()) });
    post({ type: "status", status: await cachedStatus() });
    return;
  }
  if (type === "status") {
    post({ type: "status", id, status: await cachedStatus() });
    return;
  }
  if (type === "decode") {
    post({ type: "decoded", id, text: decode_bytes(new Uint8Array(msg.bytes)) });
    return;
  }
  if (type === "load") {
    // msg.names: models to load; msg.local: {name: {tokenizer: ArrayBuffer, model: ArrayBuffer}}
    for (const name of msg.names) {
      if (engine.has_model(name)) continue;
      const spec = REGISTRY.find((m) => m.name === name);
      if (!spec) throw new Error(`unknown model ${name}`);
      let tok, mod;
      const local = msg.local && msg.local[name];
      if (local) {
        tok = local.tokenizer;
        mod = local.model;
      } else {
        tok = await getFile(spec, "tokenizer.json", id);
        mod = await getFile(spec, "model.safetensors", id);
      }
      engine.load_model(name, new Uint8Array(tok), new Uint8Array(mod));
      post({ type: "model-loaded", id, name });
    }
    post({ type: "loaded", id, status: await cachedStatus() });
    return;
  }
  if (type === "run") {
    const t0 = performance.now();
    const out = JSON.parse(engine.run(JSON.stringify(msg.inputs), JSON.stringify(msg.params), JSON.stringify(msg.models)));
    post({ type: "result", id, ms: Math.round(performance.now() - t0), ...out });
    return;
  }
  if (type === "verify") {
    const out = JSON.parse(verify(JSON.stringify(msg.inputs), JSON.stringify(msg.blocks)));
    post({ type: "verified", id, ...out });
    return;
  }
  if (type === "clear-cache") {
    try {
      if (self.caches) await caches.delete(CACHE);
    } catch (_) {}
    post({ type: "status", id, status: await cachedStatus() });
    return;
  }
}

self.onmessage = async (ev) => {
  try {
    await handle(ev.data);
  } catch (e) {
    post({ type: "error", id: ev.data && ev.data.id, message: String((e && e.message) || e) });
  }
};
