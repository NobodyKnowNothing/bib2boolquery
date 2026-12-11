"""Cross-implementation tests: the Rust CLI (same code as the WebAssembly
build behind the website) must produce byte-identical reports, augmented
BibTeX, Zotero scripts and verification results to the Python reference.

    python -m unittest tests.test_parity -v

Needs cargo (the Rust CLI is built on first use).  Runs with the embedding
models too when they are available: `scholar` ships with the repository
(models/scholar); the Hugging Face models are taken from the cache of the
Python CLI (~/.cache/bib2boolsearch, filled by `python bib2boolsearch.py ...`
once) or from directories given as B2B_MODEL_DIRS="science=DIR,biomed=DIR,...".
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import bib2boolsearch as B  # noqa: E402

PY = [sys.executable, os.path.join(ROOT, "bib2boolsearch.py")]
RS_BIN = os.path.join(ROOT, "rust", "target", "release", "bib2boolsearch")
INPUTS = [os.path.join(ROOT, "examples", f) for f in sorted(os.listdir(os.path.join(ROOT, "examples")))
          if f.endswith(".bib")] + [os.path.join(HERE, "fixtures", "edge_cases.bib")]


def model_dirs():
    """{name: directory} of the registry models whose files are available."""
    dirs = {}
    cache = B.default_cache_dir()
    for spec in B.MODEL_REGISTRY:
        cands = [os.path.join(ROOT, spec["path"])] if spec.get("path") else []
        cands.append(os.path.join(cache, spec["repo"].replace("/", "__"), spec["revision"]))
        for d in cands:
            if all(os.path.exists(os.path.join(d, f)) for f in B.MODEL_FILES):
                dirs[spec["name"]] = d
                break
    for part in filter(None, os.environ.get("B2B_MODEL_DIRS", "").split(",")):
        k, v = part.split("=", 1)
        dirs[k.strip()] = v.strip()
    return dirs


def model_args(names):
    """--models/--model-dir arguments for these models, or None if one is not available."""
    dirs = model_dirs()
    if not set(names) <= set(dirs):
        return None
    args = ["--models", ",".join(names)]
    for name in names:
        args += ["--model-dir", f"{name}={dirs[name]}"]
    return args


def build_rust():
    if not shutil.which("cargo"):
        return False
    r = subprocess.run(["cargo", "build", "--release", "--quiet"], cwd=os.path.join(ROOT, "rust"))
    return r.returncode == 0 and os.path.exists(RS_BIN)


class TestGenerated(unittest.TestCase):
    def test_wordlists_current(self):
        r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "gen_rust_data.py"), "--check"])
        self.assertEqual(r.returncode, 0, "rust/src/wordlists.rs is out of date")

    def test_unicode_tables_current(self):
        r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "gen_unicode_tables.py"), "--check"],
                           capture_output=True, text=True)
        if r.returncode != 0 and "differs" in r.stderr:
            import unicodedata
            if unicodedata.unidata_version != "15.1.0":
                self.skipTest(f"this Python has Unicode {unicodedata.unidata_version}; tables are 15.1.0")
        self.assertEqual(r.returncode, 0, r.stderr)


@unittest.skipUnless(build_rust(), "cargo / Rust CLI not available")
class TestParity(unittest.TestCase):
    def run_both(self, inputs, extra, tag):
        outs = {}
        tmp = tempfile.mkdtemp()
        try:
            for impl, cmd in (("py", PY), ("rs", [RS_BIN])):
                base = os.path.join(tmp, f"{tag}.{impl}")
                r = subprocess.run(cmd + inputs + extra + ["-o", base + ".json", "--bib-out", base + ".bib",
                                                           "--zotero-js", base + ".js"],
                                   capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, f"{impl} failed: {r.stderr}")
                outs[impl] = {"stdout": r.stdout}
                for ext in ("json", "bib", "js"):
                    with open(f"{base}.{ext}", "rb") as fh:
                        outs[impl][ext] = fh.read()
        finally:
            shutil.rmtree(tmp)
        for key in ("stdout", "json", "bib", "js"):
            self.assertEqual(outs["py"][key], outs["rs"][key], f"{tag}: {key} differs")
        return json.loads(outs["py"]["json"])

    def test_without_models(self):
        for path in INPUTS:
            with self.subTest(path=os.path.basename(path)):
                self.run_both([path], ["--models", "none"], os.path.basename(path))

    def test_several_files_and_params(self):
        files = [os.path.join(HERE, "fixtures", "edge_cases.bib"), os.path.join(ROOT, "examples", "microplastics.bib")]
        extra = ["--models", "none", "--param", "cluster_selection=leaf", "--param", "max_blocks=2",
                 "--param", "tag_prefix=b2b/", "--param", "rrf_k=30", "--format", "pubmed"]
        rep = self.run_both(files, extra, "multi")
        self.assertEqual(len(rep["inputs"]), 2)

    def check_models(self, names, tag):
        args = model_args(names)
        if args is None:
            self.skipTest(f"embedding models {names} not available (see module docstring)")
        for path in INPUTS:
            with self.subTest(path=os.path.basename(path)):
                rep = self.run_both([path], args, os.path.basename(path) + tag)
                self.assertEqual([m["name"] for m in rep["models"]], names)

    def test_with_scholar(self):
        # ships with the repository, so this always runs
        self.check_models(["scholar"], ".scholar")

    def test_with_default_models(self):
        self.check_models(list(B.DEFAULT_MODELS), ".default")

    def test_with_all_models(self):
        self.check_models([m["name"] for m in B.MODEL_REGISTRY], ".all")

    def test_verify_terms(self):
        blocks = [["systematic reviews", "systematic review"], ["LLM", "large language models", "GPT-4"],
                  ["screening", "screen", "naïve—unknown"], []]
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as fh:
            json.dump(blocks, fh)
            bf = fh.name
        try:
            inp = os.path.join(ROOT, "examples", "llm_screening.bib")
            a = subprocess.run(PY + [inp, "--verify-terms", bf], capture_output=True)
            b = subprocess.run([RS_BIN, inp, "--verify-terms", bf], capture_output=True)
            self.assertEqual(a.returncode, 0, a.stderr)
            self.assertEqual(a.stdout, b.stdout)
            self.assertEqual(json.loads(a.stdout)["verification"]["total"], 30)
        finally:
            os.unlink(bf)

    def test_errors_agree(self):
        inp = os.path.join(HERE, "fixtures", "edge_cases.bib")
        for bad in (["--param", "min_cluster_size=1"], ["--param", "gate_quantile=2"],
                    ["--param", "cluster_selection=foo"]):
            a = subprocess.run(PY + [inp, "--models", "none"] + bad, capture_output=True, text=True)
            b = subprocess.run([RS_BIN, inp, "--models", "none"] + bad, capture_output=True, text=True)
            self.assertEqual(a.returncode, 1)
            self.assertEqual(b.returncode, 1)
            self.assertEqual(a.stderr, b.stderr)


if __name__ == "__main__":
    unittest.main()
