"""Unit and end-to-end tests of the Python reference implementation.

    python -m unittest discover -s tests -v

Needs numpy.  Comparisons against the `hdbscan` / scikit-learn reference
implementations run only if those packages are installed.
"""
import json
import math
import os
import random
import sys
import unittest
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import bib2boolsearch as B  # noqa: E402

FIXTURE = os.path.join(HERE, "fixtures", "edge_cases.bib")


def read(path):
    return B.read_text(path)


class TestLatex(unittest.TestCase):
    def test_accents_and_symbols(self):
        self.assertEqual(B.latex_to_text(r"M\"{u}ller"), "Müller")
        self.assertEqual(B.latex_to_text(r"Garc\'{\i}a"), "García")
        self.assertEqual(B.latex_to_text(r"\v{S}koda and \c{c}a"), "Škoda and ça")
        self.assertEqual(B.latex_to_text(r"\alpha-helix \& co --- done"), "α-helix & co — done")
        self.assertEqual(B.latex_to_text(r"{The {GPT}-4} model~\cite{x}"), "The GPT-4 model")
        self.assertEqual(B.latex_to_text("a\n   b\t c"), "a b c")
        self.assertEqual(B.latex_to_text(r"\textit{in vitro}"), "in vitro")


class TestParser(unittest.TestCase):
    def test_macros_concat_and_comments(self):
        text = r"""
@string{jn = "Journal of " # "Things"}
@comment{ @article{fake, title={no}} }
@article{a1,
  title = {A {Title}},
  journal = jn # { Weekly},
  month = jan,
  year = 2020,
}
@book(b2, title = "Quoted {\"o} title", abstract={x})
"""
        w = []
        es = B.parse_bibtex(text, w)
        self.assertEqual([e["key"] for e in es], ["a1", "b2"])
        self.assertEqual(es[0]["fields"]["journal"], "Journal of Things Weekly")
        self.assertEqual(es[0]["fields"]["month"], "January")
        self.assertEqual(es[0]["fields"]["year"], "2020")
        self.assertEqual(es[1]["type"], "book")
        self.assertEqual(w, [])

    def test_error_recovery(self):
        text = "@article{bad, title = {unbalanced}\n@article{good, title={Fine}}\n"
        w = []
        es = B.parse_bibtex(text, w)
        self.assertEqual([e["key"] for e in es], ["good"])
        self.assertEqual(len(w), 1)
        self.assertIn("bad", w[0])

    def test_duplicate_field_and_undefined_macro(self):
        w = []
        es = B.parse_bibtex("@misc{k, title={One}, title={Two}, note=undefinedmacro}", w)
        self.assertEqual(es[0]["fields"]["title"], "One")
        self.assertTrue(any("duplicate field" in x for x in w))
        self.assertTrue(any("undefined macro" in x for x in w))


class TestTokenizer(unittest.TestCase):
    def test_fold_and_kinds(self):
        toks = B.analyze("Physics-informed NNs (PINNs). Naïve ﬁne-tuning")
        self.assertEqual([t.norm for t in toks], ["physics", "informed", "nns", "pinns", "naive", "fine", "tuning"])
        kinds = [t.kind for t in toks]
        self.assertEqual(kinds[0], B.K_SENT)
        self.assertEqual(kinds[1], B.K_JOIN)
        self.assertEqual(kinds[3], B.K_BREAK)
        self.assertEqual(kinds[4], B.K_SENT)

    def test_s_stemmer(self):
        for w, s in [("studies", "study"), ("analyses", "analyse"), ("networks", "network"), ("glass", "glass"),
                     ("virus", "virus"), ("species", "specy"), ("does", "doe"), ("bias", "bia")]:
            self.assertEqual(B.s_stem(w), s, w)

    def test_mask_urls(self):
        t = "Code: https://github.com/x/y. More at www.example.org, fine"
        m = B.mask_urls(t)
        self.assertEqual(len(m), len(t))
        self.assertNotIn("github", m)
        self.assertTrue(m.endswith(", fine"))
        self.assertIn(". More at", m)


class TestNested(unittest.TestCase):
    def test_nested_flags_fuzz(self):
        rng = random.Random(7)
        for _ in range(3000):
            spans = []
            for _ in range(rng.randint(0, 8)):
                a = rng.randint(0, 6)
                spans.append((a, a + rng.randint(1, 4)))
            want = [any(j != i and a2 <= a and b2 >= b and (b2 - a2) > (b - a)
                        for j, (a2, b2) in enumerate(spans)) for i, (a, b) in enumerate(spans)]
            self.assertEqual(B.nested_flags(spans), want, spans)


class TestNumerics(unittest.TestCase):
    def test_fsum_is_correctly_rounded(self):
        rng = random.Random(3)
        for _ in range(300):
            xs = [rng.uniform(-1, 1) * 10 ** rng.randint(-20, 20) for _ in range(rng.randint(0, 30))]
            exact = sum(Fraction(x) for x in xs)
            self.assertEqual(B.fsum(xs), float(exact))

    def test_quantize_unit(self):
        import numpy as np
        q = B.quantize_unit(np.array([3.0, 4.0]))
        self.assertEqual(q.tolist(), [629146, 838861])
        self.assertEqual(B.quantize_unit(np.zeros(3)).tolist(), [0, 0, 0])

    def test_round6(self):
        self.assertEqual(B.r6(0.1234565), 0.123456)  # binary value just below the tie
        self.assertEqual(B.r6(2.5e-7), 0.0)


def _random_dist(rng, n):
    pts = [(rng.gauss(c, .4), rng.gauss(c * 1.5, .4)) for c in (0, 3, 6) for _ in range(n // 3)]
    pts += [(rng.uniform(-2, 8), rng.uniform(-2, 10)) for _ in range(n - len(pts))]
    return [[math.dist(p, q) for q in pts] for p in pts]


class TestHDBSCAN(unittest.TestCase):
    def test_three_blobs(self):
        D = _random_dist(random.Random(1), 30)
        labels, info = B.hdbscan(D, 4, 4)
        self.assertEqual(len(info), 3)
        self.assertEqual(len(set(labels[:10]) - {-1}), 1)

    def test_against_reference_implementation(self):
        try:
            import numpy as np
            from sklearn.cluster import HDBSCAN
        except ImportError:
            self.skipTest("scikit-learn not installed")
        # min_samples=1: no ties in the mutual-reachability graph, so the result
        # is unique.  (With ties the reference sorts MST edges with an unstable
        # sort and can change its answer when the points are permuted; our
        # implementation breaks ties by edge order, deterministically.)
        rng = random.Random(11)
        for trial in range(40):
            n = rng.randint(8, 60)
            D = _random_dist(rng, n)
            mcs = rng.randint(2, 6)
            ms = 1
            for method in ("eom", "leaf"):
                ours, _ = B.hdbscan(D, mcs, ms, method)
                ref = HDBSCAN(min_cluster_size=mcs, min_samples=ms, metric="precomputed",
                              cluster_selection_method=method).fit(np.array(D)).labels_.tolist()
                # same partition (labels may be numbered differently)
                pairs = {}
                ok = len(ours) == len(ref)
                for a, b in zip(ours, ref):
                    if (a == -1) != (b == -1) or pairs.setdefault(a, b) != b:
                        ok = False
                self.assertTrue(ok, f"trial {trial} {method}: {ours} != {ref}")


class TestModels(unittest.TestCase):
    def test_registry(self):
        names = [m["name"] for m in B.MODEL_REGISTRY]
        self.assertEqual(len(names), len(set(names)))
        self.assertTrue(set(B.DEFAULT_MODELS) <= set(names))
        for m in B.MODEL_REGISTRY:
            self.assertEqual(sorted(m["files"]), sorted(B.MODEL_FILES))

    def test_scholar_ships_with_the_repository(self):
        spec = next(m for m in B.MODEL_REGISTRY if m["name"] == "scholar")
        self.assertEqual(B.model_file_url(spec, "tokenizer.json"),
                         "https://raw.githubusercontent.com/NobodyKnowNothing/bib2boolsearch/main/models/scholar/"
                         "tokenizer.json")
        import tempfile
        with tempfile.TemporaryDirectory() as empty_cache:
            # read from the checkout (SHA-256 checked): no cache, no network
            (m,) = B.load_models(["scholar"], empty_cache, offline=True)
            self.assertEqual(os.listdir(empty_cache), [])
        self.assertEqual(m.base_vocab, 30522)
        self.assertGreater(len(m.vocab), m.base_vocab)
        # domain words appended to the vocabulary are single tokens ...
        for w in ("resilience", "hegemony", "epistemology", "homeostasis", "gentrification"):
            self.assertGreaterEqual(m.vocab[w], m.base_vocab, w)
            self.assertEqual(len(m.token_ids(w)), 1, w)
        # ... but stay "rare" words for the pipeline, as with the general-English models
        self.assertTrue(B._is_rare_word("resilience", [m]))
        self.assertTrue(B._is_rare_word("gentrification", [m]))
        self.assertFalse(B._is_rare_word("network", [m]))
        self.assertFalse(B._is_rare_word("2024", [m]))


class TestPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inputs = [("edge_cases.bib", read(FIXTURE))]
        cls.report, cls.bib, cls.js = B.run_pipeline(cls.inputs, [])

    def test_corpus(self):
        c = self.report["corpus"]
        self.assertEqual(c["documents"], 4)
        self.assertEqual(c["skipped"], ["notitle"])
        self.assertEqual(c["duplicates"], [{"key": "duplicate2021", "duplicate_of": "muller2021deep"}])
        self.assertTrue(any("broken" in w for w in self.report["warnings"]))

    def test_acronyms(self):
        self.assertIn({"short": "tar", "long": "technology assisted review"}, self.report["acronyms"])

    def test_query_is_verified(self):
        v = self.report["verification"]
        self.assertEqual(v["matched"], v["total"])
        for d in v["documents"]:
            for e in d["blocks"]:
                self.assertIsNotNone(e["term"])
        q = self.report["query"]
        self.assertTrue(q["pubmed"].count("[tiab]") >= 2)
        self.assertTrue(q["scopus"].startswith("TITLE-ABS-KEY("))
        self.assertTrue(q["wos"].startswith("TS=("))
        self.assertEqual(self.report["query_sha256"], B.sha256_hex(q["generic"].encode("utf-8")))

    def test_deterministic(self):
        r2, bib2, js2 = B.run_pipeline(self.inputs, [])
        self.assertEqual(json.dumps(r2), json.dumps(self.report))
        self.assertEqual(bib2, self.bib)
        self.assertEqual(js2, self.js)

    def test_expected_output(self):
        exp = os.path.join(HERE, "expected", "edge_cases.nomodels.json")
        with open(exp, encoding="utf-8") as fh:
            want = fh.read()
        self.assertEqual(json.dumps(self.report, ensure_ascii=False, indent=2) + "\n", want)

    def test_augmented_bib_and_zotero(self):
        tags = {a["key"]: [t["tag"] for t in a["tags"]] for a in self.report["zotero"]["assignments"]}
        self.assertTrue(any(tags.values()))
        # entries without a keywords field get one, existing keywords are kept
        self.assertGreater(self.bib.count("keywords"), 0)
        self.assertIn("const ASSIGNMENTS = [", self.js)
        self.assertIn(self.report["query_sha256"], self.js)
        w = []
        reparsed = B.parse_bibtex(self.bib, w)
        self.assertEqual(len(reparsed), len(B.parse_bibtex(self.inputs[0][1], [])))

    def test_verify_terms(self):
        blocks = [["systematic reviews", "machine learning"], ["citation", "citations", "nonexistent phrase"]]
        res = B.verify_terms(self.inputs, blocks)
        self.assertEqual(res["verification"]["matched"], 4)
        res = B.verify_terms(self.inputs, [["zzzz unknown"]])
        self.assertEqual(res["verification"]["matched"], 0)
        self.assertEqual(B.verify_terms(self.inputs, [])["query"]["generic"], "")

    def test_params(self):
        with self.assertRaises(ValueError):
            B.run_pipeline(self.inputs, [], {"min_cluster_size": 1})
        with self.assertRaises(ValueError):
            B.run_pipeline(self.inputs, [], {"nope": 1})
        r, _, _ = B.run_pipeline(self.inputs, [], {"tag_prefix": "b2b:"})
        self.assertTrue(all(c["tag"].startswith("b2b:") for c in r["zotero"]["concepts"]))

    def test_empty_input(self):
        r, bib, js = B.run_pipeline([("empty.bib", "")], [])
        self.assertEqual(r["corpus"]["documents"], 0)
        self.assertEqual(r["query"]["generic"], "")
        self.assertEqual(r["verification"]["matched"], 0)


class TestSpecificity(unittest.TestCase):
    def test_helpers_and_adjectives(self):
        self.assertEqual(B._log2_approx(0.5), 0.0)
        self.assertEqual(B._log2_approx(1.0), 0.0)
        self.assertEqual(B._log2_approx(2.0), 1.0)
        self.assertEqual(B._log2_approx(8.0), 3.0)
        self.assertEqual(B._log2_approx(1024.0), 10.0)
        self.assertEqual(B._word_rank("anything", []), 30000)
        self.assertEqual(B._term_prev(["llm"], "LLM", []), 200.0 / 30200.0)
        import tempfile
        with tempfile.TemporaryDirectory() as empty_cache:
            (m,) = B.load_models(["scholar"], empty_cache, offline=True)
        # frequent English words rank much lower than domain terms
        self.assertLess(B._word_rank("high", [m]), 1000)
        self.assertEqual(B._word_rank("gentrification", [m]), 30000)
        self.assertGreater(B._term_prev(["high"], "high", [m]), 0.1)
        self.assertLess(B._term_prev(["gentrification"], "gentrification", [m]), 0.01)
        # stopword-like adjectives are excluded as single words, but multi-word phrases stay
        bib = (
            "@article{a, title={High school students and fixed mindsets}, "
            "abstract={Greater gains in school performance with incremental mindsets.}}\n"
            "@article{b, title={High school outcomes and malleable mindsets}, "
            "abstract={Larger effects in school performance with incremental mindsets.}}\n"
            "@article{c, title={High school engagement and growth mindsets}, "
            "abstract={Greater motivation and school performance with incremental mindsets.}}\n"
            "@article{d, title={High school motivation and incremental mindsets}, "
            "abstract={High achievement and school performance with malleable mindsets.}}\n"
        )
        rep, _, _ = B.run_pipeline([("s.bib", bib)], [m])
        cand_terms = {c["term"] for c in rep["candidates"]}
        self.assertNotIn("high", cand_terms)
        self.assertNotIn("greater", cand_terms)
        self.assertIn("high school", cand_terms)
        q_terms = {t for b in rep["blocks"] for t in b["terms"]}
        self.assertFalse(q_terms & {"high", "greater", "large", "larger"})


if __name__ == "__main__":
    unittest.main()
