# bib2boolsearch

**Seed papers in, verifiable Boolean search query out.**
bib2boolsearch takes a BibTeX/BibLaTeX file of papers you already know are
relevant and returns a reproducible `(A OR B) AND (C OR D)` search string. Every
seed paper is checked against the query, and you also get canonical Zotero tags.

- **Website** (runs locally in your browser, Rust → WebAssembly):
  https://nobodyknownothing.github.io/bib2boolsearch/
- **Python** reference implementation: [`bib2boolsearch.py`](bib2boolsearch.py) (single file, needs only `numpy`)
- **Rust** implementation and native CLI: [`rust/`](rust/) (the same code as the website)

The pipeline is deterministic. The same inputs, models and parameters give
byte-identical reports, queries, tagged BibTeX and Zotero scripts in all three
implementations, on any machine. The test suite checks this.

```
$ python bib2boolsearch.py examples/llm_screening.bib -o report.json
("systematic reviews" OR "systematic review" OR SRs OR "systematic literature reviews") AND (LLMs OR LLM OR "large language models" OR "large language model" OR LLaMA) AND (screening)
# seed recall 26/30  blocks=3  candidates=250  sha256=c94e46c6433e405a
```

## Contents

- [Quick start](#quick-start)
- [How it works](#how-it-works)
- [Outputs](#outputs)
- [Reproducibility](#reproducibility)
- [Parameters](#parameters)
- [Examples](#examples)
- [Limitations](#limitations)
- [Development](#development)
- [References](#references)

## Quick start

**Website.** Open the page and drop one or more `.bib` files on it, or try an
example. Pick the embedding models and press *Build query*. Each model is
downloaded once from Hugging Face (about 30 MB, pinned revision, SHA-256
checked) and cached in the browser. Your bibliography is never uploaded. You
can remove terms or add the suggested ones, and the edited query is checked
against the seeds again straight away.

**Python** (Python 3 with `numpy`):

```bash
python bib2boolsearch.py seeds.bib -o report.json --bib-out seeds-tagged.bib --zotero-js zotero.js
```

```bash
python bib2boolsearch.py seeds.bib --format pubmed --models science,general --param max_blocks=2
```

On first use the models are downloaded to `~/.cache/bib2boolsearch`. Use
`--offline` to forbid downloads, `--model-dir NAME=DIR` to use local copies,
or `--models none` to rely on co-occurrence only.

**Rust** (native CLI, same options; it reads models from `--model-dir` or from
the cache the Python CLI fills, but never downloads):

```bash
cd rust && cargo run --release -- ../seeds.bib -o report.json
```

**Checking an edited query.** Both CLIs can check any list of OR-blocks against
the seeds, for example a query you have tuned by hand:

```bash
echo '[["systematic review", "SRs"], ["LLM", "GPT-4"], ["screening"]]' > blocks.json
python bib2boolsearch.py seeds.bib --verify-terms blocks.json
```

## How it works

The aim is that synonyms and interdisciplinary wording are never missed, while
staying grounded in the seed papers: every query term occurs in at least one
seed, and every decision is recorded in the report.

1. **Parse.** BibTeX and BibLaTeX, including `@string` macros, `#`
   concatenation, `@comment`/`@preamble`, `{…}` and `(…)` entries, and LaTeX
   accents and symbols converted to Unicode. A broken entry is skipped with a
   warning. Entries without title and abstract are skipped, and duplicates (same
   DOI, else same title) are removed.

2. **Candidate terms.** Phrases are extracted from titles and abstracts as
   stopword-delimited n-grams, RAKE-style (Rose et al. 2010), of up to
   `max_ngram` units. A hyphenated compound counts as one unit, and suffixes
   that make a modifier ("LLM-*based*") are split off. Author keywords and Zotero
   tags (`keywords`, `mendeley-tags`, …) are candidates too.
   - Morphological variants are merged with Harman's S-stemmer ("network" /
     "networks").
   - Acronyms and their long forms ("technology assisted review (TAR)") are
     merged with the Schwartz–Hearst algorithm (2003).
   - A nested-fragment filter in the spirit of C-value (Frantzi et al. 2000)
     drops phrases that are almost always part of a longer candidate ("language"
     in "large language models"). Words that are rare in general English, such
     as "navier-stokes", are exempt.
   - Hyponym links come from Hearst patterns (1992): "LLMs *such as* GPT-4",
     "*e.g.*", "*including*", "*and other*". A link counts only if at least
     `min_df` seeds attest it.
   - URLs are masked so that "github" and "com" never become terms.

3. **Embeddings, with context for short terms.** Each term is embedded by an
   ensemble of static Model2Vec embedding models, distilled from sentence
   transformers (Tulkens & van Dongen 2024):

   | name | model | trained on |
   |---|---|---|
   | `science` | [minishlab/potion-science-8M](https://huggingface.co/minishlab/potion-science-8M) | arXiv + PubMed text |
   | `biomed` | [NeuML/pubmedbert-base-embeddings-8M](https://huggingface.co/NeuML/pubmedbert-base-embeddings-8M) | PubMedBERT, biomedical |
   | `general` | [minishlab/potion-base-8M](https://huggingface.co/minishlab/potion-base-8M) | general English |

   Static embeddings are a WordPiece tokenizer plus a lookup table, so they are
   exact and fast in plain numpy and in WebAssembly, with no ML runtime and no
   GPU. A term's vector is combined with the embedded context of the sentences it
   occurs in (weight `context_weight`). Short terms, acronyms and tag-only terms
   get a much larger context weight (`short_context_weight`); this
   context-enrichment step is what lets "SRs" or "MPP" land next to their
   meaning. Mean-centring ("all-but-the-top", Mu & Viswanath 2018) removes the
   direction every term of the seed set shares.

4. **Rank fusion.** There is one signal per model, plus a paradigmatic
   co-occurrence signal: two terms are similar if they occur in the same ±2-word
   contexts, i.e. they are interchangeable. This is the classic signal for
   synonym discovery (Shen et al. 2019, *SynSetMine*; Qu et al. 2017). For each
   signal, every term gets its top `neighbors` neighbours above a percentile gate
   (`gate_quantile`). The rankings are fused with **Reciprocal Rank Fusion**
   (Cormack et al. 2009), symmetrised and normalised to [0, 1]. Using ranks
   makes the scientific, biomedical, general and corpus-statistical views
   comparable without calibrating their scores. A term that one view misses but
   another ranks highly still gets through, which helps with interdisciplinary
   vocabulary.

5. **Clustering into concepts.** HDBSCAN (Campello et al. 2013) runs on the
   fused distances. It is an exact, deterministic port that matches
   scikit-learn whenever the result is unique. Unclustered terms are attached
   to a cluster if they are strong fused neighbours (`attach_threshold`).
   Members that are not close to the cluster's anchor term (`anchor_threshold`)
   are dropped, which stops single-linkage chaining.

6. **Orthogonal blocks.** Blocks are chosen greedily. Each block must match at
   least `min_block_coverage` of the seeds by itself and must be orthogonal to
   the blocks already chosen: no shared terms, no term nested in another
   block's term, centroid cosine ≤ `max_block_similarity`. The AND of all
   blocks must keep at least `target_recall` of the seeds. Blocks are ranked by
   the seeds they match through terms that occur on their own, not only inside
   a longer phrase.
   - Hyponyms attested in the seeds join their hypernym's block.
   - **Seed repair** adds the strong neighbours of a block's core
     (`repair_threshold`) that recover seeds the block missed. A plain common
     word must also be close to the block's anchor term.
   - Phrases already covered by a shorter phrase of the same block are pruned.

7. **Query, verification, tags.**
   - The blocks are rendered for generic Boolean syntax, PubMed (`[tiab]`),
     Scopus (`TITLE-ABS-KEY`) and Web of Science (`TS=`).
   - Every seed is checked: a seed matches when, for every block, some term
     occurs as an exact token sequence in its title, abstract or keywords. The
     report lists the term and field per block for each seed, the unmatched
     seeds, and suggestions that would recover them.
   - The canonical Zotero tags are one per block, plus one per other cluster
     that contains an author keyword. A tag is assigned to a paper only where
     one of its terms occurs in that paper. Author keywords are preferred as
     tag names.

This follows the *objective approach* to building search strategies from a set
of known relevant studies (Hausner et al. 2012). It goes further than earlier
automatic methods (Scells et al. 2020; Wang et al. 2023 for LLM-based
generation) by staying deterministic and grounded: nothing is generated that
is not in the seeds, and the query is verified before you see it.

## Outputs

- **Query** (stdout, `--format generic|pubmed|scopus|wos`) and its fingerprint,
  the SHA-256 of the generic query.
- **Report** (`-o report.json`):
  - `inputs`: name, SHA-256 and number of entries of each file.
  - `models`: repository and pinned revision of each model.
  - `params`, and `corpus` statistics.
  - `signals`: name and similarity gate of each signal.
  - `acronyms`.
  - `candidates`: every term with its variants, aliases, seed count, cluster,
    block, and top fused neighbours with their rank in each signal.
  - `clusters`.
  - `blocks`: terms, nodes with provenance (`cluster`, `attached`, `hyponym`
    with the attesting seed, `repair`), pruned phrases, coverage and
    suggestions.
  - `query`, `query_sha256`.
  - `verification`: per seed, the matching term and field for each block.
  - `zotero`: concepts and assignments.
  - `warnings`.
- **Tagged BibTeX** (`--bib-out`): your original file with the canonical tags
  merged into each entry's `keywords` field. Nothing else is changed.
- **Zotero script** (`--zotero-js`): in Zotero 7, go to *Tools → Developer →
  Run JavaScript*, tick *Run as async function* and run the script. Items are
  matched by DOI, then by title, and tagged.

## Reproducibility

- **Pinned models.** The Hugging Face revision is fixed and the SHA-256 of every
  file read is checked, in the browser too.
- **Exact arithmetic.** Unit vectors are quantised to 64-bit fixed point
  (2^20), so cosine similarities are exact integer dot products. Norms use a
  correctly rounded sum (`math.fsum`, ported to Rust). There are no
  transcendental functions (only `sqrt`), no fused multiply-add, and every sort
  has a total order. The result is the same on any CPU and in any browser.
- **Same Unicode everywhere.** Character classes and lowercasing come from
  tables generated from Python's `unicodedata` (Unicode 15.1;
  `scripts/gen_unicode_tables.py`), not from whatever the host platform ships.
- **Byte-identical outputs.** The Rust code writes JSON exactly like Python's
  `json.dumps`. The tests compare the Python CLI, the Rust CLI and the website
  byte for byte, with and without models.
- **A full record.** The report contains everything needed to reproduce the
  run: tool version, input hashes, model revisions, all parameters and the
  query fingerprint. The website prints the equivalent CLI command.

## Parameters

Set them with `--param key=value`, or in the website's *Parameters* panel.

| parameter | default | meaning |
|---|---|---|
| `min_df` | 2 | min seed papers a phrase must occur in (tags exempt; 1 when there are fewer than 4 seeds) |
| `max_ngram` | 4 | max units per phrase |
| `max_candidates` | 250 | cap on candidate terms (by number of seeds) |
| `fragment_ratio` | 0.25 | min share of a phrase's occurrences that are not inside a longer candidate |
| `context_weight` | 0.2 | weight of the context embedding for ordinary terms |
| `short_context_weight` | 0.5 | … for short terms, acronyms and tag-only terms |
| `max_contexts` | 20 | context sentences / abstracts embedded per term |
| `cooc_window` | 2 | ± words of the co-occurrence signal |
| `gate_quantile` | 0.9 | per-signal percentile a similarity must reach |
| `neighbors` | 10 | neighbours per term and signal fed into RRF |
| `rrf_k` | 10 | RRF constant |
| `min_cluster_size` | 2 | HDBSCAN |
| `min_samples` | 2 | HDBSCAN (includes the point itself) |
| `cluster_selection` | eom | HDBSCAN: `eom` or `leaf` |
| `anchor_threshold` | 0.4 | fused similarity to the block anchor needed to stay in a block |
| `attach_threshold` | 0.5 | fused similarity needed to attach an unclustered term |
| `repair_threshold` | 0.5 | fused similarity of a seed-repair addition |
| `max_blocks` | 3 | max AND-ed blocks |
| `min_block_coverage` | 0.3 | share of seeds a block must match on its own |
| `target_recall` | 0.8 | share of seeds the whole query must keep |
| `max_block_similarity` | 0.6 | max mean centroid cosine between two blocks |
| `tag_prefix` | (empty) | prefix for the canonical Zotero tags |

## Examples

These are the seed sets in [`examples/`](examples/) (arXiv metadata, CC0), run
with all three models:

| seeds | query | seeds matched |
|---|---|---|
| LLMs for review screening (30) | `("systematic reviews" OR "systematic review" OR SRs OR "systematic literature reviews") AND (LLMs OR LLM OR "large language models" OR "large language model" OR LLaMA) AND (screening)` | 26/30 |
| Microplastics (30) | `(microplastics OR microplastic) AND (water OR waters OR "marine environment" OR "marine environments" OR aquatic OR seawater OR underwater OR lakes)` | 26/30 |
| Physics-informed NNs (30) | `("neural networks" OR "neural network" OR PINNs OR PINN OR "physics-informed learning") AND ("navier-stokes" OR NSE) AND (flow OR flows OR "fluid dynamics" OR "fluid dynamic" OR "velocity field")` | 26/30 |
| GNNs for molecules (200) | `("graph neural networks" OR GNNs OR "graph neural network" OR GNN) AND (molecules OR molecule OR "molecular property prediction" OR MPP OR … OR "molecular design")` | 175/200 |

Without models (`--models none`), co-occurrence alone lets generic words into
the blocks. For the microplastics seeds it gives
`(microplastics OR microplastic OR coastal) AND (water OR … OR removal OR continue …) AND (environmental OR high OR training …)`.
Adding the embedding ensemble is what keeps the blocks on topic. The website
and the report list the unmatched seeds and the terms that would recover them,
so you can decide whether to add them.

## Limitations

- The query can only be as good as the seed set. Seeds without abstracts give
  few candidates, and a concept that appears in only one seed is not
  generalised (see `min_df`).
- Seed recall is measured on the seeds themselves. It shows the query is
  consistent with what you know; it does not estimate recall on unseen
  studies. Validate with a held-out set of known relevant papers when that
  matters.
- Terms are matched as exact token sequences after Unicode folding and
  S-stemming of variants. Truncation (`molecul*`), proximity operators and
  controlled vocabulary (MeSH) are not generated. Add them by hand where your
  database supports them.
- The tool is built for English-language titles and abstracts.

## Development

```
bib2boolsearch.py        Python reference implementation + CLI
rust/                    Rust implementation (library, native CLI, WebAssembly API)
index.html, assets/      static website (assets/worker.js runs the WebAssembly in a Web Worker)
pkg/                     WebAssembly build served by the website (scripts/build-web.sh)
examples/                example seed sets
scripts/                 build script and generators of the Rust word lists / Unicode tables
tests/                   unit, cross-implementation and browser tests; expected outputs
```

Build the WebAssembly package (needs `rustup target add wasm32-unknown-unknown`
and `cargo install wasm-bindgen-cli --version 0.2.100`):

```bash
scripts/build-web.sh
```

Run the tests:

```bash
python -m unittest discover -s tests -v
```

```bash
cd rust && cargo test --release
```

```bash
NODE_PATH=$(npm root -g) node tests/web_e2e.mjs
```

- `python -m unittest discover -s tests -v` runs the Python unit tests and the
  Python ↔ Rust parity tests. The parity tests run with models too when they
  are in the cache or in `B2B_MODEL_DIRS`.
- `cargo test --release` runs the Rust tests against `tests/expected/`.
- `node tests/web_e2e.mjs` runs the website in headless Chromium and compares
  its downloads with the CLI output. It needs Playwright; add
  `--models-dir DIR` to serve the models locally.

After changing a word list in `bib2boolsearch.py`, run
`python scripts/gen_rust_data.py`. To serve the website locally, run
`python -m http.server` and open http://localhost:8000/.

## References

- Campello, Moulavi & Sander (2013). Density-based clustering based on hierarchical density estimates. *PAKDD*. (HDBSCAN)
- Cormack, Clarke & Büttcher (2009). Reciprocal rank fusion outperforms Condorcet and individual rank learning methods. *SIGIR*.
- Frantzi, Ananiadou & Mima (2000). Automatic recognition of multi-word terms: the C-value/NC-value method. *IJDL*.
- Harman (1991). How effective is suffixing? *JASIS*. (S-stemmer)
- Hausner et al. (2012). Routine development of objectively derived search strategies. *Systematic Reviews* 1:19.
- Hearst (1992). Automatic acquisition of hyponyms from large text corpora. *COLING*.
- Mu & Viswanath (2018). All-but-the-top: simple and effective postprocessing for word representations. *ICLR*.
- Qu, Ren, Zhang & Han (2017). Automatic synonym discovery with knowledge bases. *KDD*. [arXiv:1706.08186](https://arxiv.org/abs/1706.08186)
- Rose, Engel, Cramer & Cowley (2010). Automatic keyword extraction from individual documents. (RAKE)
- Scells, Zuccon, Koopman & Clark (2020). Automatic Boolean query formulation for systematic review literature search. *WWW*; Scells et al. (2020). A computational approach for objectively derived systematic review search strategies. *ECIR*.
- Schwartz & Hearst (2003). A simple algorithm for identifying abbreviation definitions in biomedical text. *PSB*.
- Shen et al. (2019). Mining entity synonyms with efficient neural set generation. *AAAI*. [arXiv:1811.07032](https://arxiv.org/abs/1811.07032)
- Tulkens & van Dongen (2024). Model2Vec: fast state-of-the-art static embeddings. [github.com/MinishLab/model2vec](https://github.com/MinishLab/model2vec)
- Wang, Scells, Koopman & Zuccon (2023). Can ChatGPT write a good Boolean query for systematic review literature search? *SIGIR*. [doi:10.1145/3539618.3591703](https://doi.org/10.1145/3539618.3591703)
