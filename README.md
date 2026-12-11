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
("systematic reviews" OR "systematic review" OR SRs) AND (LLMs OR LLM OR "large language models" OR "large language model") AND (screening)
# seed recall 26/30  blocks=3  candidates=250  sha256=b00e2318a835c39d
```

## Contents

- [Quick start](#quick-start)
- [How it works](#how-it-works)
- [Outputs](#outputs)
- [Reproducibility](#reproducibility)
- [Parameters](#parameters)
- [Embedding models](#embedding-models)
- [Examples](#examples)
- [Limitations](#limitations)
- [Development](#development)
- [References](#references)

## Quick start

**Website.** Open the page and drop one or more `.bib` files on it, or try an
example. Pick the embedding models and press *Build query*. Each model is
downloaded once (30–40 MB; `scholar` from the site itself, the others from
Hugging Face; pinned, SHA-256 checked) and cached in the browser. Your bibliography is never uploaded. You
can remove terms or add the suggested ones, and the edited query is checked
against the seeds again straight away.

**Python** (Python 3 with `numpy`):

```bash
python bib2boolsearch.py seeds.bib -o report.json --bib-out seeds-tagged.bib --zotero-js zotero.js
```

```bash
python bib2boolsearch.py seeds.bib --format pubmed --models science,general --param max_blocks=2
```

`scholar` is read from the checkout (`models/scholar/`). The other models are
downloaded to `~/.cache/bib2boolsearch` on first use. Use `--offline` to forbid
downloads, `--model-dir NAME=DIR` to use local copies, or `--models none` to rely
on co-occurrence only.

**Rust** (native CLI, same options; it reads models from `--model-dir`, from the
checkout (`scholar`) or from the cache the Python CLI fills, but never
downloads):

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
   | `scholar` | [`models/scholar/`](models/scholar/), trained for this project | OpenAlex abstracts from every field |

   See [Embedding models](#embedding-models) for what each one covers and how
   they compare.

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

6. **Orthogonal blocks.** Each block must match at least
   `min_block_coverage` of the seeds by itself, and blocks in a combination must
   be orthogonal: no shared terms, no term nested in another block's term,
   centroid cosine ≤ `max_block_similarity`. General-English prevalence of
   single words is estimated deterministically from the loaded models'
   `base_vocab` rank (`0` without models, with stopword-like
   adjectives/adverbs/comparatives marked generic), giving each block a
   specificity score. Combinations of 1..`max_blocks` orthogonal blocks are
   searched with a two-tier objective: among combinations whose AND keeps at
   least `target_recall` of the seeds and clears a minimum specificity floor,
   pick the highest free-term-weighted specificity; otherwise maximize
   specificity-saturated squared recall over a relaxed coverage floor (or fall
   back to the best single block at `min_block_coverage`).
   - **Specific sub-blocks** are formed from narrower core subsets when broad
     single words would dilute specificity.
   - Hyponyms attested in the seeds join their hypernym's block.
   - **Seed repair** adds strong neighbours of a block's core
     (`repair_threshold`) that recover seeds the block missed, skipping generic
     or high-prevalence terms and terms with no net recall gain; a plain common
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

## Embedding models

The embeddings decide which phrases of the seeds end up in the same OR-block,
so a model has to know the vocabulary of the seeds' field.

| name | what it contains | vocabulary |
|---|---|---|
| `science` | [bge-base-en-v1.5](https://huggingface.co/BAAI/bge-base-en-v1.5) distilled with Model2Vec and Tokenlearn on arXiv and PubMed papers ([armanc/scientific_papers](https://huggingface.co/datasets/armanc/scientific_papers): ~200k arXiv, ~120k PubMed) | BERT's general-English WordPiece, 29,528 tokens |
| `biomed` | NeuML's PubMedBERT sentence embeddings distilled with Model2Vec (biomedical) | PubMedBERT's WordPiece, 30,522 tokens |
| `general` | bge-base-en-v1.5 distilled on general web text (C4) | same as `science` |
| `scholar` | bge-base-en-v1.5, phrase-level token learning on ~195k OpenAlex abstracts from all 252 subfields of all 26 fields, with extra samples from the social sciences and humanities and from 26 complex-systems topics | BERT's 30,522 tokens + 49,921 whole words from scholarly abstracts |

`science` and `biomed` were trained on no social-science, humanities, law or
history text, and `general` on web text rather than scholarly writing. Their
vocabularies also split many words of those fields into pieces with no meaning
of their own. A static model can only
represent such a word as the sum of its pieces' vectors:

| word | `science` / `general` | `biomed` | `scholar` |
|---|---|---|---|
| resilience | res ##ili ##ence | resilience | resilience |
| hegemony | he ##ge ##mony | he ##ge ##mon ##y | hegemony |
| epistemology | ep ##iste ##mology | epist ##em ##ology | epistemology |
| tort | tor ##t | tort | tort |
| historiography | his ##tori ##ography | histor ##io ##graphy | historiography |
| gentrification | gen ##tri ##fication | gent ##ri ##fi ##cat ##ion | gentrification |
| stigmergy | st ##ig ##mer ##gy | stigm ##ergy | stigmergy |
| autopoiesis | auto ##po ##ies ##is | auto ##po ##iesis | autopoiesis |

`scholar` was trained for bib2boolsearch to close this gap (details and
build scripts: [`models/scholar/`](models/scholar/),
[`scripts/scholar/`](scripts/scholar/)). It keeps BERT's vocabulary and appends
the words that occur in at least five abstracts of the training corpus. It is
trained on what the pipeline actually does: the normalised sum of a phrase's
token vectors is fitted to bge-base-en-v1.5's embedding of the phrase. The
appended words do not change which words count as rare in general English
(see the nested-fragment filter): only the first 30,522 entries are used for
that.

**Synonym benchmark** ([`scripts/eval/thesaurus_benchmark.py`](scripts/eval/thesaurus_benchmark.py)).
For each label of a thesaurus concept, the model has to rank the concept's
other labels first among all labels of the thesaurus (2,000–14,000
candidates). Plurals and spelling variants are not counted, since the
pipeline merges them anyway. The labels were left out of `scholar`'s training
data. Scores are MRR / recall@10 over up to 2,500 queries per thesaurus:

| model | STW (economics) | ELSST (social sciences) | UNESCO | EuroVoc (law, politics) | MeSH F/I/K | complexity | mean |
|---|---|---|---|---|---|---|---|
| `science` | 0.480 / 0.70 | 0.533 / 0.77 | 0.467 / 0.72 | 0.507 / 0.70 | 0.675 / 0.82 | 0.739 / 0.88 | 0.567 / 0.77 |
| `biomed` | 0.369 / 0.56 | 0.429 / 0.67 | 0.363 / 0.59 | 0.430 / 0.62 | 0.627 / 0.78 | 0.723 / 0.85 | 0.490 / 0.68 |
| `general` | 0.493 / 0.71 | 0.527 / 0.77 | 0.469 / 0.73 | 0.519 / 0.72 | 0.682 / 0.82 | 0.720 / 0.85 | 0.568 / 0.77 |
| `scholar` | **0.547 / 0.77** | **0.592 / 0.83** | **0.543 / 0.82** | **0.567 / 0.76** | **0.727 / 0.86** | **0.770** / 0.89 | **0.625 / 0.82** |
| `science` + `biomed` + `general` | 0.452 / 0.70 | 0.517 / 0.78 | 0.453 / 0.74 | 0.497 / 0.72 | 0.674 / 0.84 | 0.741 / 0.86 | 0.556 / 0.77 |
| `science` + `general` + `scholar` | 0.512 / 0.74 | 0.556 / 0.81 | 0.494 / 0.77 | 0.534 / 0.74 | 0.697 / 0.85 | 0.734 / 0.88 | 0.588 / 0.80 |
| all four | 0.483 / 0.74 | 0.543 / 0.81 | 0.479 / 0.77 | 0.523 / 0.74 | 0.694 / 0.85 | 0.736 / 0.87 | 0.576 / 0.80 |
| `biomed` + `scholar` | 0.451 / 0.73 | 0.521 / 0.81 | 0.461 / 0.78 | 0.508 / 0.74 | 0.689 / 0.86 | 0.763 / **0.91** | 0.565 / 0.81 |

(MeSH F/I/K: psychology, social phenomena, humanities. Complexity: 50
hand-made OR-sets of complex-systems terms, [`scripts/eval/complexity_groups.json`](scripts/eval/complexity_groups.json).)

`scholar` is better than every Hugging Face model in every set, and better
alone than in any ensemble: rank fusion with weaker models dilutes its
neighbours. `biomed` is the weakest model outside biomedicine, and `scholar`
leads in biomedicine too:

| model | MeSH C (diseases) | MeSH E+G (techniques, processes) |
|---|---|---|
| `science` | 0.688 / 0.82 | 0.680 / 0.83 |
| `biomed` | 0.705 / 0.82 | 0.690 / 0.84 |
| `general` | 0.676 / 0.81 | 0.676 / 0.82 |
| `scholar` | **0.733 / 0.84** | **0.748 / 0.88** |

(These two sets were not removed from `scholar`'s training phrases: 12% and 23%
of their labels occur among them.) For comparison,
the transformer `scholar` was trained from (bge-base-en-v1.5, 110M parameters,
far too slow for this pipeline) reaches a mean MRR of 0.716. `scholar` closes
about 40% of the gap between `science` and that model.

**Search benchmark** ([`scripts/eval/search_benchmark.py`](scripts/eval/search_benchmark.py)).
The references of 24 review articles serve as sets of known relevant papers.
The reviews come from sociology, politics, economics, law, psychology,
anthropology, history, urban and gender studies, education and
complex-systems research. Each reference list is split in half. The query is
built from one half and must find the other half, which it has never seen.
"Hits" is the number of OpenAlex works the query matches in title and
abstract, i.e. how much you would have to screen.

| models | seeds matched | held-out papers matched | held-out papers found in OpenAlex | median OpenAlex hits | queries with one block |
|---|---|---|---|---|---|
| `science`, `general`, `scholar` (default) | 0.71 | 0.61 | 0.62 | 782 k | 19/24 |
| `science`, `general`, `scholar` (before specificity selection) | 0.77 | 0.66 | 0.67 | 5.6 M | 21/24 |
| `science`, `biomed`, `general` | 0.70 | 0.62 | 0.63 | 946 k | 22/24 |
| `science`, `biomed`, `general` (before specificity selection) | 0.75 | 0.66 | 0.67 | 5.3 M | 23/24 |
| `scholar` | 0.70 | 0.60 | 0.62 | 2.3 M | 23/24 |
| `scholar` (before specificity selection) | 0.73 | 0.64 | 0.65 | 6.9 M | 23/24 |

Prior baseline runs (not re-measured after specificity block selection):
all four models (`0.65` OpenAlex held-out recall, `5.9 M` median hits),
`scholar` with `target_recall=0.6` (`0.59`, `4.7 M`, `18/24` one-block),
`science`, `biomed`, `general` with `target_recall=0.6` (`0.58`, `2.3 M`, `14/24` one-block),
and `none` with `target_recall=0.6` (`0.51`, `1.4 M`, `0/24` one-block).

Penalising high-frequency general-English words and searching orthogonal
block combinations cuts median OpenAlex hits roughly sevenfold for the default
models (`5.6 M` to `782 k`) while keeping `0.62` OpenAlex held-out recall. For
example, under the default models:
- **Mindsets** moves from `(high OR greater OR large OR stronger OR extremely OR "school performance")` (`44.6 M` hits, `0.35` held-out recall) to `(malleable OR incremental OR malleability)` (`725 k` hits, `0.43` held-out recall).
- **Minimum wage and inequality** builds `("minimum wage" OR "minimum wages") AND (inequality OR "wage distribution" OR "wage distributions" OR disparities)` (`3,032` hits at `0.44` held-out recall vs `20,949` hits previously).
- **Systems thinking in public health** narrows from `27.9 M` hits (`0.64` recall) to `294 k` hits (`("systems thinking" OR "complex systems" OR "complex system" OR "system dynamics" OR "systems science" OR "approach builds")`, `0.61` recall).

**Default models.** `science`, `general` and `scholar` are the default. On
its own, `scholar` has strong synonyms, but with a single model the
co-occurrence signal carries half the weight in rank fusion and lets more
common words into the blocks (`2.3 M` median hits vs `782 k` for the three-model
default). Using all three keeps the blocks tighter and delivers better synonyms
(`0.588` vs `0.556` MRR against the previous `science`, `biomed`, `general`
default; `biomed` scored lowest across synonym sets). Pass `--models` (or tick
the models on the website) to choose others. For very heterogeneous reference
lists where you want still tighter queries, lower `target_recall`, or edit the
blocks in the website and check them against the seeds again.

## Examples

These are the seed sets in [`examples/`](examples/) (arXiv metadata, CC0), run
with the default models (`science`, `general`, `scholar`):

| seeds | query | seeds matched |
|---|---|---|
| LLMs for review screening (30) | `("systematic reviews" OR "systematic review" OR SRs) AND (LLMs OR LLM OR "large language models" OR "large language model") AND (screening)` | 26/30 |
| Microplastics (30) | `(microplastics OR microplastic) AND (water OR waters OR "marine environment" OR "marine environments" OR aquatic OR seawater OR lakes)` | 25/30 |
| Physics-informed NNs (30) | `("neural networks" OR "neural network" OR PINNs OR PINN OR "physics-informed learning") AND ("navier-stokes" OR NSE) AND (dynamics OR dynamic OR CFD OR "complex fluid flow" OR "complex fluid flows" OR "dynamical systems" OR "dynamical system" OR "fluid mechanics")` | 24/30 |
| GNNs for molecules (200) | `("graph neural networks" OR GNNs OR "graph neural network" OR GNN) AND (molecules OR molecule OR "molecular property prediction" OR MPP OR … OR "molecular graph" OR … OR "molecular design")` | 179/200 |

Without models (`--models none`), co-occurrence alone lets generic words into
the blocks. For the microplastics seeds it gives
`(microplastics OR microplastic OR … OR coastal) AND (water OR waters OR technology OR technologies OR micro OR optical OR "object detection" OR numerical)`.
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
- Seed sets that span many topics, such as the reference list of a broad
  review, can still yield a single broad block (`(legal OR "court system" OR ILK)`),
  because combinations must keep `target_recall` of the seeds unless another
  orthogonal block stays within budget. Check the number of hits in your
  database, and lower `target_recall` or edit the blocks if it is too large
  (see the search benchmark under [Embedding models](#embedding-models)).
- The tool is built for English-language titles and abstracts.

## Development

```
bib2boolsearch.py        Python reference implementation + CLI
rust/                    Rust implementation (library, native CLI, WebAssembly API)
index.html, assets/      static website (assets/worker.js runs the WebAssembly in a Web Worker)
pkg/                     WebAssembly build served by the website (scripts/build-web.sh)
examples/                example seed sets
models/scholar/          the `scholar` embedding model (tokenizer.json + model.safetensors)
scripts/                 build script and generators of the Rust word lists / Unicode tables
scripts/scholar/         how `scholar` was built (corpus, vocabulary, token learning)
scripts/eval/            synonym and search benchmarks of the embedding models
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
  Python ↔ Rust parity tests. The parity tests always run with `scholar`, and
  with the other models when they are in the cache or in `B2B_MODEL_DIRS`.
- `cargo test --release` runs the Rust tests against `tests/expected/`.
- `node tests/web_e2e.mjs` runs the website in headless Chromium and compares
  its downloads with the CLI output. It needs Playwright. Add `--with-models`
  to use the default models, and `--models-dir ~/.cache/bib2boolsearch` to
  answer the Hugging Face downloads from local files.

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
