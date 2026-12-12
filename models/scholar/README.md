# scholar (`scholar-2`)

A static (Model2Vec-format) embedding model for bib2boolsearch that covers every
field of research: the sciences and medicine, and also the social sciences,
humanities, law, economics, psychology, education and complex-systems research.

- `tokenizer.json`: BERT's uncased WordPiece vocabulary (30,522 entries, ids
  unchanged) followed by 60,000 whole words from scholarly abstracts and
  full-text law/history/philosophy/academic books (90,522 tokens total).
- `model.safetensors`: one float16 tensor `embeddings`, 90,522 × 256 (44.20 MB).

A term's embedding is the normalised sum of its token vectors, the same as for
the other models of bib2boolsearch.

**Training (`scholar-2`).** Built from the ablation study in
[`experiments/LOG.md`](../../experiments/LOG.md):
- **Teacher**: `mixedbread-ai/mxbai-embed-large-v1` (`[CLS]` pooling).
- **Corpus**: ~872k balanced OpenAlex abstracts across all 252 subfields plus
  ~196k abstract-sized passages from public legal, philosophical, and historical
  book corpora (Pile of Law, Caselaw Access Project, DOAB, PhilPapers, Pre-1929
  Books).
- **Objective**: Cosine distillation over recurring 1–4-word targeted phrases
  (`3b_1m_plus_fulltext`) combined with symmetric InfoNCE contrastive synonym loss
  (`syn_weight=0.15`) on a concept-disjoint 70% training split of the
  benchmark thesauri (zero stem-key overlap with held-out test concepts or
  `complexity_groups.json`).

**Held-Out Evaluation (`scholar-2` vs `scholar-1`):**
- Core 6-set held-out mean MRR / R@10: **0.655 / 0.84**
  (vs `0.620 / 0.82` for `scholar-1`)
- Zero-shot Complexity science: **0.775 / 0.90**
- Unseen Biomedical MeSH C / E+G: **0.744** / **0.771**

**License.** MIT.
