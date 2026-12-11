# scholar

A static (Model2Vec-format) embedding model for bib2boolsearch that covers every
field of research: the sciences and medicine, and also the social sciences,
humanities, law, economics, psychology, education and complex-systems research.

- `tokenizer.json`: BERT's uncased WordPiece vocabulary (30,522 entries, ids
  unchanged) followed by 49,921 whole words from scholarly abstracts that BERT
  splits into meaningless pieces (`hegemony`, `epistemology`, `tort`,
  `homeostasis`, `stigmergy`, `autopoiesis`, `gentrification`, …): 80,443 tokens.
- `model.safetensors`: one float16 tensor `embeddings`, 80,443 × 256.

A term's embedding is the normalised sum of its token vectors, the same as for
the other models of bib2boolsearch.

**Training.** The teacher is
[BAAI/bge-base-en-v1.5](https://huggingface.co/BAAI/bge-base-en-v1.5) (MIT). The
corpus is a stratified sample of about 195,000 English abstracts from
[OpenAlex](https://openalex.org) (CC0) covering all 252 subfields, with extra
samples from the social sciences and humanities and from 26 complex-systems
topics. Token vectors and weights were fitted so that the sum of a phrase's
token vectors matches the teacher's embedding of the phrase. The phrases were
547,793 recurring 1–4-word phrases of the corpus. Labels of the benchmark
thesauri were left out of the training data.
[`scripts/scholar/`](../../scripts/scholar/) rebuilds the model and documents
each step.

**Evaluation.** See the *Embedding models* section of the
[README](../../README.md#embedding-models).

**License.** MIT.
