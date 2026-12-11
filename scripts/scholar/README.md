# Building the `scholar` model

`scholar` is the static embedding model in [`models/scholar/`](../../models/scholar/).
It was trained for bib2boolsearch so that the term embeddings cover every field:
the social sciences, humanities, law, economics, psychology and complex-systems
research as well as the sciences and medicine. These scripts rebuild it. They need
Python with `torch`, `transformers`, `tokenizers`, `safetensors` and `numpy`; a CPU
is enough (about three hours on 4 cores, most of it in `featurize.py`).

```bash
python fetch_corpus.py work/                       # ~195,000 OpenAlex abstracts, all 252 subfields
python -c "from transformers import AutoTokenizer as T; T.from_pretrained('BAAI/bge-base-en-v1.5').backend_tokenizer.save('work/teacher-tokenizer.json')"
python build_vocab.py work/teacher-tokenizer.json work/corpus.jsonl 50000 work/vocab.json
python extract_texts.py work/corpus.jsonl work/texts.json work/thesauri/groups.json ../eval/complexity_groups.json
python init_tokens.py BAAI/bge-base-en-v1.5 work/vocab.json work/init
python featurize.py BAAI/bge-base-en-v1.5 work/texts.json work/feats
python train_static.py work/init work/texts.json work/feats work/scholar
```

`work/thesauri/groups.json` comes from `python ../eval/fetch_thesauri.py work/thesauri`.
It is used only to leave the benchmark's labels out of the training phrases, so
the benchmark measures phrases the model has not been trained on.

What each step does:

1. **Corpus** (`fetch_corpus.py`). A stratified random sample of OpenAlex (CC0):
   500 English abstracts from each of the 252 subfields of all 26 fields, 1,000
   more from each subfield of the social sciences, arts and humanities,
   psychology, economics, business and decision sciences, and 1,000 from each of
   26 topics on complex systems (agent-based models, networks, opinion dynamics,
   critical transitions, social-ecological systems, cultural evolution, …).
2. **Vocabulary** (`build_vocab.py`). BERT's WordPiece vocabulary splits many
   field-specific words into pieces that carry no meaning: `hegemony` becomes
   `he ##ge ##mony`, `epistemology` becomes `ep ##iste ##mology`, `tort` becomes
   `tor ##t`. The 49,921 words of three or more letters that occur in at least 5
   abstracts and are not in the vocabulary are appended as whole-word tokens. The
   first 30,522 entries stay BERT's vocabulary (`base_vocab` in the registry),
   which bib2boolsearch uses to decide whether a word is rare in general English.
3. **Training texts** (`extract_texts.py`). The 547,793 recurring 1–4-word
   phrases between stopwords, the same kind of strings the pipeline embeds as
   candidate terms, and 200,000 sentences.
4. **Teacher** (`init_tokens.py`, `featurize.py`).
   [BAAI/bge-base-en-v1.5](https://huggingface.co/BAAI/bge-base-en-v1.5) (MIT)
   embeds every phrase and sentence and every token on its own ([CLS] pooling).
5. **Token learning** (`train_static.py`). bib2boolsearch embeds a term as the
   normalised sum of its token vectors, so that function is trained directly.
   Token vectors and per-token weights are fitted so that the sum for each
   phrase matches the teacher's embedding of the phrase (cosine loss in the
   teacher's 256-dimensional PCA space). This is phrase-level token learning in
   the spirit of Model2Vec's Tokenlearn, but it starts from the teacher's
   embeddings of the tokens.

The resulting model has the same format as the Model2Vec models: a plain
WordPiece `tokenizer.json` and a float16 `embeddings` matrix (80,443 × 256) in
`model.safetensors`.

## Benchmarks

[`scripts/eval/`](../eval/) has the two benchmarks reported in the main README:

```bash
python ../eval/fetch_thesauri.py work/thesauri
python ../eval/thesaurus_benchmark.py work/thesauri/groups.json science biomed general scholar
python ../eval/search_benchmark.py fetch work/search
python ../eval/search_benchmark.py run work/search current=science,biomed,general scholar=scholar --openalex
```
