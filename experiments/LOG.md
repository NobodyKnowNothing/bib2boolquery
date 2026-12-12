# `scholar` Improvement Experiment Log

Branch: `scholar-experiments`

## Hardware & Environment
- GPU VM: Google Colab NVIDIA L4 (23.66 GB VRAM), 12 vCPU (Intel Xeon @ 2.20 GHz), 52 GiB RAM, Python 3.13, PyTorch 2.14.1+cu130.
- Honest Thesaurus Split (`scripts/eval/split_thesauri.py`, seed=42, 70% train / 30% test): Union-Find over S-stemmed label keys across all 5 thesauri so zero stem keys overlap between train and test, and any component touching `complexity_groups.json` is forced into test (100% zero-shot).

### Split Statistics
| Thesaurus | Candidates | Train Concepts (syn) | Test Concepts (syn) |
|---|---:|---:|---:|
| STW (economics) | 13763 | 4750 (2422) | 2022 (1039) |
| ELSST (social sciences) | 6254 | 2500 (1094) | 1001 (412) |
| UNESCO (culture, history, education, social and human sciences) | 7451 | 3253 (1254) | 1343 (493) |
| EuroVoc (law, politics, EU policy) | 17298 | 5311 (2983) | 2204 (1232) |
| MeSH F/I/K (psychology, social phenomena, humanities) | 5945 | 1454 (910) | 610 (380) |

## Step 0 — Baseline Benchmarks

### Full Thesauri + Biomed (`00_baseline_full.json`)
downloading https://huggingface.co/minishlab/potion-science-8M/resolve/b186d1c45c8205d552a00f7a0979896ca2dc9e87/tokenizer.json
downloading https://huggingface.co/minishlab/potion-science-8M/resolve/b186d1c45c8205d552a00f7a0979896ca2dc9e87/model.safetensors
downloading https://huggingface.co/NeuML/pubmedbert-base-embeddings-8M/resolve/b6a0de4964b05d69fea61532cd6ae1241a3ee9fd/tokenizer.json
downloading https://huggingface.co/NeuML/pubmedbert-base-embeddings-8M/resolve/b6a0de4964b05d69fea61532cd6ae1241a3ee9fd/model.safetensors
downloading https://huggingface.co/minishlab/potion-base-8M/resolve/bf8b056651a2c21b8d2565580b8569da283cab23/tokenizer.json
downloading https://huggingface.co/minishlab/potion-base-8M/resolve/bf8b056651a2c21b8d2565580b8569da283cab23/model.safetensors
STW (economics): 13763 labels, 2500 queries
ELSST (social sciences): 6254 labels, 2500 queries
UNESCO (culture, history, education, social and human sciences): 7451 labels, 2500 queries
EuroVoc (law, politics, EU policy): 17298 labels, 2500 queries
MeSH F/I/K (psychology, social phenomena, humanities): 5945 labels, 2500 queries
Complexity science (hand-made OR-sets): 172 labels, 170 queries
MeSH C (diseases): 17276 labels, 2500 queries
MeSH E+G (techniques, processes): 15072 labels, 2500 queries
MRR / recall@10

| model | STW | ELSST | UNESCO | EuroVoc | MeSH F/I/K | Complexity science | MeSH C | MeSH E+G | core mean (6) |
|---|---|---|---|---|---|---|---|---|---|
| science | 0.480 / 0.70 | 0.533 / 0.77 | 0.467 / 0.72 | 0.507 / 0.70 | 0.675 / 0.82 | 0.739 / 0.88 | 0.685 / 0.82 | 0.683 / 0.83 | 0.567 / 0.77 |
| biomed | 0.369 / 0.56 | 0.429 / 0.67 | 0.363 / 0.59 | 0.430 / 0.62 | 0.628 / 0.79 | 0.723 / 0.85 | 0.701 / 0.82 | 0.700 / 0.85 | 0.490 / 0.68 |
| general | 0.493 / 0.71 | 0.527 / 0.77 | 0.469 / 0.73 | 0.519 / 0.72 | 0.677 / 0.82 | 0.720 / 0.85 | 0.678 / 0.81 | 0.676 / 0.82 | 0.567 / 0.77 |
| scholar | 0.547 / 0.77 | 0.592 / 0.83 | 0.543 / 0.82 | 0.567 / 0.76 | 0.732 / 0.86 | 0.770 / 0.89 | 0.733 / 0.85 | 0.764 / 0.89 | 0.625 / 0.82 |
| science+general+scholar | 0.512 / 0.74 | 0.556 / 0.81 | 0.494 / 0.77 | 0.534 / 0.74 | 0.695 / 0.85 | 0.734 / 0.88 | 0.703 / 0.84 | 0.708 / 0.86 | 0.588 / 0.80 |

### Held-Out Test Split (30% unseen concepts + 100% unseen Complexity + Biomed, `00_baseline_split.json`)
STW (economics): 13763 labels, 2500 queries
ELSST (social sciences): 6254 labels, 1157 queries
UNESCO (culture, history, education, social and human sciences): 7451 labels, 1298 queries
EuroVoc (law, politics, EU policy): 17298 labels, 2500 queries
MeSH F/I/K (psychology, social phenomena, humanities): 5945 labels, 1523 queries
Complexity science (hand-made OR-sets): 172 labels, 170 queries
MeSH C (diseases): 17276 labels, 2500 queries
MeSH E+G (techniques, processes): 15072 labels, 2500 queries
MRR / recall@10

| model | STW | ELSST | UNESCO | EuroVoc | MeSH F/I/K | Complexity science | MeSH C | MeSH E+G | core mean (6) |
|---|---|---|---|---|---|---|---|---|---|
| science | 0.489 / 0.70 | 0.537 / 0.77 | 0.460 / 0.72 | 0.523 / 0.71 | 0.661 / 0.81 | 0.739 / 0.88 | 0.685 / 0.82 | 0.683 / 0.83 | 0.568 / 0.77 |
| biomed | 0.378 / 0.57 | 0.456 / 0.70 | 0.363 / 0.60 | 0.436 / 0.61 | 0.600 / 0.78 | 0.723 / 0.85 | 0.701 / 0.82 | 0.700 / 0.85 | 0.493 / 0.68 |
| general | 0.499 / 0.71 | 0.526 / 0.77 | 0.455 / 0.72 | 0.533 / 0.72 | 0.663 / 0.81 | 0.720 / 0.85 | 0.678 / 0.81 | 0.676 / 0.82 | 0.566 / 0.76 |
| scholar | 0.551 / 0.76 | 0.600 / 0.84 | 0.518 / 0.79 | 0.572 / 0.77 | 0.707 / 0.85 | 0.770 / 0.89 | 0.733 / 0.85 | 0.764 / 0.89 | 0.620 / 0.82 |
| science+general+scholar | 0.518 / 0.74 | 0.565 / 0.81 | 0.489 / 0.75 | 0.547 / 0.75 | 0.682 / 0.84 | 0.734 / 0.88 | 0.703 / 0.84 | 0.708 / 0.86 | 0.589 / 0.80 |

### 24-Review End-to-End Search Benchmark (`00_baseline_search.json`, offline)
prev | sociology: social capital and community resilience | seeds 0.82 held 0.77 hits None | (community OR communities OR collective)
prev | politics: affective polarization | seeds 0.68 held 0.77 hits None | (partisan OR partisans OR polarization OR partisanship OR nonpolitical)
prev | politics: causes of populism | seeds 0.81 held 0.66 hits None | (political OR politics OR "party competition" OR "right parties" OR "right party")
prev | economics: microfinance institutions | seeds 0.93 held 0.87 hits None | (microfinance OR MFIs OR MFI)
prev | economics: minimum wage and inequality | seeds 0.81 held 0.48 hits None | (wage OR wages OR NMW) AND (employment OR workers OR employees OR job OR jobs)
prev | law: legal consciousness | seeds 0.87 held 0.75 hits None | (legal OR ILK)
prev | law: restorative justice | seeds 0.75 held 0.58 hits None | (restorative OR "justice system" OR "justice systems")
prev | psychology: loneliness interventions | seeds 0.75 held 0.79 hits None | (loneliness OR lonely)
prev | psychology: mindsets | seeds 0.67 held 0.35 hits None | (high OR greater OR large OR extremely OR "school performance")
prev | anthropology: digital ethnography | seeds 0.68 held 0.69 hits None | (technologies OR technology OR computer OR computers OR digital OR text OR technological OR technical OR "instant messag
prev | anthropology: indigenous knowledge and adaptation | seeds 0.65 held 0.76 hits None | ("climate change" OR "climate risks" OR "local adaptation")
prev | history: historiography of human rights | seeds 0.65 held 0.69 hits None | (rights OR right)
prev | history: social memory studies | seeds 0.77 held 0.81 hits None | (history OR historical OR past OR pasts)
prev | urban studies: gentrification and inequality | seeds 0.74 held 0.59 hits None | (gentrification)
prev | urban studies: green gentrification | seeds 0.83 held 0.60 hits None | (gentrification OR greening OR gentrifying)
prev | gender studies: intersectionality | seeds 0.68 held 0.94 hits None | (intersectionality OR intersectional OR intersections OR intersection)
prev | education: flipped classroom | seeds 0.75 held 0.61 hits None | (effectiveness OR interventions OR intervention OR strategies OR strategy OR "flipped classroom approach" OR implementat
prev | complexity: opinion dynamics | seeds 0.55 held 0.38 hits None | (market OR markets OR financial OR ising OR investor OR investors)
prev | complexity: critical transitions | seeds 0.72 held 0.28 hits None | (ecological OR biodiversity OR biological OR vegetation)
prev | complexity: resilience indicators | seeds 0.79 held 0.78 hits None | (ecosystems OR ecosystem OR ecological OR environmental OR "climate models" OR ecology)
prev | complexity: social-ecological systems | seeds 0.70 held 0.74 hits None | (social OR "ecosystem services" OR people OR society OR societies)
prev | complexity: cumulative cultural evolution | seeds 0.79 held 0.77 hits None | (cultural OR culture OR cultures)
prev | complexity: agent-based computational sociology | seeds 0.85 held 0.56 hits None | (simulation OR simulations OR computer OR computers OR dynamical)
prev | complexity: systems thinking in public health | seeds 0.68 held 0.55 hits None | (complex OR complexity OR systematic OR "systems science")
default | sociology: social capital and community resilience | seeds 0.82 held 0.77 hits None | (community OR communities OR collective)
default | politics: affective polarization | seeds 0.68 held 0.74 hits None | (partisan OR partisans OR polarization OR partisanship)
default | politics: causes of populism | seeds 0.81 held 0.66 hits None | (political OR politics OR "party competition" OR "right parties" OR "right party")
default | economics: microfinance institutions | seeds 0.85 held 0.70 hits None | (microfinance OR MFIs OR MFI) AND (financial OR loan OR loans OR lending OR financing OR funding OR finance)
default | economics: minimum wage and inequality | seeds 0.81 held 0.48 hits None | ("minimum wage" OR "minimum wages" OR NMW OR "low-wage") AND (employment OR workers OR employees OR job OR jobs)
default | law: legal consciousness | seeds 0.89 held 0.82 hits None | (legal OR law OR laws OR "court system" OR ILK)
default | law: restorative justice | seeds 0.79 held 0.67 hits None | (restorative OR "justice system" OR "justice systems" OR restitution)
default | psychology: loneliness interventions | seeds 0.75 held 0.79 hits None | (loneliness OR lonely)
default | psychology: mindsets | seeds 0.73 held 0.35 hits None | (high OR greater OR large OR stronger OR extremely OR "school performance")
default | anthropology: digital ethnography | seeds 0.77 held 0.67 hits None | (social OR community OR communities OR public OR publics OR society OR societies OR facebook)
default | anthropology: indigenous knowledge and adaptation | seeds 0.65 held 0.76 hits None | ("climate change" OR "climate risks" OR "local adaptation")
default | history: historiography of human rights | seeds 0.75 held 0.77 hits None | (rights OR right OR freedom OR freedoms OR humanities OR humanity)
default | history: social memory studies | seeds 0.91 held 0.93 hits None | (memory OR memories OR history OR historical OR past OR pasts)
default | urban studies: gentrification and inequality | seeds 0.74 held 0.59 hits None | (gentrification)
default | urban studies: green gentrification | seeds 0.75 held 0.52 hits None | (gentrification OR gentrifying)
default | gender studies: intersectionality | seeds 0.68 held 0.94 hits None | (intersectionality OR intersectional)
default | education: flipped classroom | seeds 0.70 held 0.39 hits None | (difference OR differences OR standard OR standards OR mean OR means OR "effect sizes" OR "effect size" OR "random-effec
default | complexity: opinion dynamics | seeds 0.55 held 0.38 hits None | (market OR markets OR financial OR ising OR investor OR investors)
default | complexity: critical transitions | seeds 0.67 held 0.39 hits None | (empirical OR theory OR "growth rate" OR "growth rates" OR "large-scale" OR likelihood OR measuring OR statistical)
default | complexity: resilience indicators | seeds 0.76 held 0.76 hits None | (transitions OR transition OR "regime shifts" OR "regime shift" OR abrupt OR changing)
default | complexity: social-ecological systems | seeds 0.80 held 0.78 hits None | (social OR individual OR individuals OR "ecosystem services" OR people OR society OR societies OR community OR communiti
default | complexity: cumulative cultural evolution | seeds 0.95 held 0.80 hits None | (evolution OR "cumulative culture" OR adaptation OR evolutionary OR "cultural traits" OR "cultural variants" OR darwin O
default | complexity: agent-based computational sociology | seeds 0.85 held 0.61 hits None | (social OR individuals OR individual OR society OR societies OR sociological) AND (simulation OR simulations OR dynamic 
default | complexity: systems thinking in public health | seeds 0.77 held 0.64 hits None | (intervention OR interventions OR "public health" OR efforts OR initiatives OR initiative OR treatment OR engage OR faci
scholar | sociology: social capital and community resilience | seeds 0.89 held 0.80 hits None | (community OR communities OR "social capital" OR collective)
scholar | politics: affective polarization | seeds 0.68 held 0.74 hits None | (partisan OR partisans OR polarization OR partisanship)
scholar | politics: causes of populism | seeds 0.78 held 0.52 hits None | (political OR politics OR "party competition")
scholar | economics: microfinance institutions | seeds 0.97 held 0.88 hits None | (microfinance OR MFIs OR MFI OR india OR "financial institutions" OR "financial institution")
scholar | economics: minimum wage and inequality | seeds 0.88 held 0.59 hits None | ("minimum wage" OR "minimum wages" OR NMW) AND (inequality OR distribution OR distributions OR "hourly wages" OR "hourly
scholar | law: legal consciousness | seeds 0.87 held 0.75 hits None | (legal OR ILK)
scholar | law: restorative justice | seeds 0.67 held 0.58 hits None | (restorative OR restoration)
scholar | psychology: loneliness interventions | seeds 0.77 held 0.74 hits None | (loneliness OR scale OR scales)
scholar | psychology: mindsets | seeds 0.60 held 0.24 hits None | (high OR greater OR stronger OR extremely)
scholar | anthropology: digital ethnography | seeds 0.70 held 0.69 hits None | (technologies OR technology OR communication OR communications OR power OR "social networking" OR technological OR mobil
scholar | anthropology: indigenous knowledge and adaptation | seeds 0.65 held 0.76 hits None | ("climate change" OR "climate risks" OR "local adaptation")
scholar | history: historiography of human rights | seeds 0.65 held 0.38 hits None | (world OR countries OR global OR "evolution of international human")
scholar | history: social memory studies | seeds 0.77 held 0.81 hits None | (history OR historical OR past OR pasts)
scholar | urban studies: gentrification and inequality | seeds 0.74 held 0.59 hits None | (gentrification)
scholar | urban studies: green gentrification | seeds 0.75 held 0.52 hits None | (gentrification OR gentrifying)
scholar | gender studies: intersectionality | seeds 0.68 held 0.94 hits None | (intersectionality OR intersectional OR theoretical OR feminism)
scholar | education: flipped classroom | seeds 0.65 held 0.30 hits None | (difference OR differences OR standard OR standards OR "effect sizes" OR "effect size")
scholar | complexity: opinion dynamics | seeds 0.55 held 0.74 hits None | (opinion OR opinions OR dynamics OR DYNAMIC)
scholar | complexity: critical transitions | seeds 0.67 held 0.33 hits None | (ecological OR biological OR trophic OR "mutualistic networks")
scholar | complexity: resilience indicators | seeds 0.68 held 0.72 hits None | (transitions OR transition OR "regime shifts" OR "regime shift" OR slowing)
scholar | complexity: social-ecological systems | seeds 0.61 held 0.71 hits None | (social OR "complex adaptive" OR relationship OR relationships)
scholar | complexity: cumulative cultural evolution | seeds 0.89 held 0.80 hits None | (evolution OR "cumulative culture" OR adaptation OR evolutionary OR "cultural traits" OR genetic)
scholar | complexity: agent-based computational sociology | seeds 0.85 held 0.56 hits None | (simulation OR simulations OR computer OR computers OR dynamical)
scholar | complexity: systems thinking in public health | seeds 0.65 held 0.67 hits None | (health OR healthcare)
| configuration | seed recall | held-out recall | OpenAlex held-out recall | median OpenAlex hits | single-block queries |
|---|---|---|---|---|---|
| prev | 0.75 | 0.66 | nan | nan | 23/24 |
| default | 0.77 | 0.66 | nan | nan | 21/24 |
| scholar | 0.73 | 0.64 | nan | nan | 23/24 |

Baseline check: `scholar` full core mean (6) MRR = 0.625, held-out split core mean (6) MRR = 0.620.

## Step 1 — More and Better-Targeted Training Phrases
- Source: `hilbium/openalex-works` (`150` shards scanned, JATS/HTML stripped).
- `corpus_195k`: `203307` abstracts; `corpus_1m`: `871945` abstracts.
- Phrase sets (phrases-only, thesaurus & complexity labels excluded): `1a_repro_548k` = `548000` phrases (`df_multi>=3`); `1b_more` = `813897` phrases (`df_multi>=2`, `--clean-modifiers`, `--boost-vocab`).

### Full Thesauri + Biomed (`01_more_phrases_full.json`)
STW (economics): 13763 labels, 2500 queries
ELSST (social sciences): 6254 labels, 2500 queries
UNESCO (culture, history, education, social and human sciences): 7451 labels, 2500 queries
EuroVoc (law, politics, EU policy): 17298 labels, 2500 queries
MeSH F/I/K (psychology, social phenomena, humanities): 5945 labels, 2500 queries
Complexity science (hand-made OR-sets): 172 labels, 170 queries
MeSH C (diseases): 17276 labels, 2500 queries
MeSH E+G (techniques, processes): 15072 labels, 2500 queries
MRR / recall@10

| model | STW | ELSST | UNESCO | EuroVoc | MeSH F/I/K | Complexity science | MeSH C | MeSH E+G | core mean (6) |
|---|---|---|---|---|---|---|---|---|---|
| scholar | 0.547 / 0.77 | 0.592 / 0.83 | 0.543 / 0.82 | 0.567 / 0.76 | 0.732 / 0.86 | 0.770 / 0.89 | 0.733 / 0.85 | 0.764 / 0.89 | 0.625 / 0.82 |
| 1a_repro_548k | 0.546 / 0.77 | 0.595 / 0.84 | 0.545 / 0.82 | 0.571 / 0.76 | 0.731 / 0.87 | 0.760 / 0.89 | 0.735 / 0.84 | 0.763 / 0.89 | 0.625 / 0.82 |
| 1b_more_4ep | 0.548 / 0.77 | 0.600 / 0.84 | 0.550 / 0.82 | 0.576 / 0.76 | 0.730 / 0.87 | 0.771 / 0.89 | 0.737 / 0.85 | 0.768 / 0.89 | 0.629 / 0.83 |
| 1c_more_6ep | 0.548 / 0.78 | 0.600 / 0.84 | 0.550 / 0.82 | 0.576 / 0.77 | 0.728 / 0.87 | 0.770 / 0.89 | 0.734 / 0.85 | 0.766 / 0.89 | 0.629 / 0.83 |

### Held-Out Test Split (`01_more_phrases_split.json`)
STW (economics): 13763 labels, 2500 queries
ELSST (social sciences): 6254 labels, 1157 queries
UNESCO (culture, history, education, social and human sciences): 7451 labels, 1298 queries
EuroVoc (law, politics, EU policy): 17298 labels, 2500 queries
MeSH F/I/K (psychology, social phenomena, humanities): 5945 labels, 1523 queries
Complexity science (hand-made OR-sets): 172 labels, 170 queries
MeSH C (diseases): 17276 labels, 2500 queries
MeSH E+G (techniques, processes): 15072 labels, 2500 queries
MRR / recall@10

| model | STW | ELSST | UNESCO | EuroVoc | MeSH F/I/K | Complexity science | MeSH C | MeSH E+G | core mean (6) |
|---|---|---|---|---|---|---|---|---|---|
| scholar | 0.551 / 0.76 | 0.600 / 0.84 | 0.518 / 0.79 | 0.572 / 0.77 | 0.707 / 0.85 | 0.770 / 0.89 | 0.733 / 0.85 | 0.764 / 0.89 | 0.620 / 0.82 |
| 1a_repro_548k | 0.548 / 0.76 | 0.603 / 0.85 | 0.520 / 0.79 | 0.571 / 0.77 | 0.706 / 0.86 | 0.760 / 0.89 | 0.735 / 0.84 | 0.763 / 0.89 | 0.618 / 0.82 |
| 1b_more_4ep | 0.553 / 0.76 | 0.612 / 0.85 | 0.529 / 0.79 | 0.577 / 0.77 | 0.709 / 0.86 | 0.771 / 0.89 | 0.737 / 0.85 | 0.768 / 0.89 | 0.625 / 0.82 |
| 1c_more_6ep | 0.554 / 0.76 | 0.613 / 0.85 | 0.528 / 0.79 | 0.576 / 0.77 | 0.708 / 0.85 | 0.770 / 0.89 | 0.734 / 0.85 | 0.766 / 0.89 | 0.625 / 0.82 |

### 24-Review End-to-End Search Benchmark (`01_more_phrases_search.json`)
scholar | sociology: social capital and community resilience | seeds 0.89 held 0.80 hits None | (community OR communities OR "social capital" OR collective)
scholar | politics: affective polarization | seeds 0.68 held 0.74 hits None | (partisan OR partisans OR polarization OR partisanship)
scholar | politics: causes of populism | seeds 0.78 held 0.52 hits None | (political OR politics OR "party competition")
scholar | economics: microfinance institutions | seeds 0.97 held 0.88 hits None | (microfinance OR MFIs OR MFI OR india OR "financial institutions" OR "financial institution")
scholar | economics: minimum wage and inequality | seeds 0.88 held 0.59 hits None | ("minimum wage" OR "minimum wages" OR NMW) AND (inequality OR distribution OR distributions OR "hourly wages" OR "hourly
scholar | law: legal consciousness | seeds 0.87 held 0.75 hits None | (legal OR ILK)
scholar | law: restorative justice | seeds 0.67 held 0.58 hits None | (restorative OR restoration)
scholar | psychology: loneliness interventions | seeds 0.77 held 0.74 hits None | (loneliness OR scale OR scales)
scholar | psychology: mindsets | seeds 0.60 held 0.24 hits None | (high OR greater OR stronger OR extremely)
scholar | anthropology: digital ethnography | seeds 0.70 held 0.69 hits None | (technologies OR technology OR communication OR communications OR power OR "social networking" OR technological OR mobil
scholar | anthropology: indigenous knowledge and adaptation | seeds 0.65 held 0.76 hits None | ("climate change" OR "climate risks" OR "local adaptation")
scholar | history: historiography of human rights | seeds 0.65 held 0.38 hits None | (world OR countries OR global OR "evolution of international human")
scholar | history: social memory studies | seeds 0.77 held 0.81 hits None | (history OR historical OR past OR pasts)
scholar | urban studies: gentrification and inequality | seeds 0.74 held 0.59 hits None | (gentrification)
scholar | urban studies: green gentrification | seeds 0.75 held 0.52 hits None | (gentrification OR gentrifying)
scholar | gender studies: intersectionality | seeds 0.68 held 0.94 hits None | (intersectionality OR intersectional OR theoretical OR feminism)
scholar | education: flipped classroom | seeds 0.65 held 0.30 hits None | (difference OR differences OR standard OR standards OR "effect sizes" OR "effect size")
scholar | complexity: opinion dynamics | seeds 0.55 held 0.74 hits None | (opinion OR opinions OR dynamics OR DYNAMIC)
scholar | complexity: critical transitions | seeds 0.67 held 0.33 hits None | (ecological OR biological OR trophic OR "mutualistic networks")
scholar | complexity: resilience indicators | seeds 0.68 held 0.72 hits None | (transitions OR transition OR "regime shifts" OR "regime shift" OR slowing)
scholar | complexity: social-ecological systems | seeds 0.61 held 0.71 hits None | (social OR "complex adaptive" OR relationship OR relationships)
scholar | complexity: cumulative cultural evolution | seeds 0.89 held 0.80 hits None | (evolution OR "cumulative culture" OR adaptation OR evolutionary OR "cultural traits" OR genetic)
scholar | complexity: agent-based computational sociology | seeds 0.85 held 0.56 hits None | (simulation OR simulations OR computer OR computers OR dynamical)
scholar | complexity: systems thinking in public health | seeds 0.65 held 0.67 hits None | (health OR healthcare)
1a_repro | sociology: social capital and community resilience | seeds 0.89 held 0.80 hits None | (community OR communities OR "social capital" OR collective)
1a_repro | politics: affective polarization | seeds 0.65 held 0.60 hits None | (partisan OR partisans OR partisanship)
1a_repro | politics: causes of populism | seeds 0.78 held 0.52 hits None | (political OR politics OR "party competition")
1a_repro | economics: microfinance institutions | seeds 0.97 held 0.88 hits None | (microfinance OR MFIs OR MFI OR india OR "financial institutions" OR "financial institution")
1a_repro | economics: minimum wage and inequality | seeds 0.81 held 0.56 hits None | ("minimum wage" OR "minimum wages" OR NMW) AND (inequality OR distribution OR distributions OR "hourly wages" OR "hourly
1a_repro | law: legal consciousness | seeds 0.87 held 0.75 hits None | (legal OR ILK)
1a_repro | law: restorative justice | seeds 0.75 held 0.62 hits None | (offenders OR offender OR victim OR victims OR VOM)
1a_repro | psychology: loneliness interventions | seeds 0.77 held 0.74 hits None | (loneliness OR scale OR scales)
1a_repro | psychology: mindsets | seeds 0.60 held 0.24 hits None | (high OR greater OR stronger OR extremely)
1a_repro | anthropology: digital ethnography | seeds 0.70 held 0.69 hits None | (technologies OR technology OR communication OR communications OR power OR "social networking" OR technological OR mobil
1a_repro | anthropology: indigenous knowledge and adaptation | seeds 0.65 held 0.76 hits None | ("climate change" OR "climate risks" OR "local adaptation")
1a_repro | history: historiography of human rights | seeds 0.65 held 0.38 hits None | (world OR countries OR global OR "evolution of international human")
1a_repro | history: social memory studies | seeds 0.82 held 0.89 hits None | (history OR past OR pasts OR "twentieth century" OR "twentieth centuries" OR late OR nineteenth OR last)
1a_repro | urban studies: gentrification and inequality | seeds 0.74 held 0.59 hits None | (gentrification)
1a_repro | urban studies: green gentrification | seeds 0.75 held 0.52 hits None | (gentrification OR gentrifying)
1a_repro | gender studies: intersectionality | seeds 0.68 held 0.94 hits None | (intersectionality OR intersectional OR theoretical OR feminism)
1a_repro | education: flipped classroom | seeds 0.65 held 0.30 hits None | (difference OR differences OR standard OR standards OR "effect sizes" OR "effect size")
1a_repro | complexity: opinion dynamics | seeds 0.55 held 0.74 hits None | (opinion OR opinions OR dynamics OR DYNAMIC)
1a_repro | complexity: critical transitions | seeds 0.56 held 0.89 hits None | (shifts OR shift OR resilience OR transitions OR transition OR perturbation OR perturbations)
1a_repro | complexity: resilience indicators | seeds 0.68 held 0.72 hits None | (transitions OR transition OR "regime shifts" OR "regime shift" OR slowing)
1a_repro | complexity: social-ecological systems | seeds 0.61 held 0.64 hits None | (social OR "complex adaptive")
1a_repro | complexity: cumulative cultural evolution | seeds 0.89 held 0.80 hits None | (evolution OR "cumulative culture" OR adaptation OR evolutionary OR "cultural traits" OR genetic)
1a_repro | complexity: agent-based computational sociology | seeds 0.85 held 0.56 hits None | (simulation OR simulations OR computer OR computers OR dynamical)
1a_repro | complexity: systems thinking in public health | seeds 0.65 held 0.67 hits None | (health OR healthcare)
1b_more_4ep | sociology: social capital and community resilience | seeds 0.89 held 0.80 hits None | (community OR communities OR "social capital" OR collective)
1b_more_4ep | politics: affective polarization | seeds 0.65 held 0.60 hits None | (partisan OR partisans OR partisanship)
1b_more_4ep | politics: causes of populism | seeds 0.78 held 0.52 hits None | (political OR politics OR "party competition")
1b_more_4ep | economics: microfinance institutions | seeds 0.97 held 0.88 hits None | (microfinance OR MFIs OR MFI OR india OR "financial institutions" OR "financial institution")
1b_more_4ep | economics: minimum wage and inequality | seeds 0.81 held 0.56 hits None | ("minimum wage" OR "minimum wages" OR NMW) AND (inequality OR distribution OR distributions OR "hourly wages" OR "hourly
1b_more_4ep | law: legal consciousness | seeds 0.87 held 0.75 hits None | (legal OR ILK)
1b_more_4ep | law: restorative justice | seeds 0.75 held 0.62 hits None | (offenders OR offender OR victim OR victims OR VOM)
1b_more_4ep | psychology: loneliness interventions | seeds 0.77 held 0.74 hits None | (loneliness OR scale OR scales)
1b_more_4ep | psychology: mindsets | seeds 0.60 held 0.24 hits None | (high OR greater OR stronger OR extremely)
1b_more_4ep | anthropology: digital ethnography | seeds 0.70 held 0.69 hits None | (technologies OR technology OR communication OR communications OR power OR "social networking" OR technological OR mobil
1b_more_4ep | anthropology: indigenous knowledge and adaptation | seeds 0.65 held 0.76 hits None | ("climate change" OR "climate risks" OR "local adaptation")
1b_more_4ep | history: historiography of human rights | seeds 0.65 held 0.38 hits None | (world OR countries OR global OR "evolution of international human")
1b_more_4ep | history: social memory studies | seeds 0.77 held 0.81 hits None | (history OR historical OR past OR pasts)
1b_more_4ep | urban studies: gentrification and inequality | seeds 0.74 held 0.59 hits None | (gentrification)
1b_more_4ep | urban studies: green gentrification | seeds 0.75 held 0.52 hits None | (gentrification OR gentrifying)
1b_more_4ep | gender studies: intersectionality | seeds 0.68 held 0.94 hits None | (intersectionality OR intersectional OR theoretical OR feminism)
1b_more_4ep | education: flipped classroom | seeds 0.65 held 0.30 hits None | (difference OR differences OR standard OR standards OR "effect sizes" OR "effect size")
1b_more_4ep | complexity: opinion dynamics | seeds 0.55 held 0.74 hits None | (opinion OR opinions OR dynamics OR DYNAMIC)
1b_more_4ep | complexity: critical transitions | seeds 0.67 held 0.33 hits None | (ecological OR biological OR trophic OR "mutualistic networks")
1b_more_4ep | complexity: resilience indicators | seeds 0.68 held 0.72 hits None | (transitions OR transition OR "regime shifts" OR "regime shift" OR slowing)
1b_more_4ep | complexity: social-ecological systems | seeds 0.61 held 0.64 hits None | (social OR "complex adaptive")
1b_more_4ep | complexity: cumulative cultural evolution | seeds 0.89 held 0.80 hits None | (evolution OR "cumulative culture" OR adaptation OR evolutionary OR "cultural traits" OR genetic)
1b_more_4ep | complexity: agent-based computational sociology | seeds 0.85 held 0.56 hits None | (simulation OR simulations OR computer OR computers OR dynamical)
1b_more_4ep | complexity: systems thinking in public health | seeds 0.65 held 0.67 hits None | (health OR healthcare)
1c_more_6ep | sociology: social capital and community resilience | seeds 0.89 held 0.80 hits None | (community OR communities OR "social capital" OR collective)
1c_more_6ep | politics: affective polarization | seeds 0.65 held 0.60 hits None | (partisan OR partisans OR partisanship)
1c_more_6ep | politics: causes of populism | seeds 0.78 held 0.52 hits None | (political OR politics OR "party competition")
1c_more_6ep | economics: microfinance institutions | seeds 0.97 held 0.88 hits None | (microfinance OR MFIs OR MFI OR india OR "financial institutions" OR "financial institution")
1c_more_6ep | economics: minimum wage and inequality | seeds 0.81 held 0.56 hits None | ("minimum wage" OR "minimum wages" OR NMW) AND (inequality OR distribution OR distributions OR "hourly wages" OR "hourly
1c_more_6ep | law: legal consciousness | seeds 0.87 held 0.75 hits None | (legal OR ILK)
1c_more_6ep | law: restorative justice | seeds 0.67 held 0.58 hits None | ("restorative justice" OR restoration)
1c_more_6ep | psychology: loneliness interventions | seeds 0.77 held 0.74 hits None | (loneliness OR scale OR scales)
1c_more_6ep | psychology: mindsets | seeds 0.60 held 0.24 hits None | (high OR greater OR stronger OR extremely)
1c_more_6ep | anthropology: digital ethnography | seeds 0.70 held 0.69 hits None | (technologies OR technology OR communication OR communications OR power OR "social networking" OR technological OR mobil
1c_more_6ep | anthropology: indigenous knowledge and adaptation | seeds 0.65 held 0.76 hits None | ("climate change" OR "climate risks" OR "local adaptation")
1c_more_6ep | history: historiography of human rights | seeds 0.65 held 0.38 hits None | (world OR countries OR global OR "evolution of international human")
1c_more_6ep | history: social memory studies | seeds 0.77 held 0.81 hits None | (history OR historical OR past OR pasts)
1c_more_6ep | urban studies: gentrification and inequality | seeds 0.74 held 0.59 hits None | (gentrification)
1c_more_6ep | urban studies: green gentrification | seeds 0.75 held 0.52 hits None | (gentrification OR gentrifying)
1c_more_6ep | gender studies: intersectionality | seeds 0.68 held 0.94 hits None | (intersectionality OR intersectional OR theoretical OR feminism)
1c_more_6ep | education: flipped classroom | seeds 0.65 held 0.30 hits None | (difference OR differences OR standard OR standards OR "effect sizes" OR "effect size")
1c_more_6ep | complexity: opinion dynamics | seeds 0.55 held 0.74 hits None | (opinion OR opinions OR dynamics OR DYNAMIC)
1c_more_6ep | complexity: critical transitions | seeds 0.67 held 0.33 hits None | (ecological OR biological OR trophic OR "mutualistic networks")
1c_more_6ep | complexity: resilience indicators | seeds 0.68 held 0.72 hits None | (transitions OR transition OR "regime shifts" OR "regime shift" OR slowing)
1c_more_6ep | complexity: social-ecological systems | seeds 0.61 held 0.64 hits None | (social OR "complex adaptive")
1c_more_6ep | complexity: cumulative cultural evolution | seeds 0.89 held 0.80 hits None | (evolution OR "cumulative culture" OR adaptation OR evolutionary OR "cultural traits" OR genetic)
1c_more_6ep | complexity: agent-based computational sociology | seeds 0.85 held 0.56 hits None | (simulation OR simulations OR computer OR computers OR dynamical)
1c_more_6ep | complexity: systems thinking in public health | seeds 0.65 held 0.67 hits None | (health OR healthcare)
default_1b | sociology: social capital and community resilience | seeds 0.82 held 0.77 hits None | (community OR communities OR collective)
default_1b | politics: affective polarization | seeds 0.68 held 0.74 hits None | (partisan OR partisans OR polarization OR partisanship)
default_1b | politics: causes of populism | seeds 0.81 held 0.66 hits None | (political OR politics OR "party competition" OR "right parties" OR "right party")
default_1b | economics: microfinance institutions | seeds 0.85 held 0.70 hits None | (microfinance OR MFIs OR MFI) AND (financial OR loan OR loans OR lending OR financing OR funding OR finance)
default_1b | economics: minimum wage and inequality | seeds 0.81 held 0.48 hits None | ("minimum wage" OR "minimum wages" OR NMW OR "low-wage") AND (employment OR workers OR employees OR job OR jobs)
default_1b | law: legal consciousness | seeds 0.89 held 0.82 hits None | (legal OR law OR laws OR "court system" OR ILK)
default_1b | law: restorative justice | seeds 0.79 held 0.67 hits None | (restorative OR "justice system" OR "justice systems" OR restitution)
default_1b | psychology: loneliness interventions | seeds 0.75 held 0.79 hits None | (loneliness OR lonely)
default_1b | psychology: mindsets | seeds 0.73 held 0.35 hits None | (high OR greater OR large OR stronger OR extremely OR "school performance")
default_1b | anthropology: digital ethnography | seeds 0.77 held 0.67 hits None | (social OR community OR communities OR public OR publics OR society OR societies OR facebook)
default_1b | anthropology: indigenous knowledge and adaptation | seeds 0.65 held 0.76 hits None | ("climate change" OR "climate risks" OR "local adaptation")
default_1b | history: historiography of human rights | seeds 0.75 held 0.77 hits None | (rights OR right OR freedom OR freedoms OR humanities OR humanity)
default_1b | history: social memory studies | seeds 0.91 held 0.93 hits None | (memory OR memories OR history OR historical OR past OR pasts)
default_1b | urban studies: gentrification and inequality | seeds 0.74 held 0.59 hits None | (gentrification OR gentrifiers)
default_1b | urban studies: green gentrification | seeds 0.75 held 0.52 hits None | (gentrification OR gentrifying)
default_1b | gender studies: intersectionality | seeds 0.68 held 0.94 hits None | (intersectionality OR intersectional)
default_1b | education: flipped classroom | seeds 0.70 held 0.39 hits None | (difference OR differences OR standard OR standards OR mean OR means OR "effect sizes" OR "effect size" OR "random-effec
default_1b | complexity: opinion dynamics | seeds 0.55 held 0.38 hits None | (market OR markets OR financial OR ising OR investor OR investors)
default_1b | complexity: critical transitions | seeds 0.72 held 0.28 hits None | (ecological OR biodiversity OR biological OR vegetation)
default_1b | complexity: resilience indicators | seeds 0.76 held 0.76 hits None | (transitions OR transition OR "regime shifts" OR "regime shift" OR abrupt OR changing)
default_1b | complexity: social-ecological systems | seeds 0.80 held 0.78 hits None | (social OR individual OR individuals OR "ecosystem services" OR people OR society OR societies OR community OR communiti
default_1b | complexity: cumulative cultural evolution | seeds 0.95 held 0.80 hits None | (evolution OR "cumulative culture" OR adaptation OR evolutionary OR "cultural traits" OR "cultural variants" OR darwin O
default_1b | complexity: agent-based computational sociology | seeds 0.85 held 0.61 hits None | (social OR individuals OR individual OR society OR societies OR sociological) AND (simulation OR simulations OR dynamic 
default_1b | complexity: systems thinking in public health | seeds 0.77 held 0.64 hits None | (intervention OR interventions OR "public health" OR efforts OR initiatives OR initiative OR treatment OR engage OR faci
| configuration | seed recall | held-out recall | OpenAlex held-out recall | median OpenAlex hits | single-block queries |
|---|---|---|---|---|---|
| scholar | 0.73 | 0.64 | nan | nan | 23/24 |
| 1a_repro | 0.73 | 0.66 | nan | nan | 23/24 |
| 1b_more_4ep | 0.73 | 0.63 | nan | nan | 23/24 |
| 1c_more_6ep | 0.73 | 0.63 | nan | nan | 23/24 |
| default_1b | 0.77 | 0.66 | nan | nan | 21/24 |

## Step 2 — A Larger Teacher (`bge-large-en-v1.5`, `mxbai-embed-large-v1`, Dual)
- Same vocabulary (`vocab_orig.json`, 80,443 tokens), exact Step 1 targeted phrases (`texts_1b_more.json`), `dim=256`, `epochs=4`, phrases-only.

### Raw Teacher Transformer Ceilings — Full Thesauri (`02_teacher_ceilings_full.json`)
Loading teacher BAAI/bge-small-en-v1.5 on cuda...
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
[transformers] `torch_dtype` is deprecated! Use `dtype` instead!

Loading weights:   0%|          | 0/199 [00:00<?, ?it/s]
Loading weights: 100%|██████████| 199/199 [00:00<00:00, 3706.93it/s]
Loading teacher BAAI/bge-base-en-v1.5 on cuda...

Loading weights:   0%|          | 0/199 [00:00<?, ?it/s]
Loading weights: 100%|██████████| 199/199 [00:00<00:00, 3078.75it/s]
Loading teacher BAAI/bge-large-en-v1.5 on cuda...

Loading weights:   0%|          | 0/391 [00:00<?, ?it/s]
Loading weights:  71%|███████   | 277/391 [00:00<00:00, 2766.47it/s]
Loading weights: 100%|██████████| 391/391 [00:00<00:00, 2708.09it/s]
Loading teacher mixedbread-ai/mxbai-embed-large-v1 on cuda...

Loading weights:   0%|          | 0/391 [00:00<?, ?it/s]
Loading weights:  45%|████▍     | 175/391 [00:00<00:00, 1703.17it/s]
Loading weights:  95%|█████████▌| 373/391 [00:00<00:00, 1836.31it/s]
Loading weights: 100%|██████████| 391/391 [00:00<00:00, 1846.07it/s]
MRR / recall@10 (Transformer Teacher Ceilings)

| teacher | STW | ELSST | UNESCO | EuroVoc | MeSH F/I/K | Complexity science | MeSH C | MeSH E+G | core mean (6) |
|---|---|---|---|---|---|---|---|---|---|
| BAAI/bge-small-en-v1.5 | 0.630 / 0.81 | 0.666 / 0.87 | 0.615 / 0.84 | 0.631 / 0.79 | 0.766 / 0.89 | 0.778 / 0.89 | 0.759 / 0.87 | 0.785 / 0.90 | 0.681 / 0.85 |
| BAAI/bge-base-en-v1.5 | 0.661 / 0.84 | 0.710 / 0.90 | 0.663 / 0.88 | 0.657 / 0.82 | 0.788 / 0.90 | 0.804 / 0.92 | 0.786 / 0.89 | 0.811 / 0.92 | 0.714 / 0.88 |
| BAAI/bge-large-en-v1.5 | 0.670 / 0.85 | 0.727 / 0.91 | 0.679 / 0.89 | 0.670 / 0.83 | 0.788 / 0.91 | 0.804 / 0.92 | 0.790 / 0.89 | 0.814 / 0.92 | 0.723 / 0.89 |
| mixedbread-ai/mxbai-embed-large-v1 | 0.683 / 0.87 | 0.747 / 0.92 | 0.692 / 0.90 | 0.676 / 0.84 | 0.796 / 0.91 | 0.810 / 0.92 | 0.797 / 0.90 | 0.821 / 0.92 | 0.734 / 0.89 |

### Raw Teacher Transformer Ceilings — Held-Out Test Split (`02_teacher_ceilings_split.json`)
Loading teacher BAAI/bge-small-en-v1.5 on cuda...
[transformers] `torch_dtype` is deprecated! Use `dtype` instead!

Loading weights:   0%|          | 0/199 [00:00<?, ?it/s]
Loading weights: 100%|██████████| 199/199 [00:00<00:00, 3623.33it/s]
Loading teacher BAAI/bge-base-en-v1.5 on cuda...

Loading weights:   0%|          | 0/199 [00:00<?, ?it/s]
Loading weights: 100%|██████████| 199/199 [00:00<00:00, 2689.73it/s]
Loading teacher BAAI/bge-large-en-v1.5 on cuda...

Loading weights:   0%|          | 0/391 [00:00<?, ?it/s]
Loading weights:  71%|███████   | 277/391 [00:00<00:00, 2747.63it/s]
Loading weights: 100%|██████████| 391/391 [00:00<00:00, 2854.38it/s]
Loading teacher mixedbread-ai/mxbai-embed-large-v1 on cuda...

Loading weights:   0%|          | 0/391 [00:00<?, ?it/s]
Loading weights:  59%|█████▊    | 229/391 [00:00<00:00, 2220.59it/s]
Loading weights: 100%|██████████| 391/391 [00:00<00:00, 2333.47it/s]
MRR / recall@10 (Transformer Teacher Ceilings)

| teacher | STW | ELSST | UNESCO | EuroVoc | MeSH F/I/K | Complexity science | MeSH C | MeSH E+G | core mean (6) |
|---|---|---|---|---|---|---|---|---|---|
| BAAI/bge-small-en-v1.5 | 0.625 / 0.80 | 0.688 / 0.90 | 0.602 / 0.82 | 0.629 / 0.80 | 0.746 / 0.88 | 0.778 / 0.89 | 0.759 / 0.87 | 0.785 / 0.90 | 0.678 / 0.85 |
| BAAI/bge-base-en-v1.5 | 0.658 / 0.84 | 0.725 / 0.92 | 0.654 / 0.86 | 0.667 / 0.83 | 0.780 / 0.90 | 0.804 / 0.92 | 0.786 / 0.89 | 0.811 / 0.92 | 0.715 / 0.88 |
| BAAI/bge-large-en-v1.5 | 0.681 / 0.85 | 0.756 / 0.93 | 0.663 / 0.86 | 0.674 / 0.84 | 0.780 / 0.91 | 0.804 / 0.92 | 0.790 / 0.89 | 0.814 / 0.92 | 0.726 / 0.88 |
| mixedbread-ai/mxbai-embed-large-v1 | 0.687 / 0.86 | 0.767 / 0.94 | 0.676 / 0.87 | 0.691 / 0.85 | 0.783 / 0.92 | 0.810 / 0.92 | 0.797 / 0.90 | 0.821 / 0.92 | 0.736 / 0.89 |

### Distilled Static Models — Full Thesauri + Biomed (`02_larger_teacher_full.json`)
STW (economics): 13763 labels, 2500 queries
ELSST (social sciences): 6254 labels, 2500 queries
UNESCO (culture, history, education, social and human sciences): 7451 labels, 2500 queries
EuroVoc (law, politics, EU policy): 17298 labels, 2500 queries
MeSH F/I/K (psychology, social phenomena, humanities): 5945 labels, 2500 queries
Complexity science (hand-made OR-sets): 172 labels, 170 queries
MeSH C (diseases): 17276 labels, 2500 queries
MeSH E+G (techniques, processes): 15072 labels, 2500 queries
MRR / recall@10

| model | STW | ELSST | UNESCO | EuroVoc | MeSH F/I/K | Complexity science | MeSH C | MeSH E+G | core mean (6) |
|---|---|---|---|---|---|---|---|---|---|
| 1b_bge_base | 0.548 / 0.77 | 0.600 / 0.84 | 0.550 / 0.82 | 0.576 / 0.76 | 0.730 / 0.87 | 0.771 / 0.89 | 0.737 / 0.85 | 0.768 / 0.89 | 0.629 / 0.83 |
| 2a_bge_large | 0.555 / 0.77 | 0.598 / 0.83 | 0.554 / 0.83 | 0.577 / 0.77 | 0.729 / 0.86 | 0.749 / 0.89 | 0.727 / 0.84 | 0.766 / 0.89 | 0.627 / 0.83 |
| 2b_mxbai_large | 0.560 / 0.78 | 0.605 / 0.84 | 0.558 / 0.83 | 0.579 / 0.77 | 0.734 / 0.87 | 0.757 / 0.89 | 0.730 / 0.84 | 0.762 / 0.89 | 0.632 / 0.83 |
| 2c_dual_large | 0.560 / 0.78 | 0.602 / 0.84 | 0.559 / 0.83 | 0.581 / 0.77 | 0.734 / 0.87 | 0.753 / 0.89 | 0.729 / 0.84 | 0.765 / 0.89 | 0.631 / 0.83 |

### Distilled Static Models — Held-Out Test Split (`02_larger_teacher_split.json`)
STW (economics): 13763 labels, 2500 queries
ELSST (social sciences): 6254 labels, 1157 queries
UNESCO (culture, history, education, social and human sciences): 7451 labels, 1298 queries
EuroVoc (law, politics, EU policy): 17298 labels, 2500 queries
MeSH F/I/K (psychology, social phenomena, humanities): 5945 labels, 1523 queries
Complexity science (hand-made OR-sets): 172 labels, 170 queries
MeSH C (diseases): 17276 labels, 2500 queries
MeSH E+G (techniques, processes): 15072 labels, 2500 queries
MRR / recall@10

| model | STW | ELSST | UNESCO | EuroVoc | MeSH F/I/K | Complexity science | MeSH C | MeSH E+G | core mean (6) |
|---|---|---|---|---|---|---|---|---|---|
| 1b_bge_base | 0.553 / 0.76 | 0.612 / 0.85 | 0.529 / 0.79 | 0.577 / 0.77 | 0.709 / 0.86 | 0.771 / 0.89 | 0.737 / 0.85 | 0.768 / 0.89 | 0.625 / 0.82 |
| 2a_bge_large | 0.561 / 0.77 | 0.607 / 0.84 | 0.541 / 0.80 | 0.579 / 0.77 | 0.707 / 0.86 | 0.749 / 0.89 | 0.727 / 0.84 | 0.766 / 0.89 | 0.624 / 0.82 |
| 2b_mxbai_large | 0.565 / 0.77 | 0.611 / 0.84 | 0.545 / 0.80 | 0.580 / 0.77 | 0.710 / 0.86 | 0.757 / 0.89 | 0.730 / 0.84 | 0.762 / 0.89 | 0.628 / 0.82 |
| 2c_dual_large | 0.566 / 0.77 | 0.611 / 0.85 | 0.547 / 0.79 | 0.582 / 0.77 | 0.711 / 0.86 | 0.753 / 0.89 | 0.729 / 0.84 | 0.765 / 0.89 | 0.628 / 0.82 |

### 24-Review End-to-End Search Benchmark (`02_larger_teacher_search.json`)
1b_bge_base | sociology: social capital and community resilience | seeds 0.89 held 0.80 hits None | (community OR communities OR "social capital" OR collective)
1b_bge_base | politics: affective polarization | seeds 0.65 held 0.60 hits None | (partisan OR partisans OR partisanship)
1b_bge_base | politics: causes of populism | seeds 0.78 held 0.52 hits None | (political OR politics OR "party competition")
1b_bge_base | economics: microfinance institutions | seeds 0.97 held 0.88 hits None | (microfinance OR MFIs OR MFI OR india OR "financial institutions" OR "financial institution")
1b_bge_base | economics: minimum wage and inequality | seeds 0.81 held 0.56 hits None | ("minimum wage" OR "minimum wages" OR NMW) AND (inequality OR distribution OR distributions OR "hourly wages" OR "hourly
1b_bge_base | law: legal consciousness | seeds 0.87 held 0.75 hits None | (legal OR ILK)
1b_bge_base | law: restorative justice | seeds 0.75 held 0.62 hits None | (offenders OR offender OR victim OR victims OR VOM)
1b_bge_base | psychology: loneliness interventions | seeds 0.77 held 0.74 hits None | (loneliness OR scale OR scales)
1b_bge_base | psychology: mindsets | seeds 0.60 held 0.24 hits None | (high OR greater OR stronger OR extremely)
1b_bge_base | anthropology: digital ethnography | seeds 0.70 held 0.69 hits None | (technologies OR technology OR communication OR communications OR power OR "social networking" OR technological OR mobil
1b_bge_base | anthropology: indigenous knowledge and adaptation | seeds 0.65 held 0.76 hits None | ("climate change" OR "climate risks" OR "local adaptation")
1b_bge_base | history: historiography of human rights | seeds 0.65 held 0.38 hits None | (world OR countries OR global OR "evolution of international human")
1b_bge_base | history: social memory studies | seeds 0.77 held 0.81 hits None | (history OR historical OR past OR pasts)
1b_bge_base | urban studies: gentrification and inequality | seeds 0.74 held 0.59 hits None | (gentrification)
1b_bge_base | urban studies: green gentrification | seeds 0.75 held 0.52 hits None | (gentrification OR gentrifying)
1b_bge_base | gender studies: intersectionality | seeds 0.68 held 0.94 hits None | (intersectionality OR intersectional OR theoretical OR feminism)
1b_bge_base | education: flipped classroom | seeds 0.65 held 0.30 hits None | (difference OR differences OR standard OR standards OR "effect sizes" OR "effect size")
1b_bge_base | complexity: opinion dynamics | seeds 0.55 held 0.74 hits None | (opinion OR opinions OR dynamics OR DYNAMIC)
1b_bge_base | complexity: critical transitions | seeds 0.67 held 0.33 hits None | (ecological OR biological OR trophic OR "mutualistic networks")
1b_bge_base | complexity: resilience indicators | seeds 0.68 held 0.72 hits None | (transitions OR transition OR "regime shifts" OR "regime shift" OR slowing)
1b_bge_base | complexity: social-ecological systems | seeds 0.61 held 0.64 hits None | (social OR "complex adaptive")
1b_bge_base | complexity: cumulative cultural evolution | seeds 0.89 held 0.80 hits None | (evolution OR "cumulative culture" OR adaptation OR evolutionary OR "cultural traits" OR genetic)
1b_bge_base | complexity: agent-based computational sociology | seeds 0.85 held 0.56 hits None | (simulation OR simulations OR computer OR computers OR dynamical)
1b_bge_base | complexity: systems thinking in public health | seeds 0.65 held 0.67 hits None | (health OR healthcare)
2a_bge_large | sociology: social capital and community resilience | seeds 0.86 held 0.77 hits None | (community OR communities OR collective OR "informal social")
2a_bge_large | politics: affective polarization | seeds 0.68 held 0.49 hits None | (party OR parties OR members OR member)
2a_bge_large | politics: causes of populism | seeds 0.72 held 0.48 hits None | (democracy OR democracies OR politics OR democratic OR nation OR nations)
2a_bge_large | economics: microfinance institutions | seeds 0.97 held 0.88 hits None | (microfinance OR MFIs OR MFI OR india OR "financial institutions" OR "financial institution")
2a_bge_large | economics: minimum wage and inequality | seeds 0.88 held 0.59 hits None | ("minimum wage" OR "minimum wages" OR NMW) AND (inequality OR distribution OR distributions OR "hourly wages" OR "hourly
2a_bge_large | law: legal consciousness | seeds 0.87 held 0.75 hits None | (legal OR ILK OR examining)
2a_bge_large | law: restorative justice | seeds 0.75 held 0.62 hits None | (offenders OR offender OR victim OR victims OR VOM)
2a_bge_large | psychology: loneliness interventions | seeds 0.77 held 0.74 hits None | (loneliness OR scale OR scales)
2a_bge_large | psychology: mindsets | seeds 0.53 held 0.41 hits None | (school OR schools OR students OR student OR graders)
2a_bge_large | anthropology: digital ethnography | seeds 0.67 held 0.61 hits None | (technologies OR technology OR communication OR communications OR "social networking" OR technological OR "instant messa
2a_bge_large | anthropology: indigenous knowledge and adaptation | seeds 0.65 held 0.76 hits None | ("climate change" OR "climate risks" OR "local adaptation")
2a_bge_large | history: historiography of human rights | seeds 0.70 held 0.77 hits None | (rights OR right OR law)
2a_bge_large | history: social memory studies | seeds 0.82 held 0.81 hits None | (history OR historical OR past OR pasts OR revolution OR revolutions OR museum OR museums)
2a_bge_large | urban studies: gentrification and inequality | seeds 0.74 held 0.59 hits None | (gentrification)
2a_bge_large | urban studies: green gentrification | seeds 0.75 held 0.52 hits None | (gentrification)
2a_bge_large | gender studies: intersectionality | seeds 0.68 held 0.94 hits None | (intersectionality OR intersectional OR feminism)
2a_bge_large | education: flipped classroom | seeds 0.80 held 0.87 hits None | (students OR student OR education OR "active learning" OR "statistical power")
2a_bge_large | complexity: opinion dynamics | seeds 0.59 held 0.76 hits None | (opinion OR opinions OR dynamics OR DYNAMIC OR theory OR theories)
2a_bge_large | complexity: critical transitions | seeds 0.50 held 0.28 hits None | (illustrates OR illustrate OR behave OR behaves OR examples OR mathematical OR prediction OR predictions OR statistical)
2a_bge_large | complexity: resilience indicators | seeds 0.68 held 0.72 hits None | (transitions OR transition OR "regime shifts" OR "regime shift" OR slowing)
2a_bge_large | complexity: social-ecological systems | seeds 0.65 held 0.64 hits None | (social OR political OR "complex adaptive")
2a_bge_large | complexity: cumulative cultural evolution | seeds 0.84 held 0.80 hits None | (cultural OR culture OR cultures OR genetic)
2a_bge_large | complexity: agent-based computational sociology | seeds 0.85 held 0.56 hits None | (simulation OR simulations OR computer OR computers OR dynamical)
2a_bge_large | complexity: systems thinking in public health | seeds 0.65 held 0.55 hits None | (intervention OR interventions OR prevention OR initiatives OR initiative OR program OR programs OR treatment OR interac
2b_mxbai_large | sociology: social capital and community resilience | seeds 0.86 held 0.77 hits None | (community OR communities OR collective OR "informal social")
2b_mxbai_large | politics: affective polarization | seeds 0.68 held 0.49 hits None | (party OR parties OR members OR member)
2b_mxbai_large | politics: causes of populism | seeds 0.92 held 0.83 hits None | (political OR democracy OR democracies OR parties OR party OR politics OR politicians)
2b_mxbai_large | economics: microfinance institutions | seeds 0.93 held 0.88 hits None | (microfinance OR MFIs OR MFI OR india)
2b_mxbai_large | economics: minimum wage and inequality | seeds 0.88 held 0.59 hits None | ("minimum wage" OR "minimum wages" OR NMW) AND (inequality OR distribution OR distributions OR "hourly wages" OR "hourly
2b_mxbai_large | law: legal consciousness | seeds 0.87 held 0.75 hits None | (legal OR examining)
2b_mxbai_large | law: restorative justice | seeds 0.67 held 0.58 hits None | ("restorative justice" OR restoration)
2b_mxbai_large | psychology: loneliness interventions | seeds 0.77 held 0.74 hits None | (loneliness OR scale OR scales)
2b_mxbai_large | psychology: mindsets | seeds 0.53 held 0.32 hits None | (implications OR avenues OR significance)
2b_mxbai_large | anthropology: digital ethnography | seeds 0.67 held 0.61 hits None | (technologies OR technology OR communication OR communications OR "social networking" OR technological OR "instant messa
2b_mxbai_large | anthropology: indigenous knowledge and adaptation | seeds 0.65 held 0.76 hits None | ("climate change" OR "climate risks" OR "local adaptation")
2b_mxbai_large | history: historiography of human rights | seeds 0.70 held 0.77 hits None | (rights OR right OR law)
2b_mxbai_large | history: social memory studies | seeds 0.82 held 0.81 hits None | (history OR historical OR past OR pasts OR museum OR museums)
2b_mxbai_large | urban studies: gentrification and inequality | seeds 0.74 held 0.59 hits None | (gentrification)
2b_mxbai_large | urban studies: green gentrification | seeds 0.75 held 0.52 hits None | (gentrification OR gentrifying)
2b_mxbai_large | gender studies: intersectionality | seeds 0.68 held 0.94 hits None | (intersectionality OR intersectional OR feminism)
2b_mxbai_large | education: flipped classroom | seeds 0.80 held 0.87 hits None | (students OR student OR education OR "active learning" OR "statistical power")
2b_mxbai_large | complexity: opinion dynamics | seeds 0.55 held 0.74 hits None | (opinion OR opinions OR dynamics OR DYNAMIC)
2b_mxbai_large | complexity: critical transitions | seeds 0.50 held 0.89 hits None | (shifts OR shift OR resilience OR transitions OR transition)
2b_mxbai_large | complexity: resilience indicators | seeds 0.68 held 0.72 hits None | (transitions OR transition OR "regime shifts" OR "regime shift" OR slowing)
2b_mxbai_large | complexity: social-ecological systems | seeds 0.65 held 0.64 hits None | (social OR political OR "complex adaptive")
2b_mxbai_large | complexity: cumulative cultural evolution | seeds 0.84 held 0.80 hits None | (cultural OR culture OR cultures OR genetic)
2b_mxbai_large | complexity: agent-based computational sociology | seeds 0.85 held 0.56 hits None | (simulation OR simulations OR computer OR computers OR dynamical)
2b_mxbai_large | complexity: systems thinking in public health | seeds 0.61 held 0.52 hits None | (intervention OR interventions OR prevention OR initiatives OR initiative OR program OR programs OR interacting)
2c_dual_large | sociology: social capital and community resilience | seeds 0.86 held 0.77 hits None | (community OR communities OR collective OR "informal social")
2c_dual_large | politics: affective polarization | seeds 0.68 held 0.49 hits None | (party OR parties OR members OR member)
2c_dual_large | politics: causes of populism | seeds 0.78 held 0.52 hits None | (political OR politics OR "party competition")
2c_dual_large | economics: microfinance institutions | seeds 0.97 held 0.88 hits None | (microfinance OR MFIs OR MFI OR india OR "financial institutions" OR "financial institution")
2c_dual_large | economics: minimum wage and inequality | seeds 0.88 held 0.59 hits None | ("minimum wage" OR "minimum wages" OR NMW) AND (inequality OR distribution OR distributions OR "hourly wages" OR "hourly
2c_dual_large | law: legal consciousness | seeds 0.87 held 0.75 hits None | (legal OR examining)
2c_dual_large | law: restorative justice | seeds 0.67 held 0.58 hits None | ("restorative justice" OR restoration)
2c_dual_large | psychology: loneliness interventions | seeds 0.77 held 0.74 hits None | (loneliness OR scale OR scales)
2c_dual_large | psychology: mindsets | seeds 0.53 held 0.32 hits None | (implications OR avenues OR significance)
2c_dual_large | anthropology: digital ethnography | seeds 0.67 held 0.61 hits None | (technologies OR technology OR communication OR communications OR "social networking" OR technological OR "instant messa
2c_dual_large | anthropology: indigenous knowledge and adaptation | seeds 0.65 held 0.76 hits None | ("climate change" OR "climate risks" OR "local adaptation")
2c_dual_large | history: historiography of human rights | seeds 0.70 held 0.77 hits None | (rights OR right OR law)
2c_dual_large | history: social memory studies | seeds 0.82 held 0.81 hits None | (history OR historical OR past OR pasts OR revolution OR revolutions OR museum OR museums)
2c_dual_large | urban studies: gentrification and inequality | seeds 0.74 held 0.59 hits None | (gentrification)
2c_dual_large | urban studies: green gentrification | seeds 0.75 held 0.52 hits None | (gentrification OR gentrifying)
2c_dual_large | gender studies: intersectionality | seeds 0.68 held 0.94 hits None | (intersectionality OR intersectional OR feminism)
2c_dual_large | education: flipped classroom | seeds 0.80 held 0.87 hits None | (students OR student OR education OR "active learning" OR "statistical power")
2c_dual_large | complexity: opinion dynamics | seeds 0.55 held 0.74 hits None | (opinion OR opinions OR dynamics OR DYNAMIC)
2c_dual_large | complexity: critical transitions | seeds 0.50 held 0.28 hits None | (illustrates OR illustrate OR behave OR behaves OR examples OR mathematical OR prediction OR predictions OR statistical)
2c_dual_large | complexity: resilience indicators | seeds 0.68 held 0.72 hits None | (transitions OR transition OR "regime shifts" OR "regime shift" OR slowing)
2c_dual_large | complexity: social-ecological systems | seeds 0.65 held 0.64 hits None | (social OR political OR "complex adaptive")
2c_dual_large | complexity: cumulative cultural evolution | seeds 0.84 held 0.80 hits None | (cultural OR culture OR cultures OR genetic)
2c_dual_large | complexity: agent-based computational sociology | seeds 0.85 held 0.56 hits None | (simulation OR simulations OR computer OR computers OR dynamical)
2c_dual_large | complexity: systems thinking in public health | seeds 0.65 held 0.55 hits None | (intervention OR interventions OR prevention OR initiatives OR initiative OR program OR programs OR treatment OR interac
| configuration | seed recall | held-out recall | OpenAlex held-out recall | median OpenAlex hits | single-block queries |
|---|---|---|---|---|---|
| 1b_bge_base | 0.73 | 0.63 | nan | nan | 23/24 |
| 2a_bge_large | 0.73 | 0.66 | nan | nan | 23/24 |
| 2b_mxbai_large | 0.73 | 0.70 | nan | nan | 23/24 |
| 2c_dual_large | 0.73 | 0.66 | nan | nan | 23/24 |

## Step 3 — Bigger, More Balanced Corpus (1M Abstracts + Full-Text Law/History/Philosophy/Books)
- Step 2 winning teacher: `2b_mxbai_large` (`mixedbread-ai/mxbai-embed-large-v1`), `epochs=4`.
- Full-text passages added: `195837` ({'Law (fulltext)': 30837, 'Caselaw (fulltext)': 25000, 'Academic Books DOAB (fulltext)': 60000, 'Philosophy PhilPapers (fulltext)': 40000, 'Historical Books Pre-1929 (fulltext)': 40000}).
- Vocabularies (`base_vocab=30,522` + `60,000` domain words = `90,522` tokens); extracted phrases: `3a_1m_abstracts` = `1500000`, `3b_1m_plus_fulltext` = `2000000`.

### Single-Token Thesaurus Vocabulary Coverage
| Domain | Unique Words | 195k Vocab (80k) | 1M Vocab (90.5k) | 1M+Fulltext Vocab (90.5k) |
|---|---:|---:|---:|---:|
| STW | 6161 | 91.2% | 92.0% | 91.9% |
| ELSST | 3708 | 94.2% | 94.8% | 95.1% |
| UNESCO | 4169 | 93.1% | 94.0% | 93.7% |
| EuroVoc | 7847 | 84.0% | 85.2% | 85.8% |
| MeSH F/I/K | 3867 | 86.5% | 87.0% | 87.0% |
| Complexity science | 218 | 100.0% | 99.1% | 98.6% |
| MeSH C | 9218 | 56.0% | 59.1% | 58.0% |
| MeSH E+G | 8041 | 77.5% | 79.9% | 79.0% |

### Full Thesauri + Biomed (`03_bigger_corpus_full.json`)
STW (economics): 13763 labels, 2500 queries
ELSST (social sciences): 6254 labels, 2500 queries
UNESCO (culture, history, education, social and human sciences): 7451 labels, 2500 queries
EuroVoc (law, politics, EU policy): 17298 labels, 2500 queries
MeSH F/I/K (psychology, social phenomena, humanities): 5945 labels, 2500 queries
Complexity science (hand-made OR-sets): 172 labels, 170 queries
MeSH C (diseases): 17276 labels, 2500 queries
MeSH E+G (techniques, processes): 15072 labels, 2500 queries
MRR / recall@10

| model | STW | ELSST | UNESCO | EuroVoc | MeSH F/I/K | Complexity science | MeSH C | MeSH E+G | core mean (6) |
|---|---|---|---|---|---|---|---|---|---|
| scholar | 0.547 / 0.77 | 0.592 / 0.83 | 0.543 / 0.82 | 0.567 / 0.76 | 0.732 / 0.86 | 0.770 / 0.89 | 0.733 / 0.85 | 0.764 / 0.89 | 0.625 / 0.82 |
| 2b_mxbai_large | 0.560 / 0.78 | 0.605 / 0.84 | 0.558 / 0.83 | 0.579 / 0.77 | 0.734 / 0.87 | 0.757 / 0.89 | 0.730 / 0.84 | 0.762 / 0.89 | 0.632 / 0.83 |
| 3a_1m_abstracts | 0.560 / 0.78 | 0.610 / 0.85 | 0.561 / 0.83 | 0.588 / 0.77 | 0.737 / 0.87 | 0.760 / 0.89 | 0.746 / 0.85 | 0.771 / 0.89 | 0.636 / 0.83 |
| 3b_1m_plus_fulltext | 0.558 / 0.78 | 0.611 / 0.84 | 0.565 / 0.83 | 0.589 / 0.77 | 0.740 / 0.87 | 0.761 / 0.89 | 0.743 / 0.85 | 0.768 / 0.89 | 0.637 / 0.83 |

### Held-Out Test Split (`03_bigger_corpus_split.json`)
STW (economics): 13763 labels, 2500 queries
ELSST (social sciences): 6254 labels, 1157 queries
UNESCO (culture, history, education, social and human sciences): 7451 labels, 1298 queries
EuroVoc (law, politics, EU policy): 17298 labels, 2500 queries
MeSH F/I/K (psychology, social phenomena, humanities): 5945 labels, 1523 queries
Complexity science (hand-made OR-sets): 172 labels, 170 queries
MeSH C (diseases): 17276 labels, 2500 queries
MeSH E+G (techniques, processes): 15072 labels, 2500 queries
MRR / recall@10

| model | STW | ELSST | UNESCO | EuroVoc | MeSH F/I/K | Complexity science | MeSH C | MeSH E+G | core mean (6) |
|---|---|---|---|---|---|---|---|---|---|
| scholar | 0.551 / 0.76 | 0.600 / 0.84 | 0.518 / 0.79 | 0.572 / 0.77 | 0.707 / 0.85 | 0.770 / 0.89 | 0.733 / 0.85 | 0.764 / 0.89 | 0.620 / 0.82 |
| 2b_mxbai_large | 0.565 / 0.77 | 0.611 / 0.84 | 0.545 / 0.80 | 0.580 / 0.77 | 0.710 / 0.86 | 0.757 / 0.89 | 0.730 / 0.84 | 0.762 / 0.89 | 0.628 / 0.82 |
| 3a_1m_abstracts | 0.567 / 0.77 | 0.616 / 0.85 | 0.549 / 0.80 | 0.585 / 0.78 | 0.705 / 0.86 | 0.760 / 0.89 | 0.746 / 0.85 | 0.771 / 0.89 | 0.630 / 0.83 |
| 3b_1m_plus_fulltext | 0.564 / 0.77 | 0.617 / 0.85 | 0.554 / 0.81 | 0.589 / 0.78 | 0.712 / 0.86 | 0.761 / 0.89 | 0.743 / 0.85 | 0.768 / 0.89 | 0.633 / 0.83 |

### 24-Review End-to-End Search Benchmark (`03_bigger_corpus_search.json`)
2b_mxbai_large | sociology: social capital and community resilience | seeds 0.86 held 0.77 hits None | (community OR communities OR collective OR "informal social")
2b_mxbai_large | politics: affective polarization | seeds 0.68 held 0.49 hits None | (party OR parties OR members OR member)
2b_mxbai_large | politics: causes of populism | seeds 0.92 held 0.83 hits None | (political OR democracy OR democracies OR parties OR party OR politics OR politicians)
2b_mxbai_large | economics: microfinance institutions | seeds 0.93 held 0.88 hits None | (microfinance OR MFIs OR MFI OR india)
2b_mxbai_large | economics: minimum wage and inequality | seeds 0.88 held 0.59 hits None | ("minimum wage" OR "minimum wages" OR NMW) AND (inequality OR distribution OR distributions OR "hourly wages" OR "hourly
2b_mxbai_large | law: legal consciousness | seeds 0.87 held 0.75 hits None | (legal OR examining)
2b_mxbai_large | law: restorative justice | seeds 0.67 held 0.58 hits None | ("restorative justice" OR restoration)
2b_mxbai_large | psychology: loneliness interventions | seeds 0.77 held 0.74 hits None | (loneliness OR scale OR scales)
2b_mxbai_large | psychology: mindsets | seeds 0.53 held 0.32 hits None | (implications OR avenues OR significance)
2b_mxbai_large | anthropology: digital ethnography | seeds 0.67 held 0.61 hits None | (technologies OR technology OR communication OR communications OR "social networking" OR technological OR "instant messa
2b_mxbai_large | anthropology: indigenous knowledge and adaptation | seeds 0.65 held 0.76 hits None | ("climate change" OR "climate risks" OR "local adaptation")
2b_mxbai_large | history: historiography of human rights | seeds 0.70 held 0.77 hits None | (rights OR right OR law)
2b_mxbai_large | history: social memory studies | seeds 0.82 held 0.81 hits None | (history OR historical OR past OR pasts OR museum OR museums)
2b_mxbai_large | urban studies: gentrification and inequality | seeds 0.74 held 0.59 hits None | (gentrification)
2b_mxbai_large | urban studies: green gentrification | seeds 0.75 held 0.52 hits None | (gentrification OR gentrifying)
2b_mxbai_large | gender studies: intersectionality | seeds 0.68 held 0.94 hits None | (intersectionality OR intersectional OR feminism)
2b_mxbai_large | education: flipped classroom | seeds 0.80 held 0.87 hits None | (students OR student OR education OR "active learning" OR "statistical power")
2b_mxbai_large | complexity: opinion dynamics | seeds 0.55 held 0.74 hits None | (opinion OR opinions OR dynamics OR DYNAMIC)
2b_mxbai_large | complexity: critical transitions | seeds 0.50 held 0.89 hits None | (shifts OR shift OR resilience OR transitions OR transition)
2b_mxbai_large | complexity: resilience indicators | seeds 0.68 held 0.72 hits None | (transitions OR transition OR "regime shifts" OR "regime shift" OR slowing)
2b_mxbai_large | complexity: social-ecological systems | seeds 0.65 held 0.64 hits None | (social OR political OR "complex adaptive")
2b_mxbai_large | complexity: cumulative cultural evolution | seeds 0.84 held 0.80 hits None | (cultural OR culture OR cultures OR genetic)
2b_mxbai_large | complexity: agent-based computational sociology | seeds 0.85 held 0.56 hits None | (simulation OR simulations OR computer OR computers OR dynamical)
2b_mxbai_large | complexity: systems thinking in public health | seeds 0.61 held 0.52 hits None | (intervention OR interventions OR prevention OR initiatives OR initiative OR program OR programs OR interacting)
3a_1m | sociology: social capital and community resilience | seeds 0.86 held 0.77 hits None | (community OR communities OR collective OR "informal social")
3a_1m | politics: affective polarization | seeds 0.68 held 0.49 hits None | (party OR parties OR members OR member)
3a_1m | politics: causes of populism | seeds 0.78 held 0.52 hits None | (political OR politics OR "party competition")
3a_1m | economics: microfinance institutions | seeds 0.93 held 0.88 hits None | (microfinance OR MFIs OR MFI OR india)
3a_1m | economics: minimum wage and inequality | seeds 0.88 held 0.59 hits None | ("minimum wage" OR "minimum wages" OR NMW) AND (inequality OR distribution OR distributions OR "hourly wages" OR "hourly
3a_1m | law: legal consciousness | seeds 0.87 held 0.75 hits None | (legal OR examining)
3a_1m | law: restorative justice | seeds 0.67 held 0.58 hits None | ("restorative justice" OR restoration)
3a_1m | psychology: loneliness interventions | seeds 0.77 held 0.74 hits None | (loneliness OR scale OR scales)
3a_1m | psychology: mindsets | seeds 0.53 held 0.32 hits None | (implications OR avenues OR significance)
3a_1m | anthropology: digital ethnography | seeds 0.70 held 0.63 hits None | (technologies OR technology OR communication OR communications OR power OR "social networking" OR technological OR "inst
3a_1m | anthropology: indigenous knowledge and adaptation | seeds 0.65 held 0.76 hits None | ("climate change" OR "climate risks" OR "local adaptation")
3a_1m | history: historiography of human rights | seeds 0.70 held 0.77 hits None | (rights OR right OR law)
3a_1m | history: social memory studies | seeds 0.82 held 0.81 hits None | (history OR historical OR past OR pasts OR museum OR museums)
3a_1m | urban studies: gentrification and inequality | seeds 0.74 held 0.59 hits None | (gentrification)
3a_1m | urban studies: green gentrification | seeds 0.75 held 0.52 hits None | (gentrification)
3a_1m | gender studies: intersectionality | seeds 0.68 held 0.94 hits None | (intersectionality OR intersectional OR feminism)
3a_1m | education: flipped classroom | seeds 0.80 held 0.87 hits None | (students OR student OR education OR "active learning" OR "statistical power")
3a_1m | complexity: opinion dynamics | seeds 0.55 held 0.74 hits None | (opinion OR opinions OR dynamics OR DYNAMIC)
3a_1m | complexity: critical transitions | seeds 0.50 held 0.89 hits None | (shifts OR shift OR resilience OR transitions OR transition)
3a_1m | complexity: resilience indicators | seeds 0.68 held 0.72 hits None | (transitions OR transition OR "regime shifts" OR "regime shift" OR slowing)
3a_1m | complexity: social-ecological systems | seeds 0.65 held 0.64 hits None | (social OR political OR "complex adaptive")
3a_1m | complexity: cumulative cultural evolution | seeds 0.84 held 0.80 hits None | (cultural OR culture OR cultures OR genetic)
3a_1m | complexity: agent-based computational sociology | seeds 0.85 held 0.56 hits None | (simulation OR simulations OR computer OR computers OR dynamical)
3a_1m | complexity: systems thinking in public health | seeds 0.61 held 0.52 hits None | (intervention OR interventions OR prevention OR initiatives OR initiative OR program OR programs OR interacting)
3b_1m_full | sociology: social capital and community resilience | seeds 0.86 held 0.77 hits None | (community OR communities OR collective OR "informal social")
3b_1m_full | politics: affective polarization | seeds 0.68 held 0.49 hits None | (party OR parties OR members OR member)
3b_1m_full | politics: causes of populism | seeds 0.92 held 0.83 hits None | (political OR democracy OR democracies OR parties OR party OR politics OR politicians)
3b_1m_full | economics: microfinance institutions | seeds 0.93 held 0.88 hits None | (microfinance OR MFIs OR MFI OR india)
3b_1m_full | economics: minimum wage and inequality | seeds 0.81 held 0.52 hits None | ("minimum wage" OR "minimum wages" OR NMW) AND (inequality OR gap OR gaps OR differential OR differentials OR disparitie
3b_1m_full | law: legal consciousness | seeds 0.87 held 0.75 hits None | (legal OR examining)
3b_1m_full | law: restorative justice | seeds 0.67 held 0.58 hits None | ("restorative justice" OR restoration)
3b_1m_full | psychology: loneliness interventions | seeds 0.77 held 0.74 hits None | (loneliness OR scale OR scales)
3b_1m_full | psychology: mindsets | seeds 0.53 held 0.32 hits None | (implications OR avenues OR significance)
3b_1m_full | anthropology: digital ethnography | seeds 0.70 held 0.63 hits None | (technologies OR technology OR communication OR communications OR power OR "social networking" OR technological OR "inst
3b_1m_full | anthropology: indigenous knowledge and adaptation | seeds 0.68 held 0.76 hits None | ("climate change" OR TEK OR "climate risks" OR "local adaptation")
3b_1m_full | history: historiography of human rights | seeds 0.70 held 0.77 hits None | (rights OR right OR law)
3b_1m_full | history: social memory studies | seeds 0.82 held 0.81 hits None | (history OR historical OR past OR pasts OR museum OR museums)
3b_1m_full | urban studies: gentrification and inequality | seeds 0.74 held 0.59 hits None | (gentrification)
3b_1m_full | urban studies: green gentrification | seeds 0.75 held 0.52 hits None | (gentrification)
3b_1m_full | gender studies: intersectionality | seeds 0.68 held 0.94 hits None | (intersectionality OR intersectional OR feminism)
3b_1m_full | education: flipped classroom | seeds 0.80 held 0.87 hits None | (students OR student OR education OR "active learning" OR "statistical power")
3b_1m_full | complexity: opinion dynamics | seeds 0.55 held 0.74 hits None | (opinion OR opinions OR dynamics OR DYNAMIC)
3b_1m_full | complexity: critical transitions | seeds 0.50 held 0.89 hits None | (shifts OR shift OR resilience OR transitions OR transition)
3b_1m_full | complexity: resilience indicators | seeds 0.68 held 0.72 hits None | (transitions OR transition OR "regime shifts" OR "regime shift" OR slowing)
3b_1m_full | complexity: social-ecological systems | seeds 0.65 held 0.64 hits None | (social OR political OR "complex adaptive")
3b_1m_full | complexity: cumulative cultural evolution | seeds 0.89 held 0.77 hits None | (evolution OR "cumulative culture" OR adaptation OR "cultural traits" OR genetic)
3b_1m_full | complexity: agent-based computational sociology | seeds 0.85 held 0.56 hits None | (simulation OR simulations OR computer OR computers OR dynamical)
3b_1m_full | complexity: systems thinking in public health | seeds 0.61 held 0.52 hits None | (intervention OR interventions OR prevention OR initiatives OR initiative OR program OR programs OR interacting)
default_3b | sociology: social capital and community resilience | seeds 0.82 held 0.77 hits None | (community OR communities OR collective)
default_3b | politics: affective polarization | seeds 0.68 held 0.74 hits None | (partisan OR partisans OR polarization OR partisanship)
default_3b | politics: causes of populism | seeds 0.81 held 0.66 hits None | (political OR politics OR "party competition" OR "right parties" OR "right party")
default_3b | economics: microfinance institutions | seeds 0.85 held 0.70 hits None | (microfinance OR MFIs OR MFI) AND (financial OR loan OR loans OR lending OR financing OR funding OR finance)
default_3b | economics: minimum wage and inequality | seeds 0.81 held 0.48 hits None | ("minimum wage" OR "minimum wages" OR NMW OR "low-wage") AND (employment OR workers OR employees OR job OR jobs)
default_3b | law: legal consciousness | seeds 0.88 held 0.75 hits None | (legal OR "court system")
default_3b | law: restorative justice | seeds 0.79 held 0.67 hits None | (restorative OR "justice system" OR "justice systems" OR restitution)
default_3b | psychology: loneliness interventions | seeds 0.75 held 0.79 hits None | (loneliness OR lonely)
default_3b | psychology: mindsets | seeds 0.60 held 0.30 hits None | (implications OR hypothetical OR interpretations OR significance OR threat OR threats)
default_3b | anthropology: digital ethnography | seeds 0.77 held 0.67 hits None | (social OR community OR communities OR public OR publics OR society OR societies OR facebook)
default_3b | anthropology: indigenous knowledge and adaptation | seeds 0.65 held 0.76 hits None | ("climate change" OR "climate risks" OR "local adaptation")
default_3b | history: historiography of human rights | seeds 0.70 held 0.69 hits None | (rights OR right OR freedom OR freedoms)
default_3b | history: social memory studies | seeds 0.95 held 0.93 hits None | (memory OR memories OR history OR historical OR past OR pasts OR museum OR museums)
default_3b | urban studies: gentrification and inequality | seeds 0.74 held 0.59 hits None | (gentrification)
default_3b | urban studies: green gentrification | seeds 0.75 held 0.52 hits None | (gentrification OR gentrifying)
default_3b | gender studies: intersectionality | seeds 0.68 held 0.94 hits None | (intersectionality OR intersectional)
default_3b | education: flipped classroom | seeds 0.65 held 0.30 hits None | (difference OR differences OR standard OR standards OR mean OR means)
default_3b | complexity: opinion dynamics | seeds 0.55 held 0.38 hits None | (market OR markets OR financial OR ising OR investor OR investors)
default_3b | complexity: critical transitions | seeds 0.61 held 0.56 hits None | (detect OR detects OR "early warning signal" OR "early warning signals" OR predicting OR threshold OR thresholds OR dete
default_3b | complexity: resilience indicators | seeds 0.82 held 0.78 hits None | (ecosystems OR ecosystem OR ecological OR environmental OR "climate models" OR ecology OR "fisheries model" OR "fishery 
default_3b | complexity: social-ecological systems | seeds 0.80 held 0.75 hits None | (social OR political OR "ecosystem services" OR people OR society OR societies OR community OR communities)
default_3b | complexity: cumulative cultural evolution | seeds 0.95 held 0.80 hits None | (evolution OR "cumulative culture" OR adaptation OR evolutionary OR "cultural traits" OR "cultural variants" OR darwin O
default_3b | complexity: agent-based computational sociology | seeds 0.92 held 0.83 hits None | (social OR individuals OR individual OR society OR societies OR sociological)
default_3b | complexity: systems thinking in public health | seeds 0.74 held 0.58 hits None | (complex OR complexity OR high OR systematic OR "systems science" OR central)
| configuration | seed recall | held-out recall | OpenAlex held-out recall | median OpenAlex hits | single-block queries |
|---|---|---|---|---|---|
| 2b_mxbai_large | 0.73 | 0.70 | nan | nan | 23/24 |
| 3a_1m | 0.73 | 0.68 | nan | nan | 23/24 |
| 3b_1m_full | 0.73 | 0.69 | nan | nan | 23/24 |
| default_3b | 0.76 | 0.66 | nan | nan | 22/24 |

Step 3 winner: `3b_1m_plus_fulltext`.

## Step 4 — Direct Contrastive Synonym Training (with Honest Concept Split)
- Leakage verification: `0` shared stem keys between train and 30% test split, `0` with `complexity_groups.json` (`1565` minor overlap with MeSH C/E+G).
- Joint objective: `L_distill + syn_weight * InfoNCE_sym(tau=0.05)` with false-negative concept/stem masking, balanced sampling across the 5 thesauri.

### Held-Out Test Split (30% unseen concepts + 100% zero-shot Complexity + Biomed, `04_synonym_training_split.json`) — HONEST METRIC
STW (economics): 13763 labels, 2500 queries
ELSST (social sciences): 6254 labels, 1157 queries
UNESCO (culture, history, education, social and human sciences): 7451 labels, 1298 queries
EuroVoc (law, politics, EU policy): 17298 labels, 2500 queries
MeSH F/I/K (psychology, social phenomena, humanities): 5945 labels, 1523 queries
Complexity science (hand-made OR-sets): 172 labels, 170 queries
MeSH C (diseases): 17276 labels, 2500 queries
MeSH E+G (techniques, processes): 15072 labels, 2500 queries
MRR / recall@10

| model | STW | ELSST | UNESCO | EuroVoc | MeSH F/I/K | Complexity science | MeSH C | MeSH E+G | core mean (6) |
|---|---|---|---|---|---|---|---|---|---|
| scholar | 0.551 / 0.76 | 0.600 / 0.84 | 0.518 / 0.79 | 0.572 / 0.77 | 0.707 / 0.85 | 0.770 / 0.89 | 0.733 / 0.85 | 0.764 / 0.89 | 0.620 / 0.82 |
| 3b_1m_plus_fulltext | 0.564 / 0.77 | 0.617 / 0.85 | 0.554 / 0.81 | 0.589 / 0.78 | 0.712 / 0.86 | 0.761 / 0.89 | 0.743 / 0.85 | 0.768 / 0.89 | 0.633 / 0.83 |
| 4a_w0.05 | 0.578 / 0.78 | 0.644 / 0.86 | 0.582 / 0.83 | 0.614 / 0.80 | 0.716 / 0.86 | 0.767 / 0.91 | 0.749 / 0.85 | 0.769 / 0.90 | 0.650 / 0.84 |
| 4b_w0.15 | 0.578 / 0.78 | 0.639 / 0.85 | 0.585 / 0.82 | 0.611 / 0.79 | 0.715 / 0.85 | 0.775 / 0.91 | 0.749 / 0.85 | 0.770 / 0.90 | 0.651 / 0.83 |
| 4c_w0.35 | 0.577 / 0.78 | 0.634 / 0.86 | 0.582 / 0.81 | 0.612 / 0.79 | 0.713 / 0.86 | 0.778 / 0.91 | 0.749 / 0.85 | 0.767 / 0.90 | 0.649 / 0.83 |
| 4d_w0.70 | 0.571 / 0.78 | 0.631 / 0.85 | 0.572 / 0.79 | 0.606 / 0.78 | 0.707 / 0.85 | 0.774 / 0.89 | 0.746 / 0.86 | 0.767 / 0.89 | 0.643 / 0.82 |

### 24-Review End-to-End Search Benchmark (`04_synonym_training_search.json`)
3b_1m_plus_fulltext | sociology: social capital and community resilience | seeds 0.86 held 0.77 hits None | (community OR communities OR collective OR "informal social")
3b_1m_plus_fulltext | politics: affective polarization | seeds 0.68 held 0.49 hits None | (party OR parties OR members OR member)
3b_1m_plus_fulltext | politics: causes of populism | seeds 0.92 held 0.83 hits None | (political OR democracy OR democracies OR parties OR party OR politics OR politicians)
3b_1m_plus_fulltext | economics: microfinance institutions | seeds 0.93 held 0.88 hits None | (microfinance OR MFIs OR MFI OR india)
3b_1m_plus_fulltext | economics: minimum wage and inequality | seeds 0.81 held 0.52 hits None | ("minimum wage" OR "minimum wages" OR NMW) AND (inequality OR gap OR gaps OR differential OR differentials OR disparitie
3b_1m_plus_fulltext | law: legal consciousness | seeds 0.87 held 0.75 hits None | (legal OR examining)
3b_1m_plus_fulltext | law: restorative justice | seeds 0.67 held 0.58 hits None | ("restorative justice" OR restoration)
3b_1m_plus_fulltext | psychology: loneliness interventions | seeds 0.77 held 0.74 hits None | (loneliness OR scale OR scales)
3b_1m_plus_fulltext | psychology: mindsets | seeds 0.53 held 0.32 hits None | (implications OR avenues OR significance)
3b_1m_plus_fulltext | anthropology: digital ethnography | seeds 0.70 held 0.63 hits None | (technologies OR technology OR communication OR communications OR power OR "social networking" OR technological OR "inst
3b_1m_plus_fulltext | anthropology: indigenous knowledge and adaptation | seeds 0.68 held 0.76 hits None | ("climate change" OR TEK OR "climate risks" OR "local adaptation")
3b_1m_plus_fulltext | history: historiography of human rights | seeds 0.70 held 0.77 hits None | (rights OR right OR law)
3b_1m_plus_fulltext | history: social memory studies | seeds 0.82 held 0.81 hits None | (history OR historical OR past OR pasts OR museum OR museums)
3b_1m_plus_fulltext | urban studies: gentrification and inequality | seeds 0.74 held 0.59 hits None | (gentrification)
3b_1m_plus_fulltext | urban studies: green gentrification | seeds 0.75 held 0.52 hits None | (gentrification)
3b_1m_plus_fulltext | gender studies: intersectionality | seeds 0.68 held 0.94 hits None | (intersectionality OR intersectional OR feminism)
3b_1m_plus_fulltext | education: flipped classroom | seeds 0.80 held 0.87 hits None | (students OR student OR education OR "active learning" OR "statistical power")
3b_1m_plus_fulltext | complexity: opinion dynamics | seeds 0.55 held 0.74 hits None | (opinion OR opinions OR dynamics OR DYNAMIC)
3b_1m_plus_fulltext | complexity: critical transitions | seeds 0.50 held 0.89 hits None | (shifts OR shift OR resilience OR transitions OR transition)
3b_1m_plus_fulltext | complexity: resilience indicators | seeds 0.68 held 0.72 hits None | (transitions OR transition OR "regime shifts" OR "regime shift" OR slowing)
3b_1m_plus_fulltext | complexity: social-ecological systems | seeds 0.65 held 0.64 hits None | (social OR political OR "complex adaptive")
3b_1m_plus_fulltext | complexity: cumulative cultural evolution | seeds 0.89 held 0.77 hits None | (evolution OR "cumulative culture" OR adaptation OR "cultural traits" OR genetic)
3b_1m_plus_fulltext | complexity: agent-based computational sociology | seeds 0.85 held 0.56 hits None | (simulation OR simulations OR computer OR computers OR dynamical)
3b_1m_plus_fulltext | complexity: systems thinking in public health | seeds 0.61 held 0.52 hits None | (intervention OR interventions OR prevention OR initiatives OR initiative OR program OR programs OR interacting)
4a_w0.05 | sociology: social capital and community resilience | seeds 0.86 held 0.77 hits None | (community OR communities OR collective OR "informal social")
4a_w0.05 | politics: affective polarization | seeds 0.68 held 0.49 hits None | (party OR parties OR members OR member)
4a_w0.05 | politics: causes of populism | seeds 0.67 held 0.69 hits None | (democracy OR democracies OR democratic OR electoral OR nation OR nations)
4a_w0.05 | economics: microfinance institutions | seeds 0.97 held 0.88 hits None | (microfinance OR MFIs OR MFI OR india OR "financial institutions" OR "financial institution")
4a_w0.05 | economics: minimum wage and inequality | seeds 0.81 held 0.52 hits None | ("minimum wage" OR "minimum wages" OR NMW) AND (inequality OR gap OR gaps OR differential OR differentials OR disparitie
4a_w0.05 | law: legal consciousness | seeds 0.87 held 0.75 hits None | (legal OR examining)
4a_w0.05 | law: restorative justice | seeds 0.75 held 0.62 hits None | (offenders OR offender OR victim OR victims OR VOM)
4a_w0.05 | psychology: loneliness interventions | seeds 0.77 held 0.74 hits None | (loneliness OR scale OR scales)
4a_w0.05 | psychology: mindsets | seeds 0.53 held 0.32 hits None | (implications OR avenues OR significance)
4a_w0.05 | anthropology: digital ethnography | seeds 0.62 held 0.48 hits None | (technologies OR technology OR power OR technological OR "instant messaging")
4a_w0.05 | anthropology: indigenous knowledge and adaptation | seeds 0.65 held 0.76 hits None | ("climate change" OR "climate risks" OR "local adaptation")
4a_w0.05 | history: historiography of human rights | seeds 0.65 held 0.46 hits None | (world OR countries OR "international human rights" OR global)
4a_w0.05 | history: social memory studies | seeds 0.77 held 0.81 hits None | (history OR historical OR past OR pasts OR revolution OR revolutions)
4a_w0.05 | urban studies: gentrification and inequality | seeds 0.78 held 0.70 hits None | (gentrification OR residential)
4a_w0.05 | urban studies: green gentrification | seeds 0.75 held 0.52 hits None | (gentrification)
4a_w0.05 | gender studies: intersectionality | seeds 0.68 held 0.94 hits None | (intersectionality OR intersectional OR feminism)
4a_w0.05 | education: flipped classroom | seeds 0.80 held 0.87 hits None | (students OR student OR education OR "active learning" OR "statistical power")
4a_w0.05 | complexity: opinion dynamics | seeds 0.45 held 0.59 hits None | (opinion OR opinions)
4a_w0.05 | complexity: critical transitions | seeds 0.50 held 0.89 hits None | (shifts OR shift OR resilience OR transitions OR transition)
4a_w0.05 | complexity: resilience indicators | seeds 0.68 held 0.72 hits None | (transitions OR transition OR "regime shifts" OR "regime shift" OR slowing)
4a_w0.05 | complexity: social-ecological systems | seeds 0.61 held 0.64 hits None | (social OR "complex adaptive")
4a_w0.05 | complexity: cumulative cultural evolution | seeds 0.84 held 0.80 hits None | (cultural OR culture OR cultures OR genetic)
4a_w0.05 | complexity: agent-based computational sociology | seeds 0.85 held 0.56 hits None | (simulation OR simulations OR computer OR computers OR dynamical)
4a_w0.05 | complexity: systems thinking in public health | seeds 0.65 held 0.67 hits None | (health OR healthcare)
4b_w0.15 | sociology: social capital and community resilience | seeds 0.82 held 0.77 hits None | (community OR communities OR collective)
4b_w0.15 | politics: affective polarization | seeds 0.81 held 0.71 hits None | (partisan OR partisans OR party OR parties OR members OR member)
4b_w0.15 | politics: causes of populism | seeds 0.67 held 0.52 hits None | (political OR "party competition")
4b_w0.15 | economics: microfinance institutions | seeds 0.97 held 0.88 hits None | (microfinance OR MFIs OR MFI OR india OR "financial institutions" OR "financial institution")
4b_w0.15 | economics: minimum wage and inequality | seeds 0.81 held 0.52 hits None | ("minimum wage" OR "minimum wages" OR NMW) AND (inequality OR gap OR gaps OR differential OR differentials OR disparitie
4b_w0.15 | law: legal consciousness | seeds 0.87 held 0.75 hits None | (legal OR examining)
4b_w0.15 | law: restorative justice | seeds 0.75 held 0.62 hits None | (offenders OR offender OR victim OR victims OR VOM)
4b_w0.15 | psychology: loneliness interventions | seeds 0.79 held 0.74 hits None | (loneliness OR scale OR scales OR "depressive symptomatology")
4b_w0.15 | psychology: mindsets | seeds 0.53 held 0.32 hits None | (implications OR avenues OR significance)
4b_w0.15 | anthropology: digital ethnography | seeds 0.63 held 0.52 hits None | (social OR public OR publics)
4b_w0.15 | anthropology: indigenous knowledge and adaptation | seeds 0.65 held 0.76 hits None | ("climate change" OR "climate risks" OR "local adaptation")
4b_w0.15 | history: historiography of human rights | seeds 0.65 held 0.46 hits None | (world OR countries OR "international human rights" OR global OR disaster OR disasters)
4b_w0.15 | history: social memory studies | seeds 0.77 held 0.81 hits None | (history OR historical OR past OR pasts OR revolution OR revolutions)
4b_w0.15 | urban studies: gentrification and inequality | seeds 0.78 held 0.70 hits None | (gentrification OR residential)
4b_w0.15 | urban studies: green gentrification | seeds 0.75 held 0.52 hits None | (gentrification)
4b_w0.15 | gender studies: intersectionality | seeds 0.68 held 0.94 hits None | (intersectionality OR intersectional OR feminism)
4b_w0.15 | education: flipped classroom | seeds 0.65 held 0.30 hits None | (difference OR differences OR standard OR standards OR "effect sizes" OR "effect size")
4b_w0.15 | complexity: opinion dynamics | seeds 0.52 held 0.35 hits None | (market OR markets OR financial OR "ising model" OR investor OR investors)
4b_w0.15 | complexity: critical transitions | seeds 0.67 held 0.33 hits None | (ecological OR biological OR trophic OR "mutualistic networks")
4b_w0.15 | complexity: resilience indicators | seeds 0.68 held 0.72 hits None | (transitions OR transition OR "regime shifts" OR "regime shift" OR slowing)
4b_w0.15 | complexity: social-ecological systems | seeds 0.61 held 0.64 hits None | (social OR "complex adaptive")
4b_w0.15 | complexity: cumulative cultural evolution | seeds 0.89 held 0.77 hits None | (evolution OR "cumulative culture" OR adaptation OR "cultural traits" OR genetic)
4b_w0.15 | complexity: agent-based computational sociology | seeds 0.85 held 0.56 hits None | (simulation OR simulations OR computer OR computers OR dynamical)
4b_w0.15 | complexity: systems thinking in public health | seeds 0.65 held 0.67 hits None | (health OR healthcare)
4c_w0.35 | sociology: social capital and community resilience | seeds 0.82 held 0.77 hits None | (community OR communities OR collective)
4c_w0.35 | politics: affective polarization | seeds 0.81 held 0.71 hits None | (partisan OR partisans OR party OR parties OR members OR member)
4c_w0.35 | politics: causes of populism | seeds 0.75 held 0.62 hits None | (political OR democratic)
4c_w0.35 | economics: microfinance institutions | seeds 0.97 held 0.88 hits None | (microfinance OR MFIs OR MFI OR india OR "financial institutions" OR "financial institution")
4c_w0.35 | economics: minimum wage and inequality | seeds 0.88 held 0.59 hits None | ("minimum wage" OR "minimum wages" OR NMW) AND (inequality OR distribution OR distributions OR gap OR gaps OR differenti
4c_w0.35 | law: legal consciousness | seeds 0.87 held 0.75 hits None | (legal OR examining)
4c_w0.35 | law: restorative justice | seeds 0.75 held 0.62 hits None | (offenders OR offender OR victim OR victims OR VOM)
4c_w0.35 | psychology: loneliness interventions | seeds 0.79 held 0.74 hits None | (loneliness OR scale OR scales OR "depressive symptomatology")
4c_w0.35 | psychology: mindsets | seeds 0.53 held 0.32 hits None | (implications OR avenues OR significance)
4c_w0.35 | anthropology: digital ethnography | seeds 0.63 held 0.52 hits None | (social OR public OR publics)
4c_w0.35 | anthropology: indigenous knowledge and adaptation | seeds 0.65 held 0.76 hits None | ("climate change" OR "climate risks" OR "local adaptation")
4c_w0.35 | history: historiography of human rights | seeds 0.65 held 0.46 hits None | (world OR countries OR "international human rights" OR global OR disaster OR disasters)
4c_w0.35 | history: social memory studies | seeds 0.77 held 0.81 hits None | (history OR historical OR past OR pasts OR revolution OR revolutions)
4c_w0.35 | urban studies: gentrification and inequality | seeds 0.78 held 0.70 hits None | (gentrification OR residential)
4c_w0.35 | urban studies: green gentrification | seeds 0.75 held 0.52 hits None | (gentrification)
4c_w0.35 | gender studies: intersectionality | seeds 0.68 held 0.94 hits None | (intersectionality OR intersectional OR feminism)
4c_w0.35 | education: flipped classroom | seeds 0.65 held 0.30 hits None | (difference OR differences OR standard OR standards OR "effect sizes" OR "effect size")
4c_w0.35 | complexity: opinion dynamics | seeds 0.52 held 0.35 hits None | (market OR markets OR financial OR "ising model" OR investor OR investors)
4c_w0.35 | complexity: critical transitions | seeds 0.67 held 0.33 hits None | (ecological OR biological OR trophic OR "mutualistic networks")
4c_w0.35 | complexity: resilience indicators | seeds 0.68 held 0.72 hits None | (transitions OR transition OR "regime shifts" OR "regime shift" OR slowing)
4c_w0.35 | complexity: social-ecological systems | seeds 0.61 held 0.64 hits None | (social OR "complex adaptive")
4c_w0.35 | complexity: cumulative cultural evolution | seeds 0.89 held 0.77 hits None | (evolution OR "cumulative culture" OR adaptation OR "cultural traits" OR genetic)
4c_w0.35 | complexity: agent-based computational sociology | seeds 0.85 held 0.56 hits None | (simulation OR simulations OR computer OR computers OR dynamical)
4c_w0.35 | complexity: systems thinking in public health | seeds 0.65 held 0.67 hits None | (health OR healthcare)
4d_w0.70 | sociology: social capital and community resilience | seeds 0.82 held 0.77 hits None | (community OR communities OR collective)
4d_w0.70 | politics: affective polarization | seeds 0.81 held 0.71 hits None | (partisan OR partisans OR party OR parties OR members OR member)
4d_w0.70 | politics: causes of populism | seeds 0.67 held 0.52 hits None | (political OR "party competition")
4d_w0.70 | economics: microfinance institutions | seeds 0.93 held 0.88 hits None | (microfinance OR MFIs OR MFI OR india)
4d_w0.70 | economics: minimum wage and inequality | seeds 0.88 held 0.56 hits None | ("minimum wage" OR "minimum wages" OR NMW) AND (inequality OR distribution OR distributions OR differential OR different
4d_w0.70 | law: legal consciousness | seeds 0.87 held 0.75 hits None | (legal OR examining)
4d_w0.70 | law: restorative justice | seeds 0.75 held 0.62 hits None | (offenders OR offender OR victim OR victims OR VOM)
4d_w0.70 | psychology: loneliness interventions | seeds 0.79 held 0.74 hits None | (loneliness OR scale OR scales OR "depressive symptomatology")
4d_w0.70 | psychology: mindsets | seeds 0.53 held 0.32 hits None | (implications OR avenues OR significance)
4d_w0.70 | anthropology: digital ethnography | seeds 0.63 held 0.52 hits None | (social OR public OR publics)
4d_w0.70 | anthropology: indigenous knowledge and adaptation | seeds 0.65 held 0.76 hits None | ("climate change" OR "climate risks" OR "local adaptation")
4d_w0.70 | history: historiography of human rights | seeds 0.70 held 0.77 hits None | (rights OR right OR law)
4d_w0.70 | history: social memory studies | seeds 0.77 held 0.85 hits None | (history OR past OR pasts OR late OR last)
4d_w0.70 | urban studies: gentrification and inequality | seeds 0.78 held 0.70 hits None | (gentrification OR residential)
4d_w0.70 | urban studies: green gentrification | seeds 0.75 held 0.52 hits None | (gentrification OR residential)
4d_w0.70 | gender studies: intersectionality | seeds 0.68 held 0.94 hits None | (intersectionality OR intersectional OR feminism)
4d_w0.70 | education: flipped classroom | seeds 0.65 held 0.30 hits None | (difference OR differences OR standard OR standards OR "effect sizes" OR "effect size")
4d_w0.70 | complexity: opinion dynamics | seeds 0.59 held 0.76 hits None | (opinion OR opinions OR dynamics OR DYNAMIC OR theory OR theories)
4d_w0.70 | complexity: critical transitions | seeds 0.67 held 0.33 hits None | (ecological OR biological OR trophic OR "mutualistic networks")
4d_w0.70 | complexity: resilience indicators | seeds 0.68 held 0.72 hits None | (transitions OR transition OR "regime shifts" OR "regime shift" OR slowing)
4d_w0.70 | complexity: social-ecological systems | seeds 0.63 held 0.67 hits None | (social OR "complex adaptive" OR "marine ecosystems")
4d_w0.70 | complexity: cumulative cultural evolution | seeds 0.89 held 0.77 hits None | (evolution OR "cumulative culture" OR adaptation OR "cultural traits" OR genetic)
4d_w0.70 | complexity: agent-based computational sociology | seeds 0.85 held 0.56 hits None | (simulation OR simulations OR computer OR computers OR dynamical)
4d_w0.70 | complexity: systems thinking in public health | seeds 0.65 held 0.67 hits None | (health OR healthcare)
| configuration | seed recall | held-out recall | OpenAlex held-out recall | median OpenAlex hits | single-block queries |
|---|---|---|---|---|---|
| 3b_1m_plus_fulltext | 0.73 | 0.69 | nan | nan | 23/24 |
| 4a_w0.05 | 0.72 | 0.67 | nan | nan | 23/24 |
| 4b_w0.15 | 0.73 | 0.62 | nan | nan | 23/24 |
| 4c_w0.35 | 0.73 | 0.63 | nan | nan | 23/24 |
| 4d_w0.70 | 0.73 | 0.65 | nan | nan | 23/24 |

### Full Thesauri Reference (`04_synonym_training_full.json` — CAUTION: includes 70% seen train concepts)
STW (economics): 13763 labels, 2500 queries
ELSST (social sciences): 6254 labels, 2500 queries
UNESCO (culture, history, education, social and human sciences): 7451 labels, 2500 queries
EuroVoc (law, politics, EU policy): 17298 labels, 2500 queries
MeSH F/I/K (psychology, social phenomena, humanities): 5945 labels, 2500 queries
Complexity science (hand-made OR-sets): 172 labels, 170 queries
MeSH C (diseases): 17276 labels, 2500 queries
MeSH E+G (techniques, processes): 15072 labels, 2500 queries
MRR / recall@10

| model | STW | ELSST | UNESCO | EuroVoc | MeSH F/I/K | Complexity science | MeSH C | MeSH E+G | core mean (6) |
|---|---|---|---|---|---|---|---|---|---|
| scholar | 0.547 / 0.77 | 0.592 / 0.83 | 0.543 / 0.82 | 0.567 / 0.76 | 0.732 / 0.86 | 0.770 / 0.89 | 0.733 / 0.85 | 0.764 / 0.89 | 0.625 / 0.82 |
| 3b_1m_plus_fulltext | 0.558 / 0.78 | 0.611 / 0.84 | 0.565 / 0.83 | 0.589 / 0.77 | 0.740 / 0.87 | 0.761 / 0.89 | 0.743 / 0.85 | 0.768 / 0.89 | 0.637 / 0.83 |
| 4a_w0.05 | 0.702 / 0.90 | 0.774 / 0.95 | 0.738 / 0.94 | 0.741 / 0.91 | 0.852 / 0.95 | 0.767 / 0.91 | 0.749 / 0.85 | 0.769 / 0.90 | 0.762 / 0.93 |
| 4b_w0.15 | 0.735 / 0.92 | 0.804 / 0.95 | 0.769 / 0.94 | 0.768 / 0.93 | 0.869 / 0.95 | 0.775 / 0.91 | 0.749 / 0.85 | 0.770 / 0.90 | 0.787 / 0.93 |
| 4c_w0.35 | 0.752 / 0.92 | 0.825 / 0.96 | 0.790 / 0.94 | 0.789 / 0.93 | 0.878 / 0.96 | 0.778 / 0.91 | 0.749 / 0.85 | 0.767 / 0.90 | 0.802 / 0.94 |
| 4d_w0.70 | 0.764 / 0.93 | 0.831 / 0.96 | 0.800 / 0.94 | 0.801 / 0.93 | 0.881 / 0.95 | 0.774 / 0.89 | 0.746 / 0.86 | 0.767 / 0.89 | 0.809 / 0.93 |

Step 4 winner: `4b_w0.15` (`syn_weight=0.15`, held-out split core mean MRR = `0.651`).

## Step 5 — Larger Dimensions (256 vs 512)
| Model | Dim | PCA Variance | `model.safetensors` MB | `gnn_molecules.bib` (200 seeds) CLI s |
|---|---:|---:|---:|---:|
| 3b_1m_plus_fulltext | 256 | 0.8388 | 44.20 | 2.20 |
| 5a_512d_distill | 512 | 0.9704 | 88.40 | 2.19 |
| 4b_w0.15 | 256 | 0.8388 | 44.20 | 2.12 |
| 5b_512d_syn | 512 | 0.9704 | 88.40 | 2.24 |

### Held-Out Test Split (`05_larger_dimensions_split.json`)
STW (economics): 13763 labels, 2500 queries
ELSST (social sciences): 6254 labels, 1135 queries
UNESCO (culture, history, education, social and human sciences): 7451 labels, 1311 queries
EuroVoc (law, politics, EU policy): 17298 labels, 2500 queries
MeSH F/I/K (psychology, social phenomena, humanities): 5945 labels, 1541 queries
Complexity science (hand-made OR-sets): 172 labels, 170 queries
MeSH C (diseases): 17276 labels, 2500 queries
MeSH E+G (techniques, processes): 15072 labels, 2500 queries
MRR / recall@10

| model | STW | ELSST | UNESCO | EuroVoc | MeSH F/I/K | Complexity science | MeSH C | MeSH E+G | core mean (6) |
|---|---|---|---|---|---|---|---|---|---|
| scholar | 0.559 / 0.77 | 0.603 / 0.84 | 0.526 / 0.78 | 0.581 / 0.77 | 0.716 / 0.86 | 0.770 / 0.89 | 0.732 / 0.84 | 0.762 / 0.89 | 0.626 / 0.82 |
| 3b_1m_plus_fulltext | 0.574 / 0.78 | 0.622 / 0.86 | 0.556 / 0.80 | 0.599 / 0.78 | 0.719 / 0.87 | 0.761 / 0.89 | 0.736 / 0.85 | 0.769 / 0.90 | 0.638 / 0.83 |
| 5a_512d_distill | 0.568 / 0.78 | 0.617 / 0.85 | 0.557 / 0.80 | 0.593 / 0.78 | 0.717 / 0.87 | 0.764 / 0.90 | 0.742 / 0.85 | 0.770 / 0.90 | 0.636 / 0.83 |
| 4b_w0.15 | 0.581 / 0.79 | 0.649 / 0.86 | 0.579 / 0.81 | 0.617 / 0.80 | 0.727 / 0.87 | 0.775 / 0.90 | 0.744 / 0.85 | 0.771 / 0.90 | 0.655 / 0.84 |
| 5b_512d_syn | 0.575 / 0.79 | 0.642 / 0.86 | 0.576 / 0.81 | 0.613 / 0.80 | 0.732 / 0.87 | 0.779 / 0.90 | 0.746 / 0.85 | 0.771 / 0.90 | 0.653 / 0.84 |

### Full Thesauri (Distill-Only Comparison, `05_larger_dimensions_full_distill.json`)
STW (economics): 13763 labels, 2500 queries
ELSST (social sciences): 6254 labels, 2500 queries
UNESCO (culture, history, education, social and human sciences): 7451 labels, 2500 queries
EuroVoc (law, politics, EU policy): 17298 labels, 2500 queries
MeSH F/I/K (psychology, social phenomena, humanities): 5945 labels, 2500 queries
Complexity science (hand-made OR-sets): 172 labels, 170 queries
MeSH C (diseases): 17276 labels, 2500 queries
MeSH E+G (techniques, processes): 15072 labels, 2500 queries
MRR / recall@10

| model | STW | ELSST | UNESCO | EuroVoc | MeSH F/I/K | Complexity science | MeSH C | MeSH E+G | core mean (6) |
|---|---|---|---|---|---|---|---|---|---|
| scholar | 0.547 / 0.77 | 0.592 / 0.83 | 0.543 / 0.82 | 0.567 / 0.76 | 0.727 / 0.86 | 0.770 / 0.89 | 0.732 / 0.84 | 0.762 / 0.89 | 0.625 / 0.82 |
| 3b_1m_plus_fulltext | 0.560 / 0.78 | 0.611 / 0.85 | 0.565 / 0.84 | 0.590 / 0.77 | 0.733 / 0.87 | 0.761 / 0.89 | 0.736 / 0.85 | 0.769 / 0.90 | 0.637 / 0.83 |
| 5a_512d_distill | 0.552 / 0.77 | 0.606 / 0.85 | 0.557 / 0.83 | 0.588 / 0.77 | 0.733 / 0.87 | 0.764 / 0.90 | 0.742 / 0.85 | 0.770 / 0.90 | 0.633 / 0.83 |

### 24-Review End-to-End Search Benchmark (`05_larger_dimensions_search.json`)
3b_1m_plus_fulltext | sociology: social capital and community resilience | seeds 0.86 held 0.77 hits None | (community OR communities OR collective OR "informal social")
3b_1m_plus_fulltext | politics: affective polarization | seeds 0.68 held 0.49 hits None | (party OR parties OR members OR member)
3b_1m_plus_fulltext | politics: causes of populism | seeds 0.92 held 0.83 hits None | (political OR democracy OR democracies OR parties OR party OR politics OR politicians)
3b_1m_plus_fulltext | economics: microfinance institutions | seeds 0.93 held 0.88 hits None | (microfinance OR MFIs OR MFI OR india)
3b_1m_plus_fulltext | economics: minimum wage and inequality | seeds 0.88 held 0.59 hits None | ("minimum wage" OR "minimum wages" OR NMW) AND (inequality OR distribution OR distributions OR gap OR gaps OR differenti
3b_1m_plus_fulltext | law: legal consciousness | seeds 0.87 held 0.75 hits None | (legal OR examining)
3b_1m_plus_fulltext | law: restorative justice | seeds 0.67 held 0.58 hits None | ("restorative justice" OR restoration)
3b_1m_plus_fulltext | psychology: loneliness interventions | seeds 0.77 held 0.74 hits None | (loneliness OR scale OR scales)
3b_1m_plus_fulltext | psychology: mindsets | seeds 0.53 held 0.32 hits None | (implications OR avenues OR significance)
3b_1m_plus_fulltext | anthropology: digital ethnography | seeds 0.70 held 0.63 hits None | (technologies OR technology OR communication OR communications OR power OR "social networking" OR technological OR "inst
3b_1m_plus_fulltext | anthropology: indigenous knowledge and adaptation | seeds 0.65 held 0.76 hits None | ("climate change" OR "climate risks" OR "local adaptation")
3b_1m_plus_fulltext | history: historiography of human rights | seeds 0.70 held 0.77 hits None | (rights OR right OR law)
3b_1m_plus_fulltext | history: social memory studies | seeds 0.82 held 0.81 hits None | (history OR historical OR past OR pasts OR museum OR museums)
3b_1m_plus_fulltext | urban studies: gentrification and inequality | seeds 0.74 held 0.59 hits None | (gentrification)
3b_1m_plus_fulltext | urban studies: green gentrification | seeds 0.75 held 0.52 hits None | (gentrification)
3b_1m_plus_fulltext | gender studies: intersectionality | seeds 0.68 held 0.94 hits None | (intersectionality OR intersectional OR feminism)
3b_1m_plus_fulltext | education: flipped classroom | seeds 0.80 held 0.87 hits None | (students OR student OR education OR "active learning" OR "statistical power")
3b_1m_plus_fulltext | complexity: opinion dynamics | seeds 0.55 held 0.74 hits None | (opinion OR opinions OR dynamics OR DYNAMIC)
3b_1m_plus_fulltext | complexity: critical transitions | seeds 0.50 held 0.89 hits None | (shifts OR shift OR resilience OR transitions OR transition)
3b_1m_plus_fulltext | complexity: resilience indicators | seeds 0.68 held 0.72 hits None | (transitions OR transition OR "regime shifts" OR "regime shift" OR slowing)
3b_1m_plus_fulltext | complexity: social-ecological systems | seeds 0.65 held 0.64 hits None | (social OR political OR "complex adaptive")
3b_1m_plus_fulltext | complexity: cumulative cultural evolution | seeds 0.84 held 0.80 hits None | (cultural OR culture OR cultures OR genetic)
3b_1m_plus_fulltext | complexity: agent-based computational sociology | seeds 0.85 held 0.56 hits None | (simulation OR simulations OR computer OR computers OR dynamical)
3b_1m_plus_fulltext | complexity: systems thinking in public health | seeds 0.61 held 0.52 hits None | (intervention OR interventions OR prevention OR initiatives OR initiative OR program OR programs OR interacting)
5a_512d_distill | sociology: social capital and community resilience | seeds 0.86 held 0.77 hits None | (community OR communities OR collective OR "informal social")
5a_512d_distill | politics: affective polarization | seeds 0.68 held 0.49 hits None | (party OR parties OR members OR member)
5a_512d_distill | politics: causes of populism | seeds 0.92 held 0.83 hits None | (political OR democracy OR democracies OR parties OR party OR politics OR politicians)
5a_512d_distill | economics: microfinance institutions | seeds 0.93 held 0.88 hits None | (microfinance OR MFIs OR MFI OR india)
5a_512d_distill | economics: minimum wage and inequality | seeds 0.81 held 0.56 hits None | ("minimum wage" OR "minimum wages" OR NMW) AND (inequality OR distribution OR distributions OR "hourly wages" OR "hourly
5a_512d_distill | law: legal consciousness | seeds 0.87 held 0.75 hits None | (legal OR examining)
5a_512d_distill | law: restorative justice | seeds 0.67 held 0.58 hits None | ("restorative justice" OR restoration)
5a_512d_distill | psychology: loneliness interventions | seeds 0.79 held 0.74 hits None | (loneliness OR scale OR scales OR "depressive symptomatology")
5a_512d_distill | psychology: mindsets | seeds 0.53 held 0.32 hits None | (implications OR avenues OR significance)
5a_512d_distill | anthropology: digital ethnography | seeds 0.70 held 0.63 hits None | (technologies OR technology OR communication OR communications OR power OR "social networking" OR technological OR "inst
5a_512d_distill | anthropology: indigenous knowledge and adaptation | seeds 0.65 held 0.76 hits None | ("climate change" OR "climate risks" OR "local adaptation")
5a_512d_distill | history: historiography of human rights | seeds 0.70 held 0.77 hits None | (rights OR right OR law OR slavery)
5a_512d_distill | history: social memory studies | seeds 0.82 held 0.81 hits None | (history OR historical OR past OR pasts OR museum OR museums)
5a_512d_distill | urban studies: gentrification and inequality | seeds 0.74 held 0.59 hits None | (gentrification)
5a_512d_distill | urban studies: green gentrification | seeds 0.75 held 0.52 hits None | (gentrification)
5a_512d_distill | gender studies: intersectionality | seeds 0.68 held 0.94 hits None | (intersectionality OR intersectional OR feminism)
5a_512d_distill | education: flipped classroom | seeds 0.80 held 0.87 hits None | (students OR student OR education OR "active learning" OR "statistical power")
5a_512d_distill | complexity: opinion dynamics | seeds 0.55 held 0.74 hits None | (opinion OR opinions OR dynamics OR DYNAMIC)
5a_512d_distill | complexity: critical transitions | seeds 0.50 held 0.89 hits None | (shifts OR shift OR resilience OR transitions OR transition)
5a_512d_distill | complexity: resilience indicators | seeds 0.68 held 0.72 hits None | (transitions OR transition OR "regime shifts" OR "regime shift" OR slowing)
5a_512d_distill | complexity: social-ecological systems | seeds 0.65 held 0.64 hits None | (social OR political OR "complex adaptive")
5a_512d_distill | complexity: cumulative cultural evolution | seeds 0.89 held 0.77 hits None | (evolution OR "cumulative culture" OR adaptation OR "cultural traits" OR genetic)
5a_512d_distill | complexity: agent-based computational sociology | seeds 0.85 held 0.56 hits None | (simulation OR simulations OR computer OR computers OR dynamical)
5a_512d_distill | complexity: systems thinking in public health | seeds 0.71 held 0.58 hits None | (complex OR "systems thinking" OR high)
4b_w0.15 | sociology: social capital and community resilience | seeds 0.82 held 0.77 hits None | (community OR communities OR collective)
4b_w0.15 | politics: affective polarization | seeds 0.81 held 0.71 hits None | (partisan OR partisans OR party OR parties OR members OR member)
4b_w0.15 | politics: causes of populism | seeds 0.69 held 0.52 hits None | (political OR "party competition" OR "populist right")
4b_w0.15 | economics: microfinance institutions | seeds 0.93 held 0.88 hits None | (microfinance OR MFIs OR MFI OR india)
4b_w0.15 | economics: minimum wage and inequality | seeds 0.81 held 0.48 hits None | ("minimum wage" OR "minimum wages" OR NMW) AND (inequality OR differential OR differentials OR disparities OR convergenc
4b_w0.15 | law: legal consciousness | seeds 0.87 held 0.75 hits None | (legal OR examining)
4b_w0.15 | law: restorative justice | seeds 0.75 held 0.62 hits None | (offenders OR offender OR victim OR victims OR VOM)
4b_w0.15 | psychology: loneliness interventions | seeds 0.79 held 0.74 hits None | (loneliness OR scale OR scales OR "depressive symptomatology")
4b_w0.15 | psychology: mindsets | seeds 0.53 held 0.32 hits None | (implications OR avenues OR significance)
4b_w0.15 | anthropology: digital ethnography | seeds 0.63 held 0.52 hits None | (social OR public OR publics)
4b_w0.15 | anthropology: indigenous knowledge and adaptation | seeds 0.65 held 0.76 hits None | ("climate change" OR "climate risks" OR "local adaptation")
4b_w0.15 | history: historiography of human rights | seeds 0.65 held 0.46 hits None | (world OR countries OR "international human rights" OR global OR disaster OR disasters)
4b_w0.15 | history: social memory studies | seeds 0.77 held 0.81 hits None | (history OR historical OR past OR pasts OR revolution OR revolutions)
4b_w0.15 | urban studies: gentrification and inequality | seeds 0.78 held 0.70 hits None | (gentrification OR residential)
4b_w0.15 | urban studies: green gentrification | seeds 0.75 held 0.52 hits None | (gentrification)
4b_w0.15 | gender studies: intersectionality | seeds 0.68 held 0.94 hits None | (intersectionality OR intersectional OR feminism)
4b_w0.15 | education: flipped classroom | seeds 0.65 held 0.30 hits None | (difference OR differences OR standard OR standards OR "effect sizes" OR "effect size")
4b_w0.15 | complexity: opinion dynamics | seeds 0.45 held 0.59 hits None | (opinion OR opinions)
4b_w0.15 | complexity: critical transitions | seeds 0.67 held 0.33 hits None | (ecological OR biological OR trophic OR "mutualistic networks")
4b_w0.15 | complexity: resilience indicators | seeds 0.68 held 0.72 hits None | (transitions OR transition OR "regime shifts" OR "regime shift" OR slowing)
4b_w0.15 | complexity: social-ecological systems | seeds 0.61 held 0.64 hits None | (social OR "complex adaptive")
4b_w0.15 | complexity: cumulative cultural evolution | seeds 0.89 held 0.77 hits None | (evolution OR "cumulative culture" OR adaptation OR "cultural traits" OR genetic)
4b_w0.15 | complexity: agent-based computational sociology | seeds 0.85 held 0.56 hits None | (simulation OR simulations OR computer OR computers OR dynamical)
4b_w0.15 | complexity: systems thinking in public health | seeds 0.65 held 0.67 hits None | (health OR healthcare)
5b_512d_syn | sociology: social capital and community resilience | seeds 0.82 held 0.77 hits None | (community OR communities OR collective)
5b_512d_syn | politics: affective polarization | seeds 0.81 held 0.71 hits None | (partisan OR partisans OR party OR parties OR members OR member)
5b_512d_syn | politics: causes of populism | seeds 0.67 held 0.52 hits None | (political OR "party competition")
5b_512d_syn | economics: microfinance institutions | seeds 0.93 held 0.87 hits None | (microfinance OR MFIs OR MFI)
5b_512d_syn | economics: minimum wage and inequality | seeds 0.81 held 0.52 hits None | ("minimum wage" OR "minimum wages" OR NMW) AND (inequality OR gap OR gaps OR differential OR differentials OR disparitie
5b_512d_syn | law: legal consciousness | seeds 0.87 held 0.75 hits None | (legal OR examining)
5b_512d_syn | law: restorative justice | seeds 0.75 held 0.62 hits None | (offenders OR offender OR victim OR victims OR VOM)
5b_512d_syn | psychology: loneliness interventions | seeds 0.79 held 0.74 hits None | (loneliness OR scale OR scales OR "depressive symptomatology")
5b_512d_syn | psychology: mindsets | seeds 0.53 held 0.32 hits None | (implications OR avenues OR significance)
5b_512d_syn | anthropology: digital ethnography | seeds 0.63 held 0.52 hits None | (social OR public OR publics)
5b_512d_syn | anthropology: indigenous knowledge and adaptation | seeds 0.65 held 0.76 hits None | ("climate change" OR "climate risks" OR "local adaptation")
5b_512d_syn | history: historiography of human rights | seeds 0.65 held 0.46 hits None | (world OR countries OR "international human rights" OR global OR disaster OR disasters)
5b_512d_syn | history: social memory studies | seeds 0.77 held 0.81 hits None | (history OR historical OR past OR pasts OR revolution OR revolutions)
5b_512d_syn | urban studies: gentrification and inequality | seeds 0.78 held 0.70 hits None | (gentrification OR residential)
5b_512d_syn | urban studies: green gentrification | seeds 0.75 held 0.52 hits None | (gentrification)
5b_512d_syn | gender studies: intersectionality | seeds 0.68 held 0.94 hits None | (intersectionality OR intersectional OR feminism)
5b_512d_syn | education: flipped classroom | seeds 0.65 held 0.30 hits None | (difference OR differences OR standard OR standards OR "effect sizes" OR "effect size")
5b_512d_syn | complexity: opinion dynamics | seeds 0.52 held 0.35 hits None | (market OR markets OR financial OR "ising model" OR investor OR investors)
5b_512d_syn | complexity: critical transitions | seeds 0.50 held 0.89 hits None | (shifts OR shift OR resilience OR transitions OR transition)
5b_512d_syn | complexity: resilience indicators | seeds 0.68 held 0.72 hits None | (transitions OR transition OR "regime shifts" OR "regime shift" OR slowing)
5b_512d_syn | complexity: social-ecological systems | seeds 0.61 held 0.64 hits None | (social OR "complex adaptive")
5b_512d_syn | complexity: cumulative cultural evolution | seeds 0.89 held 0.77 hits None | (evolution OR "cumulative culture" OR adaptation OR "cultural traits" OR genetic)
5b_512d_syn | complexity: agent-based computational sociology | seeds 0.85 held 0.56 hits None | (simulation OR simulations OR computer OR computers OR dynamical)
5b_512d_syn | complexity: systems thinking in public health | seeds 0.65 held 0.67 hits None | (health OR healthcare)
downloading https://huggingface.co/minishlab/potion-science-8M/resolve/b186d1c45c8205d552a00f7a0979896ca2dc9e87/tokenizer.json
downloading https://huggingface.co/minishlab/potion-science-8M/resolve/b186d1c45c8205d552a00f7a0979896ca2dc9e87/model.safetensors
downloading https://huggingface.co/minishlab/potion-base-8M/resolve/bf8b056651a2c21b8d2565580b8569da283cab23/tokenizer.json
downloading https://huggingface.co/minishlab/potion-base-8M/resolve/bf8b056651a2c21b8d2565580b8569da283cab23/model.safetensors
default_256d_syn | sociology: social capital and community resilience | seeds 0.82 held 0.77 hits None | (community OR communities OR collective)
default_256d_syn | politics: affective polarization | seeds 0.68 held 0.74 hits None | (partisan OR partisans OR polarization OR partisanship)
default_256d_syn | politics: causes of populism | seeds 0.81 held 0.66 hits None | (political OR politics OR "party competition" OR "right parties" OR "right party")
default_256d_syn | economics: microfinance institutions | seeds 0.93 held 0.87 hits None | (microfinance OR MFIs OR MFI)
default_256d_syn | economics: minimum wage and inequality | seeds 0.81 held 0.48 hits None | ("minimum wage" OR "minimum wages" OR NMW OR "low-wage") AND (employment OR workers OR employees OR job OR jobs)
default_256d_syn | law: legal consciousness | seeds 0.88 held 0.75 hits None | (legal OR "court system")
default_256d_syn | law: restorative justice | seeds 0.75 held 0.58 hits None | (restorative OR "justice system" OR "justice systems")
default_256d_syn | psychology: loneliness interventions | seeds 0.75 held 0.79 hits None | (loneliness OR lonely)
default_256d_syn | psychology: mindsets | seeds 0.60 held 0.30 hits None | (implications OR hypothetical OR interpretations OR significance OR threat OR threats)
default_256d_syn | anthropology: digital ethnography | seeds 0.77 held 0.67 hits None | (social OR community OR communities OR public OR publics OR society OR societies OR facebook)
default_256d_syn | anthropology: indigenous knowledge and adaptation | seeds 0.65 held 0.76 hits None | ("climate change" OR "climate risks" OR "local adaptation")
default_256d_syn | history: historiography of human rights | seeds 0.70 held 0.69 hits None | (rights OR right OR freedom OR freedoms)
default_256d_syn | history: social memory studies | seeds 0.82 held 0.89 hits None | (history OR century OR centuries OR historical OR past OR pasts)
default_256d_syn | urban studies: gentrification and inequality | seeds 0.74 held 0.59 hits None | (gentrification)
default_256d_syn | urban studies: green gentrification | seeds 0.75 held 0.52 hits None | (gentrification OR gentrifying)
default_256d_syn | gender studies: intersectionality | seeds 0.68 held 0.94 hits None | (intersectionality OR intersectional OR intersections OR intersection)
default_256d_syn | education: flipped classroom | seeds 0.65 held 0.30 hits None | (difference OR differences OR standard OR standards OR mean OR means)
default_256d_syn | complexity: opinion dynamics | seeds 0.55 held 0.38 hits None | (market OR markets OR financial OR ising OR investor OR investors)
default_256d_syn | complexity: critical transitions | seeds 0.61 held 0.56 hits None | (detect OR detects OR "early warning signal" OR "early warning signals" OR predicting OR threshold OR thresholds OR dete
default_256d_syn | complexity: resilience indicators | seeds 0.82 held 0.78 hits None | (ecosystems OR ecosystem OR ecological OR environmental OR "climate models" OR ecology OR "fisheries model" OR "fishery 
default_256d_syn | complexity: social-ecological systems | seeds 0.74 held 0.75 hits None | (social OR "ecosystem services" OR people OR society OR societies OR community OR communities)
default_256d_syn | complexity: cumulative cultural evolution | seeds 0.79 held 0.77 hits None | (cultural OR culture OR cultures)
default_256d_syn | complexity: agent-based computational sociology | seeds 0.85 held 0.56 hits None | (simulation OR simulations OR computer OR computers OR dynamical)
default_256d_syn | complexity: systems thinking in public health | seeds 0.74 held 0.58 hits None | (complex OR complexity OR high OR systematic OR "systems science" OR central)
default_512d_syn | sociology: social capital and community resilience | seeds 0.82 held 0.77 hits None | (community OR communities OR collective)
default_512d_syn | politics: affective polarization | seeds 0.68 held 0.74 hits None | (partisan OR partisans OR polarization OR partisanship)
default_512d_syn | politics: causes of populism | seeds 0.81 held 0.66 hits None | (political OR politics OR "party competition" OR "right parties" OR "right party")
default_512d_syn | economics: microfinance institutions | seeds 0.93 held 0.87 hits None | (microfinance OR MFIs OR MFI)
default_512d_syn | economics: minimum wage and inequality | seeds 0.81 held 0.48 hits None | ("minimum wage" OR "minimum wages" OR NMW OR "low-wage") AND (employment OR workers OR employees OR job OR jobs)
default_512d_syn | law: legal consciousness | seeds 0.88 held 0.75 hits None | (legal OR "court system")
default_512d_syn | law: restorative justice | seeds 0.75 held 0.58 hits None | (restorative OR "justice system" OR "justice systems" OR restoration)
default_512d_syn | psychology: loneliness interventions | seeds 0.75 held 0.79 hits None | (loneliness OR lonely)
default_512d_syn | psychology: mindsets | seeds 0.60 held 0.30 hits None | (implications OR hypothetical OR interpretations OR significance OR threat OR threats)
default_512d_syn | anthropology: digital ethnography | seeds 0.77 held 0.67 hits None | (social OR community OR communities OR public OR publics OR society OR societies OR facebook)
default_512d_syn | anthropology: indigenous knowledge and adaptation | seeds 0.65 held 0.76 hits None | ("climate change" OR "climate risks" OR "local adaptation")
default_512d_syn | history: historiography of human rights | seeds 0.70 held 0.69 hits None | (rights OR right OR freedom OR freedoms)
default_512d_syn | history: social memory studies | seeds 0.82 held 0.89 hits None | (history OR century OR centuries OR historical OR past OR pasts)
default_512d_syn | urban studies: gentrification and inequality | seeds 0.74 held 0.59 hits None | (gentrification)
default_512d_syn | urban studies: green gentrification | seeds 0.75 held 0.52 hits None | (gentrification OR gentrifying)
default_512d_syn | gender studies: intersectionality | seeds 0.68 held 0.94 hits None | (intersectionality OR intersectional OR intersections OR intersection)
default_512d_syn | education: flipped classroom | seeds 0.65 held 0.30 hits None | (difference OR differences OR standard OR standards OR mean OR means OR example OR examples)
default_512d_syn | complexity: opinion dynamics | seeds 0.55 held 0.38 hits None | (market OR markets OR financial OR ising OR investor OR investors)
default_512d_syn | complexity: critical transitions | seeds 0.61 held 0.56 hits None | (detect OR detects OR "early warning signal" OR "early warning signals" OR predicting OR threshold OR thresholds OR dete
default_512d_syn | complexity: resilience indicators | seeds 0.82 held 0.78 hits None | (ecosystems OR ecosystem OR ecological OR environmental OR "climate models" OR ecology OR "fisheries model" OR "fishery 
default_512d_syn | complexity: social-ecological systems | seeds 0.74 held 0.75 hits None | (social OR "ecosystem services" OR people OR society OR societies OR community OR communities)
default_512d_syn | complexity: cumulative cultural evolution | seeds 0.79 held 0.77 hits None | (cultural OR culture OR cultures)
default_512d_syn | complexity: agent-based computational sociology | seeds 0.85 held 0.56 hits None | (simulation OR simulations OR computer OR computers OR dynamical)
default_512d_syn | complexity: systems thinking in public health | seeds 0.74 held 0.55 hits None | (intervention OR interventions OR prevention OR effectiveness OR initiatives OR initiative OR program OR programs OR tre
| configuration | seed recall | held-out recall | OpenAlex held-out recall | median OpenAlex hits | single-block queries |
|---|---|---|---|---|---|
| 3b_1m_plus_fulltext | 0.73 | 0.70 | nan | nan | 23/24 |
| 5a_512d_distill | 0.74 | 0.70 | nan | nan | 23/24 |
| 4b_w0.15 | 0.72 | 0.63 | nan | nan | 23/24 |
| 5b_512d_syn | 0.72 | 0.64 | nan | nan | 23/24 |
| default_256d_syn | 0.75 | 0.65 | nan | nan | 23/24 |
| default_512d_syn | 0.75 | 0.65 | nan | nan | 23/24 |

Static model selected for shipping (`256d` preferred unless `512d` adds >= +0.008 MRR and < 95 MB): `4b_w0.15` (256d, 44.2 MB).

## Step 6 — Two-Stage Transformer Reranking & Deterministic Prototypes

### 6a. Two-Stage Reranking (Stage-1 Static -> Stage-2 Transformer) — Held-Out Split
| method | STW | ELSST | UNESCO | EuroVoc | MeSH F/I/K | Complexity science | MeSH C | MeSH E+G | core mean (6) |
|---|---|---|---|---|---|---|---|---|---|
| static (4b_w0.15) | 0.581 / 0.79 | 0.649 / 0.86 | 0.579 / 0.81 | 0.617 / 0.80 | 0.727 / 0.87 | 0.775 / 0.90 | 0.744 / 0.85 | 0.771 / 0.90 | 0.655 / 0.84 |
| bge-small-en-v1.5@K20 | 0.628 / 0.80 | 0.688 / 0.88 | 0.605 / 0.82 | 0.638 / 0.81 | 0.757 / 0.88 | 0.779 / 0.89 | 0.754 / 0.86 | 0.788 / 0.90 | 0.683 / 0.85 |
| bge-small-en-v1.5@K20+blend0.2 | 0.630 / 0.81 | 0.701 / 0.89 | 0.625 / 0.83 | 0.652 / 0.81 | 0.758 / 0.89 | 0.776 / 0.90 | 0.760 / 0.86 | 0.798 / 0.90 | 0.690 / 0.85 |
| bge-small-en-v1.5@K50 | 0.631 / 0.81 | 0.692 / 0.89 | 0.608 / 0.82 | 0.640 / 0.81 | 0.757 / 0.89 | 0.779 / 0.90 | 0.755 / 0.86 | 0.789 / 0.91 | 0.684 / 0.85 |
| bge-small-en-v1.5@K50+blend0.2 | 0.634 / 0.82 | 0.706 / 0.90 | 0.627 / 0.83 | 0.656 / 0.83 | 0.761 / 0.89 | 0.776 / 0.89 | 0.763 / 0.87 | 0.801 / 0.91 | 0.693 / 0.86 |
| bge-small-en-v1.5@K100 | 0.631 / 0.81 | 0.694 / 0.90 | 0.607 / 0.82 | 0.639 / 0.81 | 0.758 / 0.89 | 0.778 / 0.89 | 0.755 / 0.86 | 0.790 / 0.90 | 0.684 / 0.85 |
| bge-small-en-v1.5@K100+blend0.2 | 0.635 / 0.82 | 0.710 / 0.90 | 0.628 / 0.84 | 0.656 / 0.83 | 0.763 / 0.90 | 0.776 / 0.89 | 0.764 / 0.87 | 0.802 / 0.91 | 0.695 / 0.86 |
| bge-small-en-v1.5@K200 | 0.630 / 0.81 | 0.694 / 0.90 | 0.608 / 0.82 | 0.638 / 0.81 | 0.758 / 0.89 | 0.778 / 0.89 | 0.755 / 0.86 | 0.789 / 0.91 | 0.684 / 0.85 |
| bge-small-en-v1.5@K200+blend0.2 | 0.635 / 0.82 | 0.712 / 0.91 | 0.628 / 0.84 | 0.656 / 0.83 | 0.763 / 0.90 | 0.776 / 0.89 | 0.764 / 0.87 | 0.802 / 0.91 | 0.695 / 0.86 |
| bge-base-en-v1.5@K20 | 0.651 / 0.82 | 0.716 / 0.89 | 0.643 / 0.84 | 0.664 / 0.82 | 0.779 / 0.89 | 0.798 / 0.91 | 0.771 / 0.86 | 0.813 / 0.91 | 0.708 / 0.86 |
| bge-base-en-v1.5@K20+blend0.2 | 0.649 / 0.82 | 0.724 / 0.89 | 0.648 / 0.84 | 0.668 / 0.82 | 0.783 / 0.89 | 0.800 / 0.91 | 0.776 / 0.86 | 0.813 / 0.91 | 0.712 / 0.86 |
| bge-base-en-v1.5@K50 | 0.656 / 0.83 | 0.721 / 0.90 | 0.647 / 0.85 | 0.669 / 0.83 | 0.782 / 0.90 | 0.804 / 0.92 | 0.774 / 0.87 | 0.815 / 0.92 | 0.713 / 0.87 |
| bge-base-en-v1.5@K50+blend0.2 | 0.655 / 0.84 | 0.729 / 0.91 | 0.654 / 0.86 | 0.673 / 0.84 | 0.786 / 0.90 | 0.802 / 0.91 | 0.781 / 0.87 | 0.816 / 0.92 | 0.716 / 0.88 |
| bge-base-en-v1.5@K100 | 0.657 / 0.83 | 0.726 / 0.91 | 0.649 / 0.85 | 0.669 / 0.83 | 0.785 / 0.91 | 0.805 / 0.92 | 0.777 / 0.87 | 0.819 / 0.92 | 0.715 / 0.88 |
| bge-base-en-v1.5@K100+blend0.2 | 0.656 / 0.84 | 0.734 / 0.92 | 0.655 / 0.86 | 0.675 / 0.84 | 0.789 / 0.91 | 0.802 / 0.91 | 0.783 / 0.88 | 0.818 / 0.92 | 0.719 / 0.88 |
| bge-base-en-v1.5@K200 | 0.658 / 0.83 | 0.727 / 0.92 | 0.652 / 0.86 | 0.670 / 0.84 | 0.786 / 0.91 | 0.804 / 0.92 | 0.777 / 0.87 | 0.820 / 0.93 | 0.716 / 0.88 |
| bge-base-en-v1.5@K200+blend0.2 | 0.658 / 0.84 | 0.735 / 0.92 | 0.657 / 0.87 | 0.676 / 0.84 | 0.790 / 0.91 | 0.802 / 0.91 | 0.784 / 0.88 | 0.819 / 0.93 | 0.720 / 0.88 |
| bge-large-en-v1.5@K20 | 0.665 / 0.82 | 0.742 / 0.89 | 0.655 / 0.85 | 0.674 / 0.82 | 0.776 / 0.89 | 0.798 / 0.90 | 0.771 / 0.86 | 0.815 / 0.91 | 0.718 / 0.86 |
| bge-large-en-v1.5@K20+blend0.2 | 0.668 / 0.82 | 0.743 / 0.90 | 0.662 / 0.85 | 0.680 / 0.82 | 0.780 / 0.89 | 0.794 / 0.90 | 0.779 / 0.87 | 0.817 / 0.91 | 0.721 / 0.86 |
| bge-large-en-v1.5@K50 | 0.672 / 0.84 | 0.752 / 0.91 | 0.660 / 0.87 | 0.681 / 0.83 | 0.780 / 0.89 | 0.799 / 0.92 | 0.773 / 0.87 | 0.817 / 0.92 | 0.724 / 0.88 |
| bge-large-en-v1.5@K50+blend0.2 | 0.675 / 0.84 | 0.752 / 0.92 | 0.669 / 0.87 | 0.687 / 0.84 | 0.786 / 0.90 | 0.795 / 0.91 | 0.782 / 0.88 | 0.821 / 0.92 | 0.727 / 0.88 |
| bge-large-en-v1.5@K100 | 0.675 / 0.84 | 0.756 / 0.92 | 0.662 / 0.87 | 0.681 / 0.84 | 0.783 / 0.90 | 0.798 / 0.92 | 0.775 / 0.87 | 0.820 / 0.92 | 0.726 / 0.88 |
| bge-large-en-v1.5@K100+blend0.2 | 0.678 / 0.85 | 0.755 / 0.93 | 0.671 / 0.88 | 0.688 / 0.84 | 0.790 / 0.91 | 0.795 / 0.91 | 0.783 / 0.88 | 0.823 / 0.93 | 0.730 / 0.89 |
| bge-large-en-v1.5@K200 | 0.677 / 0.84 | 0.757 / 0.92 | 0.664 / 0.87 | 0.684 / 0.84 | 0.786 / 0.90 | 0.804 / 0.92 | 0.775 / 0.88 | 0.821 / 0.92 | 0.728 / 0.88 |
| bge-large-en-v1.5@K200+blend0.2 | 0.680 / 0.85 | 0.756 / 0.93 | 0.673 / 0.88 | 0.689 / 0.85 | 0.791 / 0.91 | 0.796 / 0.91 | 0.784 / 0.88 | 0.824 / 0.93 | 0.731 / 0.89 |
| mxbai-embed-large-v1@K20 | 0.667 / 0.82 | 0.746 / 0.90 | 0.665 / 0.85 | 0.677 / 0.82 | 0.781 / 0.89 | 0.802 / 0.90 | 0.776 / 0.87 | 0.818 / 0.91 | 0.723 / 0.86 |
| mxbai-embed-large-v1@K20+blend0.2 | 0.668 / 0.82 | 0.746 / 0.90 | 0.671 / 0.85 | 0.678 / 0.82 | 0.780 / 0.89 | 0.803 / 0.90 | 0.781 / 0.87 | 0.819 / 0.91 | 0.724 / 0.86 |
| mxbai-embed-large-v1@K50 | 0.676 / 0.84 | 0.759 / 0.92 | 0.670 / 0.87 | 0.686 / 0.84 | 0.785 / 0.90 | 0.808 / 0.91 | 0.779 / 0.87 | 0.823 / 0.92 | 0.731 / 0.88 |
| mxbai-embed-large-v1@K50+blend0.2 | 0.677 / 0.84 | 0.755 / 0.92 | 0.678 / 0.87 | 0.685 / 0.84 | 0.788 / 0.90 | 0.805 / 0.91 | 0.784 / 0.88 | 0.823 / 0.92 | 0.731 / 0.88 |
| mxbai-embed-large-v1@K100 | 0.680 / 0.85 | 0.764 / 0.93 | 0.675 / 0.87 | 0.687 / 0.84 | 0.788 / 0.91 | 0.808 / 0.92 | 0.780 / 0.88 | 0.826 / 0.93 | 0.734 / 0.89 |
| mxbai-embed-large-v1@K100+blend0.2 | 0.680 / 0.85 | 0.759 / 0.93 | 0.680 / 0.88 | 0.686 / 0.85 | 0.791 / 0.91 | 0.805 / 0.91 | 0.786 / 0.88 | 0.825 / 0.93 | 0.734 / 0.89 |
| mxbai-embed-large-v1@K200 | 0.682 / 0.85 | 0.765 / 0.94 | 0.678 / 0.88 | 0.689 / 0.85 | 0.791 / 0.91 | 0.810 / 0.92 | 0.781 / 0.88 | 0.826 / 0.93 | 0.736 / 0.89 |
| mxbai-embed-large-v1@K200+blend0.2 | 0.682 / 0.85 | 0.760 / 0.93 | 0.682 / 0.88 | 0.688 / 0.85 | 0.793 / 0.91 | 0.806 / 0.92 | 0.786 / 0.88 | 0.825 / 0.93 | 0.735 / 0.89 |

| pipeline | seed recall | held-out recall | single-block | runtime_s |
|---|---:|---:|---:|---:|
| static_only | 0.72 | 0.63 | 23/24 | 14.04 |
| default_static | 0.75 | 0.65 | 23/24 | 21.75 |
| transformer_only | 0.73 | 0.68 | 23/24 | 166.84 |
| default_transformer | 0.75 | 0.67 | 22/24 | 174.23 |

### 6a (Ref). Two-Stage Reranking — Full Thesauri (using Step 3 distill-only Stage 1)
| method | STW | ELSST | UNESCO | EuroVoc | MeSH F/I/K | Complexity science | MeSH C | MeSH E+G | core mean (6) |
|---|---|---|---|---|---|---|---|---|---|
| static (3b_1m_plus_fulltext) | 0.560 / 0.78 | 0.611 / 0.85 | 0.565 / 0.84 | 0.590 / 0.77 | 0.733 / 0.87 | 0.761 / 0.89 | 0.736 / 0.85 | 0.769 / 0.90 | 0.637 / 0.83 |
| bge-small-en-v1.5@K20 | 0.621 / 0.80 | 0.664 / 0.87 | 0.615 / 0.84 | 0.628 / 0.79 | 0.765 / 0.88 | 0.780 / 0.90 | 0.753 / 0.86 | 0.788 / 0.90 | 0.679 / 0.85 |
| bge-small-en-v1.5@K20+blend0.2 | 0.618 / 0.80 | 0.668 / 0.87 | 0.623 / 0.85 | 0.631 / 0.79 | 0.768 / 0.89 | 0.778 / 0.91 | 0.759 / 0.86 | 0.796 / 0.90 | 0.681 / 0.85 |
| bge-small-en-v1.5@K50 | 0.628 / 0.81 | 0.668 / 0.87 | 0.618 / 0.85 | 0.630 / 0.79 | 0.765 / 0.89 | 0.779 / 0.90 | 0.755 / 0.86 | 0.788 / 0.90 | 0.681 / 0.85 |
| bge-small-en-v1.5@K50+blend0.2 | 0.623 / 0.81 | 0.671 / 0.88 | 0.626 / 0.86 | 0.635 / 0.80 | 0.770 / 0.89 | 0.777 / 0.91 | 0.762 / 0.87 | 0.797 / 0.91 | 0.684 / 0.86 |
| bge-small-en-v1.5@K100 | 0.629 / 0.81 | 0.667 / 0.87 | 0.617 / 0.85 | 0.632 / 0.80 | 0.766 / 0.89 | 0.778 / 0.89 | 0.754 / 0.86 | 0.789 / 0.90 | 0.681 / 0.85 |
| bge-small-en-v1.5@K100+blend0.2 | 0.625 / 0.82 | 0.671 / 0.88 | 0.626 / 0.86 | 0.637 / 0.80 | 0.772 / 0.90 | 0.777 / 0.91 | 0.763 / 0.87 | 0.798 / 0.91 | 0.685 / 0.86 |
| bge-small-en-v1.5@K200 | 0.630 / 0.81 | 0.667 / 0.87 | 0.616 / 0.84 | 0.632 / 0.80 | 0.765 / 0.89 | 0.778 / 0.89 | 0.754 / 0.86 | 0.790 / 0.91 | 0.681 / 0.85 |
| bge-small-en-v1.5@K200+blend0.2 | 0.627 / 0.82 | 0.672 / 0.88 | 0.626 / 0.86 | 0.637 / 0.81 | 0.772 / 0.90 | 0.777 / 0.91 | 0.763 / 0.87 | 0.799 / 0.91 | 0.685 / 0.86 |
| bge-base-en-v1.5@K20 | 0.644 / 0.81 | 0.698 / 0.88 | 0.653 / 0.87 | 0.649 / 0.80 | 0.787 / 0.89 | 0.798 / 0.90 | 0.770 / 0.86 | 0.811 / 0.91 | 0.705 / 0.86 |
| bge-base-en-v1.5@K20+blend0.2 | 0.637 / 0.81 | 0.695 / 0.88 | 0.652 / 0.87 | 0.650 / 0.80 | 0.786 / 0.89 | 0.790 / 0.91 | 0.776 / 0.86 | 0.811 / 0.91 | 0.702 / 0.86 |
| bge-base-en-v1.5@K50 | 0.650 / 0.83 | 0.705 / 0.89 | 0.661 / 0.88 | 0.651 / 0.81 | 0.792 / 0.90 | 0.806 / 0.92 | 0.773 / 0.87 | 0.814 / 0.92 | 0.711 / 0.87 |
| bge-base-en-v1.5@K50+blend0.2 | 0.643 / 0.83 | 0.701 / 0.89 | 0.659 / 0.89 | 0.653 / 0.81 | 0.791 / 0.90 | 0.793 / 0.92 | 0.780 / 0.87 | 0.814 / 0.92 | 0.707 / 0.87 |
| bge-base-en-v1.5@K100 | 0.654 / 0.83 | 0.705 / 0.89 | 0.661 / 0.88 | 0.655 / 0.81 | 0.793 / 0.91 | 0.804 / 0.92 | 0.776 / 0.87 | 0.818 / 0.92 | 0.712 / 0.87 |
| bge-base-en-v1.5@K100+blend0.2 | 0.647 / 0.84 | 0.702 / 0.90 | 0.659 / 0.89 | 0.657 / 0.81 | 0.793 / 0.91 | 0.792 / 0.92 | 0.782 / 0.87 | 0.816 / 0.92 | 0.709 / 0.88 |
| bge-base-en-v1.5@K200 | 0.657 / 0.84 | 0.708 / 0.90 | 0.661 / 0.88 | 0.656 / 0.81 | 0.794 / 0.91 | 0.804 / 0.92 | 0.777 / 0.87 | 0.820 / 0.93 | 0.713 / 0.88 |
| bge-base-en-v1.5@K200+blend0.2 | 0.649 / 0.84 | 0.704 / 0.90 | 0.659 / 0.89 | 0.658 / 0.81 | 0.794 / 0.91 | 0.792 / 0.92 | 0.783 / 0.87 | 0.818 / 0.92 | 0.710 / 0.88 |
| bge-large-en-v1.5@K20 | 0.648 / 0.81 | 0.711 / 0.88 | 0.667 / 0.86 | 0.657 / 0.80 | 0.779 / 0.89 | 0.796 / 0.90 | 0.768 / 0.86 | 0.815 / 0.91 | 0.710 / 0.86 |
| bge-large-en-v1.5@K20+blend0.2 | 0.649 / 0.81 | 0.709 / 0.88 | 0.661 / 0.86 | 0.658 / 0.80 | 0.781 / 0.89 | 0.798 / 0.89 | 0.774 / 0.86 | 0.813 / 0.91 | 0.709 / 0.86 |
| bge-large-en-v1.5@K50 | 0.658 / 0.83 | 0.718 / 0.89 | 0.677 / 0.88 | 0.663 / 0.82 | 0.783 / 0.90 | 0.799 / 0.92 | 0.772 / 0.87 | 0.816 / 0.92 | 0.716 / 0.88 |
| bge-large-en-v1.5@K50+blend0.2 | 0.657 / 0.84 | 0.715 / 0.90 | 0.669 / 0.89 | 0.662 / 0.82 | 0.785 / 0.91 | 0.799 / 0.91 | 0.778 / 0.87 | 0.817 / 0.92 | 0.714 / 0.88 |
| bge-large-en-v1.5@K100 | 0.662 / 0.84 | 0.720 / 0.90 | 0.678 / 0.89 | 0.666 / 0.83 | 0.786 / 0.91 | 0.798 / 0.92 | 0.773 / 0.87 | 0.820 / 0.92 | 0.718 / 0.88 |
| bge-large-en-v1.5@K100+blend0.2 | 0.662 / 0.85 | 0.716 / 0.90 | 0.670 / 0.89 | 0.666 / 0.83 | 0.788 / 0.91 | 0.799 / 0.91 | 0.780 / 0.87 | 0.819 / 0.92 | 0.717 / 0.88 |
| bge-large-en-v1.5@K200 | 0.665 / 0.84 | 0.724 / 0.90 | 0.678 / 0.89 | 0.667 / 0.82 | 0.788 / 0.91 | 0.804 / 0.92 | 0.774 / 0.87 | 0.821 / 0.92 | 0.721 / 0.88 |
| bge-large-en-v1.5@K200+blend0.2 | 0.664 / 0.85 | 0.718 / 0.91 | 0.671 / 0.89 | 0.667 / 0.83 | 0.789 / 0.91 | 0.799 / 0.91 | 0.780 / 0.88 | 0.820 / 0.93 | 0.718 / 0.88 |
| mxbai-embed-large-v1@K20 | 0.657 / 0.81 | 0.726 / 0.89 | 0.674 / 0.87 | 0.661 / 0.80 | 0.790 / 0.89 | 0.802 / 0.90 | 0.774 / 0.86 | 0.817 / 0.91 | 0.718 / 0.86 |
| mxbai-embed-large-v1@K20+blend0.2 | 0.651 / 0.81 | 0.717 / 0.89 | 0.666 / 0.87 | 0.661 / 0.80 | 0.790 / 0.89 | 0.792 / 0.90 | 0.778 / 0.86 | 0.815 / 0.91 | 0.713 / 0.86 |
| mxbai-embed-large-v1@K50 | 0.667 / 0.84 | 0.737 / 0.90 | 0.686 / 0.89 | 0.666 / 0.82 | 0.795 / 0.91 | 0.808 / 0.91 | 0.778 / 0.87 | 0.821 / 0.92 | 0.727 / 0.88 |
| mxbai-embed-large-v1@K50+blend0.2 | 0.660 / 0.84 | 0.725 / 0.90 | 0.676 / 0.89 | 0.666 / 0.82 | 0.796 / 0.91 | 0.794 / 0.91 | 0.782 / 0.87 | 0.818 / 0.92 | 0.719 / 0.88 |
| mxbai-embed-large-v1@K100 | 0.673 / 0.85 | 0.740 / 0.91 | 0.688 / 0.89 | 0.670 / 0.83 | 0.798 / 0.91 | 0.808 / 0.92 | 0.779 / 0.88 | 0.824 / 0.92 | 0.730 / 0.89 |
| mxbai-embed-large-v1@K100+blend0.2 | 0.665 / 0.85 | 0.727 / 0.91 | 0.677 / 0.90 | 0.670 / 0.83 | 0.798 / 0.91 | 0.794 / 0.91 | 0.783 / 0.88 | 0.820 / 0.92 | 0.722 / 0.88 |
| mxbai-embed-large-v1@K200 | 0.678 / 0.85 | 0.743 / 0.92 | 0.689 / 0.90 | 0.672 / 0.83 | 0.800 / 0.92 | 0.810 / 0.92 | 0.781 / 0.88 | 0.825 / 0.92 | 0.732 / 0.89 |
| mxbai-embed-large-v1@K200+blend0.2 | 0.668 / 0.85 | 0.729 / 0.91 | 0.678 / 0.90 | 0.672 / 0.83 | 0.800 / 0.91 | 0.794 / 0.92 | 0.784 / 0.88 | 0.822 / 0.93 | 0.724 / 0.89 |

### 6b. Option 1 — Pure-NumPy Exact Int8 Fixed-Point BERT Prototype
```json
{
  "n_terms": 250,
  "models": {
    "BAAI/bge-small-en-v1.5": {
      "quantized_int8_mb": 31.93,
      "determinism_sha256": "ad6a8520368f6892",
      "zero_bit_diff": true,
      "cpu_250_terms_s": 30.55,
      "cosine_vs_fp32_mean": 0.96181,
      "cosine_vs_fp32_min": 0.88228,
      "rerank_eval": {
        "ELSST": {
          "n_queries": 25,
          "static_mrr": 0.6455,
          "fp32_k50_mrr": 0.6471,
          "int8_k50_mrr": 0.6884,
          "fp32_k50_r10": 0.88,
          "int8_k50_r10": 0.88
        },
        "Complexity science": {
          "n_queries": 25,
          "static_mrr": 0.6473,
          "fp32_k50_mrr": 0.6525,
          "int8_k50_mrr": 0.6579,
          "fp32_k50_r10": 0.88,
          "int8_k50_r10": 0.84
        }
      }
    },
    "BAAI/bge-base-en-v1.5": {
      "quantized_int8_mb": 104.36,
      "determinism_sha256": "f56f26063a8a299b",
      "zero_bit_diff": true,
      "cpu_250_terms_s": 132.35,
      "cosine_vs_fp32_mean": 0.82734,
      "cosine_vs_fp32_min": 0.60637,
      "rerank_eval": {
        "ELSST": {
          "n_queries": 25,
          "static_mrr": 0.6455,
          "fp32_k50_mrr": 0.7329,
          "int8_k50_mrr": 0.5549,
          "fp32_k50_r10": 0.88,
          "int8_k50_r10": 0.88
        },
        "Complexity science": {
          "n_queries": 25,
          "static_mrr": 0.6473,
          "fp32_k50_mrr": 0.7652,
          "int8_k50_mrr": 0.6669,
          "fp32_k50_r10": 0.96,
          "int8_k50_r10": 0.84
        }
      }
    }
  }
}
```

### 6c. Option 2 — Pinned Precomputed Teacher Phrase Lookup Tables
```json
{
  "table_sizes": [
    {
      "rows": 500000,
      "dim": 128,
      "dtype": "int8",
      "raw_mb": 70.01,
      "gzip_mb": 58.42,
      "sha256_prefix": "80a734cce46ed560",
      "name": "500k_128d_int8"
    },
    {
      "rows": 500000,
      "dim": 256,
      "dtype": "int8",
      "raw_mb": 131.05,
      "gzip_mb": 108.34,
      "sha256_prefix": "7dd5d17bd2a73ca6",
      "name": "500k_256d_int8"
    },
    {
      "rows": 500000,
      "dim": 256,
      "dtype": "fp16",
      "raw_mb": 252.16,
      "gzip_mb": 229.46,
      "sha256_prefix": "02ffecc807130354",
      "name": "500k_256d_fp16"
    },
    {
      "rows": 2000000,
      "dim": 128,
      "dtype": "int8",
      "raw_mb": 280.67,
      "gzip_mb": 233.32,
      "sha256_prefix": "699d241efe8a26bd",
      "name": "all_2000k_128d_int8"
    },
    {
      "rows": 2000000,
      "dim": 256,
      "dtype": "int8",
      "raw_mb": 524.81,
      "gzip_mb": 433.91,
      "sha256_prefix": "98be3f842c87c6ae",
      "name": "all_2000k_256d_int8"
    },
    {
      "rows": 2000000,
      "dim": 256,
      "dtype": "fp16",
      "raw_mb": 1009.28,
      "gzip_mb": 916.54,
      "sha256_prefix": "fd9cf257add45de2",
      "name": "all_2000k_256d_fp16"
    }
  ],
  "examples_coverage": {
    "gnn_molecules.bib": {
      "n_terms": 1891,
      "hit_500k": 0.6711,
      "hit_all": 0.7409
    },
    "llm_screening.bib": {
      "n_terms": 283,
      "hit_500k": 0.7067,
      "hit_all": 0.7597
    },
    "microplastics.bib": {
      "n_terms": 329,
      "hit_500k": 0.6839,
      "hit_all": 0.693
    },
    "pinn_fluids.bib": {
      "n_terms": 281,
      "hit_500k": 0.7367,
      "hit_all": 0.7758
    }
  },
  "search_benchmark": {
    "mean_term_hit_rate_24_reviews": 0.343,
    "static_seed_recall": 0.7339,
    "static_held_recall": 0.6961,
    "hybrid_seed_recall": 0.7282,
    "hybrid_held_recall": 0.7034
  }
}
```

### Executive Summary Across All Steps (Held-Out Split)
| Stage / Best Variant | Core Mean (6) MRR / R@10 | Zero-Shot Complexity MRR | Biomed MeSH C / E+G MRR |
|---|---:|---:|---:|
| Step 0: Baseline `scholar-1` | 0.620 / 0.82 | 0.770 | 0.733 / 0.764 |
| Step 1: More targeted phrases (`1b_more_4ep`) | 0.625 / 0.82 | 0.771 | 0.737 / 0.768 |
| Step 2: Larger teacher (`2c_dual_large`) | 0.628 / 0.82 | 0.753 | 0.729 / 0.765 |
| Step 3: 1M+fulltext corpus (`3b_1m_plus_fulltext`) | 0.633 / 0.83 | 0.761 | 0.743 / 0.768 |
| Step 4: Contrastive synonyms (`4b_w0.15`) | 0.651 / 0.83 | 0.775 | 0.749 / 0.770 |
| Step 5: 512 dimensions (`5b_512d_syn`) | 0.653 / 0.84 | 0.779 | 0.746 / 0.771 |
| Step 6: Two-stage rerank (`mxbai-embed-large-v1@K200`) | 0.736 / 0.89 | 0.810 | 0.781 / 0.826 |
