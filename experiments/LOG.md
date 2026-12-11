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
