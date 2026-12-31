---
title: Does translating the prompt into the language of the text help the paper's other 16 models?
slug: prompt-language-paper-models
short: Translated prompt, 16 models
category: methods
branch: exp/prompt-language-paper-models
base_commit: ab870c9
status: running
kind:
ticket:
pr:
mlflow: http://localhost:5050/#/experiments/6
builds_on: [prompt-language-effect, paper-table-copy-charge]
varies: []
uses: []
tests: []
evidence: {}
types: [ablation]
concluded:
---
# Does translating the prompt into the language of the text help the paper's other 16 models?

## TL;DR

- **Hypothesis**: open — whether a translated prompt helps the paper's other 16 models is not measured yet.
- **Next**: generate the substitutes of 16 models under two prompts, then have Claude Opus rate them

## Hypothesis

- **Question**: When one of the paper's other 16 models replaces an entity in Slovene, German, Dutch, French, Italian or Greek text, does a prompt written in that language give a better substitute than the paper's English prompt that names the language?
- **Decision it informs**: Whether the paper can say anything about translated prompts beyond the four models tested so far, and whether the anonipy library should offer them per model or not at all.
- **Builds on**:
  - `prompt-language-effect`: it found that the better of the two prompts depends on the model and the text, on four models, only two of them from the paper; this experiment tests the paper's other 16.
  - `paper-table-copy-charge`: it ranked the paper's 18 models with copied substitutes counted as misses, each under one prompt; this experiment shows whether that order moves when the prompt is translated.
- **Disclosure**: numbers seen: the four-model results of prompt-language-effect, the paper's stored scores of all 18 models, and which prompt their stored replies repeat ([the 16 models](tables/scoping-paper-models.csv)). No substitute of these 16 models under a translated prompt has been generated.
- **Statement**: Translating the prompt changes the fit of the substitutes by a different amount from model to model, and harms some of them.
- **Rationale**:
  - **Four models already disagree.** Against naming the language, translating lowered OLMo 2 13B's fit on both datasets, while Gemma3-12B gained on real Slovene text and lost a little on Synthetic PII [prompt-language-effect:F2].
  - **The 16 models differ in how much non-English text they know.** They run from 135 million to 70 billion parameters, and several are trained mainly on English.
  - **The paper's prompt is the one to beat.** Its Synthetic PII runs named the language, so the prompt without it is left out here [prompt-language-effect:F5].
  - **The data can carry the comparison.** The six non-English languages of Synthetic PII hold 2,852 entities and SSJ500k holds 576; on four models the interval reached 0.05 to 0.07 points to each side on the first and 0.10 to 0.14 on the second, so smaller changes will not be separated from zero. Two generations of 16 models need about 3 GPU hours and 268 GB of downloads ([the 16 models](tables/scoping-paper-models.csv)).
- **Predictions**: The population is the 2,852 entities of the six non-English languages of Synthetic PII and the 576 Slovene entities of SSJ500k; the target is the mean fit rating a blind judge gives each prompt's substitutes, from 1 to 5; every interval is a 95% paired bootstrap that resamples sentences, 10,000 resamples. No clause has a pass mark: the values are compared as they are ([D5]).
  - **Q1 · measured — How much does translating the prompt change each model's fit on Synthetic PII?**: read on `tables/fit-by-model.csv`; reported as the mean fit rating under each prompt and their paired difference with its 95% interval, per model, for all entities, for person names and per language; beside them the share rated 1 by rule under each prompt, and the difference on the entities where both substitutes were rated ([D6]; measured by [M3]).
  - **Q2 · measured — How much does it change on real Slovene text?**: read on `tables/fit-by-model.csv`; reported as the values of Q1 on SSJ500k ([D6]; measured by [M3]).
  - **Q3 · diagnostic · measured — Does the detection score order the 18 models, as run here, the same under both prompts?**: read on `tables/ranking-by-prompt.csv`; reported on the six non-English languages of Synthetic PII as protected exact F1 per model and prompt, the paired difference, the rank correlation of the two orders and the number of model pairs that swap with both intervals clear of zero; the two Gemma3 models come from the earlier runs — it says whether an order of models depends on the prompt's language ([D1]; measured by [M2]).
  - **Q4 · diagnostic · measured — What changes in the substitutes?**: read on `tables/substitute-traits-by-variant.csv`; reported as the copied share, the share charged as any kind of copy, Latin script in Greek text, English names among person substitutes and the failed replies, per model and prompt — it explains the ratings without the judge ([D1]; measured by [M2]).
  - **Verdict rule**: Q1 and Q2 both answered is answered: the record names the models whose interval lies above zero, below it or includes it, and the recommendation rests on them. A model with few rated substitutes under both prompts is named apart, since it cannot show a change. One of them answered is partial, because the claim then holds for one kind of text only. Neither answered is unanswered.
  - **Read beside the clauses, not as clauses**: how many of 32 intervals would leave out zero by chance alone; each model's charged share beside the one of its stored paper run; the judge's ratings of the original entity and of an English name, per group of models, and the agreement of repeated calls; schema-breaking, empty and cut-off replies; the judge's token use.
- **Outcome**: open

## Rounds

### R1 — the language-naming prompt or the translated one

- **Opened**: 2026-12-17
- **Tests**: Whether the mixed result of four models holds across the paper's other 16, before the paper says anything general about translated prompts.
- **Clauses**: Q1, Q2, Q3, Q4
- **Budget**: 6 GPU hours on one GPU of the lab server, never GPU 5, and about 380 Claude Opus calls on the user's Claude plan; the judge stops at the plan's usage limit and resumes where it left off.
- **Pre-registered at**: 3391ce4
- **Closed**:

## Design

- **What counts**: a substitute fits when it is the same kind of entity, natural in a text of that language, and grammatical in its place, as in prompt-language-effect. A substitute that copies its source gets the lowest rating by rule [prompt-language-effect D2].
- **Inputs**: The six non-English languages of the Synthetic PII test set and the Slovene SSJ500k test set; the stored substitutes and predictions of Gemma3-12B and Gemma3-4B for the ranking.
- **Method / factors**:
  - Generate one seeded substitute per entity with each of the 16 models under two prompts ([M1])
  - Rebuild each test set, predict it with the multilingual GLiNER and score it with copies counted as misses ([M2])
  - Have Claude Opus rate every distinct substitute of an entity side by side and blind, eight models and Gemma3-12B per call ([M3])
  - Factors: the prompt is the scientific factor, English naming the language or translated. The model is a second factor, read per model. The seed is a nuisance factor. Sampling, reply schema and engine are the same for every model. The translated prompt also differs in sentence form and layout, so a result holds for the translated prompt as written.
- **Metrics**: primary fit rating; secondary protected exact F1, copied share, English-name share — each defined in `experiments/GLOSSARY.md`
- **Protocol**: seeds 0, 1 and 2 for every generated set and for the detection score; the judge rates seed 0, 20 gaps of one language per call. The prompts, the judge and its instruction are those of prompt-language-effect, unchanged. Before the tracked run each model answers 20 validation sentences of SSJ500k under both prompts.
- **Compute**: 6 GPU hours — one 96 GB GPU of ijs-black, any but GPU 5, every run one after another in one background window; about 3 hours expected.
- **People**: none — no annotation.
- **Data access**: 268 GB of downloads — the weights of the 16 models, into the lab server's model cache; the account has access to all of them.
- **External dependency**: Claude Opus 5.5 — called through `claude -p` on the user's Claude plan, about 380 calls; the sentences of both public test sets are sent to Anthropic.

## Datasets

- **Synthetic PII** (benchmark; silver labels): one item is a short synthetic message in one of seven languages with its personal-data entities, labelled by an LLM. It is the test set of prompt-language-effect, unchanged; the English sentences are generated and scored but left out of every value [size](../prompt-language-effect/tables/dataset-synthetic-pii-summary.csv) [fields](../prompt-language-effect/tables/dataset-synthetic-pii-fields.csv) [sentences and entities per language](../prompt-language-effect/tables/dataset-synthetic-pii-statistics.csv)
- **SSJ500k** (benchmark; gold labels): one item is a Slovene sentence from mixed sources with its person, location and organization names. It is the test set of prompt-language-effect, unchanged [size](../prompt-language-effect/tables/dataset-ssj500k-summary.csv) [fields](../prompt-language-effect/tables/dataset-ssj500k-fields.csv) [sentences and entities per label](../prompt-language-effect/tables/dataset-ssj500k-statistics.csv)

## Methods

### M1 — Generate one seeded substitute per entity

- **Input**: The original test set of Synthetic PII or SSJ500k, one variant of `variants.yaml` and one run seed.
- **Output**: One substitutes file and one rebuilt test set per variant, dataset and seed in `generations/<tier>/<dataset>/<variant>/`; speed and failed-reply counts in MLflow.
- **How**: the earlier experiment's prompts and generation, unchanged ([prompt-language-effect:M1], [prompt-language-effect:M2]).
  1. Each distinct gold span makes one request, under the prompt that names the language or the translated one; its seed depends on the run seed and the span's place, so both prompts get the same seed for the same entity.
  2. The model answers in a JSON object with one replacement field. DeepSeek-R1 reasons first [D4].
- **Settings**: `configs/ablation-translated-prompt.yaml`: `generation` (temperature 0.7, top-p 0.95, seeds 0, 1 and 2), `variants` (each model's weights, reply limit and `prompt`; a test asserts that only the prompt differs within a model)
- **Code**: `experiments/programmes/substitution-evaluation/new-models-substitution/generate_substituted_test_sets.py::main`, `src/utils/vllm_label_generator.py::generate_substitutes`

### M2 — Score each rebuilt set and count its traits

- **Input**: The rebuilt test sets and substitutes of [M1], three seeds per variant, and those of Gemma3-12B and Gemma3-4B from prompt-language-effect.
- **Output**: One predictions file per variant, dataset and seed in `predictions/<tier>/<dataset>/`; protected exact F1 and the trait shares per variant.
- **How**: the earlier experiment's prediction, score and traits ([prompt-language-effect:M3]).
  1. The multilingual GLiNER predicts every sentence, prompted with the dataset's labels.
  2. A gold entity whose substitute copies, nearly copies or contains its source counts as a miss.
  3. The English names of a model are those it gives for the English sentences of its translated set, which get the plain English prompt. Their count is reported, since a weak model gives few.
- **Settings**: the earlier `configs/detector.yaml`: the pinned detector and its threshold of 0.5
- **Code**: `experiments/programmes/substitution-evaluation/substitute-quality-metrics/predict_test_sets.py::main`, `src/utils/substitute_metrics.py::protected_counts`

### M3 — Rate every distinct substitute of an entity, in two groups of models

- **Input**: The seed-0 substitutes of all 32 variants from [M1], Gemma3-12B's stored ones under both prompts, and the original sentences in the six non-English languages.
- **Output**: One JSON line per call in `ratings/<tier>/order<n>.jsonl`: each entity's candidates with their ratings from 1 to 5, its group, the tokens used and any failed attempt.
- **How**: the earlier experiment's judge, its instruction and its call size ([prompt-language-effect:M4]), with two changes.
  1. Each entity makes one gap per group of [D3], with the substitutes of that group's models. The original and the English name are the same in both groups.
  2. A call holds gaps of one dataset, language and group. Two calls of each such kind are repeated with the candidates in another order.
- **Settings**: `configs/judge-substitute-fit.yaml`: `model` and `effort` (Claude Opus 5.5 at high effort), `groups` (the variants rated together), `stored_variants` (Gemma3-12B's two sets that join both groups), `seed` (the rated run seed)
- **Code**: `experiments/programmes/substitution-evaluation/prompt-language-effect/rate_substitute_fit.py::build_gaps`, `::batch_gaps`, `::rate_batch`

## Decisions

### D1 — Run all 16 models through one engine with one reply schema

- **Decision**: Every model runs in vLLM at temperature 0.7 and top-p 0.95, constrained to the same JSON reply, as in prompt-language-effect. The paper's own outputs are not reused. Eight of the 16 ran in the paper from Ollama's packaged weights; here they run from the weights on Hugging Face. The values are those of the models as run here.
- **Why**: The paper ran two frameworks with different sampling and no schema. Comparing a new translated run with a stored one would mix those differences with the prompt.
- **Alternatives**:
  - Repeat each model in its own framework — it keeps the paper's settings, but also the differences between them.
- **History**:
  - 2026-12-17 (before runs) first version

### D2 — Run Llama3.3-70B in 8-bit weights

- **Decision**: Llama3.3-70B uses the 8-bit weights published by Red Hat AI, 73 GB, on one GPU.
- **Why**: The paper's 2-bit file does not run in vLLM, and full weights need two GPUs. Its values here are therefore not those of the paper's 2-bit model.
- **Alternatives**:
  - 4-bit weights — half the download, but a larger loss against the full model.
- **History**:
  - 2026-12-17 (before runs) first version

### D3 — Rate eight models per call, both prompts of a model together

- **Decision**: The 16 models are dealt into two groups by turns down the paper's ranking. Each entity is rated once per group, with the substitutes of eight models under both prompts, the original entity and, for a person, one English name. Gemma3-12B's stored substitutes under both prompts join both groups. A call holds one group only.
- **Why**: A model's two prompts are then rated side by side, which is the comparison the clauses read. The shared candidates show whether the groups are rated on one scale; Gemma3-12B's sit in the middle of it, the others at its ends.
- **Alternatives**:
  - All 32 substitutes in one call — more candidates per sentence than the judge has been tested on.
- **History**:
  - 2026-12-17 (before runs) first version

### D4 — Let DeepSeek-R1 reason before it answers

- **Decision**: DeepSeek-R1-8B may reason for up to 1,024 tokens before its reply. Every other model answers at once.
- **Why**: It reasoned in the paper's runs, and it is trained to. The limit is the one an earlier experiment used for Qwen3-8B.
- **History**:
  - 2026-12-17 (before runs) first version

### D5 — Compare the values without a pass mark

- **Decision**: No clause has a threshold. The record gives each value, the paired differences and their 95% intervals, and says when an interval includes zero.
- **Why**: The user set this rule for the earlier experiment [prompt-language-effect D7], and the question is the same one.
- **History**:
  - 2026-12-17 (before runs) first version

### D6 — Show failed replies apart from the fit of usable ones

- **Decision**: Each model's fit difference is given three ways: over all entities, as the share rated 1 by rule under each prompt, and over the entities where the judge rated both substitutes.
- **Why**: Copies and empty replies rate 1 by rule. In the paper's runs the smallest models copied or repeated the source in over half of their replies, so a higher mean there can mean fewer failures rather than a better fit.
- **History**:
  - 2026-12-17 (before runs) first version, from the design review

### D7 — Leave the entities of declined judge calls unrated

- **Decision**: A judge call that Claude's safety filter stops, or hands to another model, is saved without ratings and not sent again. Its entities are left out under both prompts of each model it covers. Two of 348 calls were declined, so 39 Italian entities of Synthetic PII have no rating for the eight models of group 2.
- **Why**: Sending the same call again until the filter lets it through would work around the filter, and a second judge would put two scales in one comparison. Each model loses the same entities under both prompts, so its paired difference stays paired.
- **Alternatives**:
  - Rate the 39 entities with another model — it fills the gap, but with another judge's scale.
- **History**:
  - 2026-12-18 (after runs) first version, after the safety filter stopped the tracked rating twice
