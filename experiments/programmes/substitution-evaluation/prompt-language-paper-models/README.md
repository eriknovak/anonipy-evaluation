---
title: Does translating the prompt into the language of the text help the paper's other 16 models?
slug: prompt-language-paper-models
short: Translated prompt, 16 models
category: methods
branch: exp/prompt-language-paper-models
base_commit: ab870c9
status: concluded
kind:
ticket:
pr: https://github.com/eriknovak/anonipy-evaluation/pull/8
mlflow: http://localhost:5050/#/experiments/6
builds_on: [prompt-language-effect, paper-table-copy-charge]
varies: []
uses: []
tests: []
evidence: {F1: {kind: direct}, F2: {kind: direct}, F3: {kind: direct}}
types: [ablation]
concluded: 2026-12-31
---
# Does translating the prompt into the language of the text help the paper's other 16 models?

## TL;DR

- **Hypothesis**: answered — against naming the language in English, translating the prompt lowers the fit of most of the 16 models, and no model clearly gains on both datasets.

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
- **Outcome**: answered

## Answer

- **Answer**: No, not in general: compared with naming the language in English, translating the prompt clearly lowers the fit of 12 of the 16 models on each dataset, 11 of them on both, and no model clearly gains on both ([Q1], [Q2], [F1], [F2]).
- **Caveat**: The ratings come from one generation and one judge model that no person checked, so the smallest changes may not hold [F1].
- **Limitations**:
  - One rated generation — the judge read seed 0 only ([M3]), so the intervals of [F1] and [F2] cover the choice of sentences, not a second generation.
  - One judge, told that local names fit better — the ratings of Claude Opus ([M3]) in [F1] and [F2] cannot be read as the judgement of native readers.
  - One wording per language — the translated prompt also differs in sentence form and never names the language ([M1]), so [F1] cannot be read as the effect of the prompt's language alone.
  - Type words translated on SSJ500k — the translated prompt changes both the request and the type word there ([M1]), so [F2] does not separate the two.
  - Models as run here — one engine, a fixed reply format ([D1]) and 8-bit weights for Llama3.3-70B ([D2]) mean that [F3] and [F5] cannot be read as the paper's own ranking.

## Rounds

### R1 — the language-naming prompt or the translated one

- **Opened**: 2026-12-17
- **Tests**: Whether the mixed result of four models holds across the paper's other 16, before the paper says anything general about translated prompts.
- **Clauses**: Q1, Q2, Q3, Q4
- **Budget**: 6 GPU hours on one GPU of the lab server, never GPU 5, and about 380 Claude Opus calls on the user's Claude plan; the judge stops at the plan's usage limit and resumes where it left off.
- **Pre-registered at**: 3391ce4
- **Closed**: 2026-12-31 conclude — every clause is read: translating lowers the fit of 12 of the 16 models on each dataset, citing [F1] and [F2]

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

- **Decision**: A judge call that Claude's safety filter stops, or hands to another model, is saved without ratings and not sent again. Its entities are left out under both prompts of each model it covers. Two of 348 calls were declined, so 20 German and 19 Italian entities of Synthetic PII have no rating for the eight models of group 2 ([entities per language](tables/fit-by-model-and-language.csv)).
- **Why**: Sending the same call again until the filter lets it through would work around the filter, and a second judge would put two scales in one comparison. Each model loses the same entities under both prompts, so its paired difference stays paired.
- **Alternatives**:
  - Rate the 39 entities with another model — it fills the gap, but with another judge's scale.
- **History**:
  - 2026-12-18 (after runs) first version, after the safety filter stopped the tracked rating twice
  - 2026-12-31 (after runs) languages of the 39 entities corrected; the first version called them all Italian

### D8 — Compare Gemma3-12B with each model after the results

- **Decision**: One table sets Gemma3-12B beside each other model, on protected exact F1 and on fit, under both prompts. It answers no clause and was added after the results were seen. Its intervals carry no correction for the number of comparisons, as everywhere in this record.
- **Why**: The paper needs to know whether Gemma3-12B still leads when every model runs in one engine. Its substitutes were rated in both groups, so each fit difference is paired on the same entities.
- **History**:
  - 2026-12-31 (after runs) first version, analysis pass 2

## Findings

### F1 — Translating the prompt makes most models' substitutes fit worse on Synthetic PII · key

- **Summary**: Against naming the language, the translated prompt lowers the mean fit rating of 12 of the 16 models and raises that of one.
- **Key number**: -1.05 — the largest change in mean fit rating, for Mistral-7B, which falls from 3.59 to 2.54
- **Runs**: 7f42229ad9d743a5b1186776f84cb0a5, 7e3c8cd3faf34449838e93306ee7bb90, 0f6092708c4142508aedf5ea77ec62b6
- **Result**: ![Change in mean fit rating when the prompt is translated instead of naming the language in English, over all entities. Left: the six non-English languages of Synthetic PII; right: the Slovene sentences of SSJ500k. Left of zero, translating lowered the rating. Models are listed in the order of the paper's protected F1, best first. Strong marks have an interval clear of zero, faint ones include it. Intervals are 95% over resampled sentences at one generation seed. Copies and empty replies count as rating 1](figures/fit-by-model.svg)
- **Reading**:
  - **The change differs widely by model, and it is mostly a loss.** Only Llama3.2-3B gains, and less than half of its gain is left on the entities rated under both prompts. Qwen2.5-14B, Llama3.1-8B and Llama3.3-70B show no change clear of zero, though Llama3.1-8B loses a little on the entities rated under both. No model gains on person names. French has the most models that gain, six; Slovene and Dutch have none ([change per model and language, faded where the interval includes zero](figures/fit-by-model-and-language.svg), [all cuts](tables/fit-by-model.csv)).
  - **[Q1] is answered: the Statement holds, since the amount varies by model and most are harmed.** This supports [prompt-language-effect:F1], where translating also rated below naming the language for Gemma3-12B on this dataset. The three SmolLM2 models are named apart: only about a quarter of their entities were rated under both prompts, so failed replies dominate their means.
  - **A second generation could overturn the smallest changes.** Only seed 0 is rated, and no person checked the judge, which repeated about 77% of its ratings here when asked again. Eight models miss 39 entities ([D7]). Over both datasets 27 of 32 intervals leave out zero, where chance alone would give about two. The translated prompt also differs in sentence form, so the loss is not shown to come from the language alone.
- **Implication**: Naming the language in English stays the default for the paper's models. A translated prompt needs a test on the model that will use it.
- **History**:
  - 2026-12-31 first result, analysis passes 1 and 2
  - 2026-12-31 figure of the change per language added, no value changed
  - 2026-12-31 comparison with the earlier record corrected to the same reference prompt, and caveats added, after an outside review; no value changed

### F2 — On real Slovene text translating helps two Llama models a little and harms most others · key

- **Summary**: On SSJ500k the translated prompt lowers the fit of 12 of the 16 models and raises that of Llama3.3-70B and Llama3.1-8B.
- **Key number**: +0.16 — the largest gain in mean fit rating, for Llama3.3-70B, from 3.15 to 3.32
- **Runs**: 7f42229ad9d743a5b1186776f84cb0a5, 7e3c8cd3faf34449838e93306ee7bb90, 0f6092708c4142508aedf5ea77ec62b6
- **Result**: [fit rating of each model under both prompts, for all entities and per entity type](tables/fit-by-model.csv)
- **Reading**:
  - **The gains sit in locations, and many losses come with copying.** Both models that gain do so on locations, and neither gains on person names. Qwen2.5-14B and Phi-4-14B show no change clear of zero. For Llama3.2-1B the share rated 1 by rule, as a copy or an empty reply, rises from 8% to 70%. For Dolphin3-8B it rises from 2% to 34% ([traits](tables/ssj500k-substitute-traits-by-variant.csv)), and most of its loss disappears on entities rated under both prompts. Llama3.2-1B and the three SmolLM2 models are named apart, with a third or less of their entities rated under both.
  - **[Q2] is answered: no model gains on both datasets.** Llama3.2-3B, the one gain on Synthetic PII, loses here, though not clearly on entities rated under both prompts. Rated again beside these models, Gemma3-12B gains 0.30 to 0.32 points ([judge checks](tables/judge-checks-by-group.csv)), more than any of the 16. This supports [prompt-language-effect:F2].
  - **More Slovene text could overturn the two gains.** The set holds 576 entities, and the interval of Llama3.1-8B starts just above zero; on entities rated under both prompts it includes zero. Ratings here run 0.2 to 0.3 points below the earlier record's for the same Gemma3-12B substitutes, so only differences compare across the two. The translated prompt also translates the type words here, so the two causes are not separated.
- **Implication**: The advice to translate for Slovene holds for Gemma3-12B, not for local models in general.
- **History**:
  - 2026-12-31 first result, analysis passes 1 and 2
  - 2026-12-31 caveats added after an outside review; no value changed

### F3 — The detection score keeps the same five models on top under both prompts · key

- **Summary**: The orders of the 18 models under the two prompts correlate at 0.92, and 9 of 153 model pairs clearly swap.
- **Key number**: 0.92 — the Spearman correlation of the two orders, with a 95% interval from 0.89 to 0.94
- **Runs**: 22867f35a8214902b1b918bb8761217e, 5d4a9ccd58fb47c788dc9be0f3127692
- **Result**: [protected exact F1, rank and clear swaps of each model under both prompts](tables/ranking-by-prompt.csv)
- **Reading**:
  - **Only the middle of the order moves.** Gemma3-4B, Gemma3-12B, Qwen2.5-14B, Llama3.3-70B and Llama3-8B hold the first five places under both prompts, with no clear swap among them. Every clear swap lies between places 6 and 14. Ten of the 16 models score lower when the prompt is translated, three higher.
  - **[Q3] is answered: the order depends on the prompt only among mid-ranked models.** The score still misses changes in fit. Llama3-8B loses 0.33 fit points on Synthetic PII ([F1]) while its F1 does not clearly move, and Phi-4-14B loses fit and gains F1.
  - **Another detector or test set could overturn the order.** It is read with the multilingual GLiNER on six languages of Synthetic PII. The two Gemma3 models come from the earlier runs. The values are those of the models as run here ([D1]), not those of the paper.
- **Implication**: The paper can keep its top group whichever prompt is used, but should not rank the middle of its table by small gaps.
- **History**:
  - 2026-12-31 first result, analysis passes 1 and 2

### F4 — Under a translated prompt some models answer in English and others repeat the entity · supporting F1

- **Summary**: Mistral-7B's English names rise from none to 50% of its person substitutes, while other models repeat the source entity in more replies.
- **Runs**: 22867f35a8214902b1b918bb8761217e, 5d4a9ccd58fb47c788dc9be0f3127692
- **Result**: [copies, English names, Latin script in Greek text and failed replies of each model and prompt](tables/substitute-traits-by-variant.csv)
- **Reading**:
  - **Three patterns appear.** Mistral-7B and Mistral-OpenOrca-7B turn to English names and to Latin script in Greek text. OLMo 2 7B copies its source more often. The SmolLM2 models copy it exactly less often, but far more of their replies contain it inside a longer text. Llama3.2-3B does so less often, which explains part of its gain.
  - **[Q4] is answered: the traits explain the largest losses in fit ([F1]), not all of them.** The translated prompt never names the language, and the two Mistral models then often fall back on English. Llama3-8B and DeepSeek-R1-8B also write more Latin script in Greek text. The two smallest SmolLM2 models break the reply format far more often, by running to the reply limit.
  - **A count of case and gender errors could explain the rest.** No trait counts them. The English-name share finds only exact matches with a model's own English names, so it is a lower bound.
- **History**:
  - 2026-12-31 first result, analysis passes 1 and 2
  - 2026-12-31 kinds of copies told apart after an outside review; no value changed

### F5 — Rerun in one engine, Gemma3-12B is level with the best models on detection and Llama3.3-70B fits better · supporting F3

- **Summary**: When the prompt names the language, Gemma3-12B is not separated from Gemma3-4B, Qwen2.5-14B or Llama3.3-70B on protected exact F1.
- **Runs**: 22867f35a8214902b1b918bb8761217e, 5d4a9ccd58fb47c788dc9be0f3127692, 7f42229ad9d743a5b1186776f84cb0a5, 7e3c8cd3faf34449838e93306ee7bb90, 0f6092708c4142508aedf5ea77ec62b6
- **Result**: [Gemma3-12B minus each other model, on protected exact F1 and on fit, under both prompts](tables/gemma3-12b-lead-by-model.csv)
- **Reading**:
  - **No model scores clearly above Gemma3-12B on detection, but one fits better.** It leads the other 14 of 17 models on F1. On Synthetic PII it rates above 15 of 16 models on fit, and 0.10 below Llama3.3-70B. On SSJ500k it rates above 12, level with three and below Llama3.3-70B. Under the translated prompt it falls further behind Llama3.3-70B on Synthetic PII and is level with it on SSJ500k; its lead over the 15 others is clear on both.
  - **This qualifies [paper-table-copy-charge:F1], and the top five of the order ([F3]) hold near-ties.** There Gemma3-12B led all 16 non-Gemma models on the paper's own runs. Those covered seven languages, the paper's detector and other weights, and left 282 entities unreplaced. Llama3.3-70B ran there in 2-bit weights and here in 8-bit ([D2]). The share of copies also moved between the two runs, as from 1.6% to 6.6% for Llama3.1-8B ([traits](tables/substitute-traits-by-variant.csv)).
  - **A second rated generation could overturn the closest leads.** The comparison was added after the results, and its 98 intervals are not corrected ([D8]). Fit is read at one seed. Gemma3-12B's substitutes come from the earlier experiment, and Gemma3-4B was not rated here.
- **Implication**: The paper should limit "beats every non-Gemma model" to its own runs. Where it calls Gemma3-12B the best model, it should name the models level with it on detection and the far larger Llama3.3-70B as ahead on fit when the prompt names the language.
- **History**:
  - 2026-12-31 first result, analysis pass 2, added after the results were seen
  - 2026-12-31 title and caveats revised after an outside review; no value changed

### F6 — The judge rates both groups of models on one scale and repeats most of its ratings · supporting F1

- **Summary**: Gemma3-12B's substitutes, rated in both groups of models, get mean ratings within 0.05 points of each other on either dataset.
- **Runs**: 7f42229ad9d743a5b1186776f84cb0a5, 7e3c8cd3faf34449838e93306ee7bb90, 0f6092708c4142508aedf5ea77ec62b6
- **Result**: [ratings of the original entity, an English name and Gemma3-12B in each group, with the agreement of repeated calls](tables/judge-checks-by-group.csv)
- **Reading**:
  - **The judge tells known good and known bad cases apart.** It rates the original entity 4.9 on Synthetic PII and 4.7 on SSJ500k, and a planted English name between 2.3 and 2.6. Asked again with the candidates in another order, it repeats 70% to 78% of its ratings and stays within one point on over 99%. Its 376 calls read 3.1 million tokens and wrote 1.4 million ([audit](tables/audit-count-by-check.csv)).
  - **This supports the fit differences ([F1]), and it makes models of different groups comparable.** Each model's two prompts are rated in the same call. The repeat agreement is below the 82% to 88% of the earlier experiment, whose calls held fewer candidates per entity.
  - **A human reader could overturn it.** The checks show that the judge is consistent and follows its instruction, not that people would agree with it.
- **History**:
  - 2026-12-31 first result, from the checks the plan lists beside the clauses

### F7 — The share of copied substitutes differs from the paper's own runs · minor

- **Summary**: Llama3.1-8B copies or nearly copies 6.6% of entities here against 1.6% in the paper, while SmolLM2-360M falls from 59.5% to 40.0%.
- **Runs**: 22867f35a8214902b1b918bb8761217e, 5d4a9ccd58fb47c788dc9be0f3127692
- **Result**: [share charged as any kind of copy, here and in the paper's stored run, over all seven languages](tables/substitute-traits-by-variant.csv)
- **Reading**: The share is lower here for nine models and higher for seven, so the values describe the models as run in one engine with a fixed reply format ([D1]), not the paper's table.
- **History**:
  - 2026-12-31 first result, from the checks the plan lists beside the clauses

## Reproduce

- **Prerequisites**:
  - **Data** the two original test sets, and the substitutes and predictions of Gemma3-12B and Gemma3-4B, in `data/experiments/`, prepared by prompt-language-effect and the experiments before it
  - **Login** Hugging Face, with the licences of the 16 models accepted, for 268 GB of weights and the multilingual GLiNER
  - **Login** the command-line Claude, signed in to a plan with Claude Opus 5.5, for about 380 calls
  - **Service** an MLflow server on port 5050, experiment anonipy-evaluation/prompt-language-paper-models
  - **Service** the server ijs-black with one free GPU of 96 GB, any but GPU 5, and the environment `.venv-vllm`; the judge and the analysis run in `.venv`

```bash
export MLFLOW_TRACKING_URI=http://localhost:5050
export PYTHONPATH=.

# F1 to F7 — download the weights and generate the 32 variants at seeds 0 to 2 on the server; its prediction step may stop on a dropped MLflow connection, and the next step predicts every set (commit 3391ce4)
git bundle create /tmp/prompt-language-paper-models.bundle main
scp /tmp/prompt-language-paper-models.bundle ijs-black:code/anonipy-runs/
scp experiments/programmes/substitution-evaluation/prompt-language-paper-models/run_on_server.sh ijs-black:code/anonipy-runs/prompt-language-paper-models-run.sh
ssh -R 5050:localhost:5050 ijs-black bash code/anonipy-runs/prompt-language-paper-models-run.sh download 3391ce4
ssh -R 5050:localhost:5050 ijs-black bash code/anonipy-runs/prompt-language-paper-models-run.sh tracked 3391ce4

# F3, F4, F5, F7 — predict every rebuilt set; the finished generations are skipped (commit e3e980e)
ssh -R 5050:localhost:5050 ijs-black bash code/anonipy-runs/prompt-language-paper-models-run.sh tracked e3e980e
# copy the generated sets and the predictions back
rsync -a ijs-black:code/anonipy-evaluation/data/experiments/prompt-language-paper-models/ data/experiments/prompt-language-paper-models/

# F1, F2, F5, F6 — rate the substitutes of seed 0 with Claude Opus; a rerun resumes after a stop (commit 80801e5)
.venv/bin/python experiments/programmes/substitution-evaluation/prompt-language-effect/rate_substitute_fit.py --config experiments/programmes/substitution-evaluation/prompt-language-paper-models/configs/judge-substitute-fit.yaml --tier tracked

# tables/ and figures/ for every finding (commit 95654ee)
.venv/bin/python experiments/programmes/substitution-evaluation/prompt-language-paper-models/analysis.py
```
