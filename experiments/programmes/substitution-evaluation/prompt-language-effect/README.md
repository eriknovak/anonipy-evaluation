---
title: Does prompting in the language of the text give better entity substitutes than an English prompt?
slug: prompt-language-effect
short: Prompt language effect
category: methods
branch: exp/prompt-language-effect
base_commit: dba12d5
status: draft
kind:
ticket:
pr:
mlflow:
builds_on: [new-models-substitution, substitute-quality-metrics]
varies: []
uses: []
tests: []
evidence: {}
types: [ablation]
---
# Does prompting in the language of the text give better entity substitutes than an English prompt?

## TL;DR

- **Hypothesis**: open — whether a prompt in the text's language gives better substitutes is not yet measured.
- **Next**: build the prompts and the Claude Opus judge, then run the round.

## Hypothesis

- **Question**: When a language model replaces an entity in Slovene, German, Dutch, French, Italian or Greek text, does a prompt written in that language give a better substitute than the paper's English prompt?
- **Decision it informs**: Whether the paper recommends, and the anonipy library uses, prompts translated into the language of the text, the English prompt with the language named, or the English prompt as it is.
- **Builds on**:
  - `new-models-substitution`: it generated every model's substitutes with one English prompt that never names the language, and left the prompt untested; this experiment varies only that prompt.
  - `substitute-quality-metrics`: it found that a detection score cannot tell a typical string from a substitute that fits its sentence; this experiment adds a blind rating of each substitute in its sentence.
- **Disclosure**: numbers seen: before these clauses were written, the English-prompt substitutes of four models were counted and scored per language ([scoping table](tables/scoping-prompt-language.csv)). No substitute from a translated or language-naming prompt has been generated.
- **Statement**: For Gemma3-12B, a prompt in the text's language gives substitutes that Claude Opus rates as a better fit for their sentence than those of the English prompt.
- **Rationale**:
  - **The English prompt pulls English names into other languages.** Of Gemma3-12B's person substitutes for German text, 58% are names it also gives for English text, and on real Slovene text its most frequent substitute is "Eleanor Vance" ([scoping table](tables/scoping-prompt-language.csv)).
  - **The detection score does not charge this.** GLiNER finds "Elias Vance" as a person in a German sentence, so the paper's score counts it as a success [substitute-quality-metrics:F7].
  - **Earlier work leans the other way on other tasks.** Kmainasi et al. 2024 (arXiv 2409.07054) found English prompts best on average over 11 Arabic tasks, most of them not free generation, so the direction here is open.
  - **The effect may sit in person names.** They are 572 of the 2,852 non-English entities, and English names make about 3.5% of all substitutes, so a gain over all entities can be small ([scoping table](tables/scoping-prompt-language.csv)). Every value is therefore given for all entities and for person names.
- **Predictions**: The population is the 2,852 entities of the six non-English languages of Synthetic PII; the targets are the mean fit rating a blind judge gives each prompt's substitutes, from 1 to 5, and protected exact F1; every interval is a 95% paired bootstrap that resamples sentences, 10,000 resamples. No clause has a pass mark: the values are compared as they are ([D1], [D2], [D7]).
  - **Q1 · measured — How well do Gemma3-12B's substitutes fit their sentence under each prompt?**: read on `tables/fit-by-variant.csv`; reported as the mean fit rating per prompt and the paired difference between every two prompts, each with its 95% interval, for all entities, for person names and per language ([D2]; measured by [M4]).
  - **Q2 · diagnostic · measured — Does the detection score move with the prompt?**: read on `tables/detection-by-variant.csv`; reported as protected exact F1 per prompt and the paired differences, with 95% intervals — it says whether the paper's own score sees the change ([D3]; measured by [M3]).
  - **Q3 · diagnostic · measured — Does the pattern hold for other models and on real Slovene text?**: read on `tables/fit-by-model-and-dataset.csv`; reported as the values of Q1 for three more models, and for all four models on SSJ500k — it says how far the answer reaches ([D4]; measured by [M4]).
  - **Q4 · diagnostic · measured — What changes in the substitutes?**: read on `tables/substitute-traits-by-variant.csv`; reported as the share of person substitutes found among the names the English prompt gives for English text, the share of Greek entities replaced by Latin-script text, the copied share and the top-five substitute share, with 95% intervals — it explains the ratings without the judge ([D3]; measured by [M3]).
  - **Verdict rule**: Q1 answered is answered: the record states each prompt's value, their differences and intervals, and the recommendation rests on them. Q1 unanswered, because the ratings could not be collected, is unanswered.
  - **Read beside the clauses, not as clauses**: the judge's rating of the original entity and of an English name placed in the same gap, per language; the agreement of two ratings of the same gaps, two calls per dataset and language, with the candidates in another order; the request-form English prompt against the question form; schema-breaking, empty and cut-off replies per prompt; the judge's token use and failed calls.
- **Outcome**: open

## Rounds

### R1 — the prompt in English or in the language of the text

- **Opened**: 2026-12-17
- **Tests**: Whether translating the prompt into the language of the text improves the substitutes, before the paper's limitation on English prompts is final.
- **Clauses**: Q1, Q2, Q3, Q4
- **Budget**: 6 GPU hours on one GPU of the lab server, never GPU 5, and about 190 Claude Opus calls on the user's Claude plan; the judge stops when the plan's usage limit is reached and resumes where it left off.
- **Pre-registered at**:
- **Closed**:

## Design

- **What counts**: a substitute fits when it is the same kind of entity, natural in a text of that language, and grammatical in its place. "Elias Weber" for "Wolfgang Müller" in a German sentence fits better than "Elias Vance". A substitute that copies its source gets the lowest rating by rule, since it hides nothing ([D2]).
- **Inputs**: The six non-English languages of the Synthetic PII test set and the Slovene SSJ500k test set; the earlier experiments' stored substitutes and predictions for the English prompt, three seeds per model.
- **Method / factors**:
  - Write the system and user prompt in six languages ([M1])
  - Generate one seeded substitute per entity with each model under the new prompts ([M2])
  - Rebuild each test set, predict it with the multilingual GLiNER, score it with copies charged and count the traits ([M3])
  - Have Claude Opus rate every distinct substitute of an entity side by side and blind ([M4])
  - Factors: the prompt is the scientific factor: English, English naming the language, and translated, with an English request form for Gemma3-12B only. The model is a second factor, read per model. The seed is a nuisance factor. Sampling, reply schema and engine stay fixed at the earlier experiments' settings.
- **Metrics**: primary fit rating; secondary protected exact F1, copied share, English-name share, top-five substitute share — each defined in `experiments/GLOSSARY.md`
- **Protocol**: seeds 0, 1 and 2 for every generated set and for the detection score; the judge rates seed 0, 20 gaps of one language per call. One tracked generation run per model, prompt and dataset, one tracked prediction run per dataset, one tracked judge run. The prompts and the judge's instruction are frozen before the first tracked run. Smoke and trial calls use sentences outside every test set, and one English-prompt set is regenerated at seed 0 to check that at least 99% of it repeats the stored one.
- **Compute**: 6 GPU hours — one 96 GB GPU of ijs-black, any but GPU 5, every run one after another in one background window.
- **People**: none — no annotation; the Slovene prompt is read by the user at the plan approval.
- **Data access**: public data — both test sets are on disk and the four generating models are cached on the lab server.
- **External dependency**: Claude Opus 5.5 — called through `claude -p`, the command-line Claude, on the user's Claude plan; it rates about 3,400 entities, and the sentences of both public test sets are sent to Anthropic.

## Datasets

- **Synthetic PII** (benchmark; silver labels): one item is a short synthetic message in one of seven languages with its personal-data entities, labelled by an LLM. It is the paper's test set as an earlier experiment copied it; the English sentences are generated and scored but left out of every value [D1]. A span labelled twice is substituted once, so the table counts labelled and substituted entities apart [size](tables/dataset-synthetic-pii-summary.csv) [fields](tables/dataset-synthetic-pii-fields.csv) [sentences and entities per language](tables/dataset-synthetic-pii-statistics.csv)
- **SSJ500k** (benchmark; gold labels): one item is a Slovene sentence from mixed sources with its person, location and organization names. It is the test split the earlier experiment converted, with English type words [D6] [size](tables/dataset-ssj500k-summary.csv) [fields](tables/dataset-ssj500k-fields.csv) [sentences and entities per label](tables/dataset-ssj500k-statistics.csv)

## Methods

### M1 — Write the prompt in six languages

- **Input**: One entity's text and type word, the language of its sentence and the name of one of four prompts.
- **Output**: The system and the user message sent to the model, read by [M2].
- **How**:
  1. `english` is the paper's question: "What is a random {type} replacement for {entity}? Respond only with the replacement."
  2. `named` puts the language before the type: "What is a random Slovene {type} replacement for {entity}? …"
  3. `native` sends the system message and the request of [D6] in the language of the text. English text has no translation and gets the paper's question. The three English type words of SSJ500k become "oseba", "lokacija" and "organizacija".
  4. `english-request` is the request of [D8], in English for every language.
- **Code**: `src/utils/vllm_label_generator.py::substitute_messages`

### M2 — Generate one seeded substitute per entity

- **Input**: The original test set of Synthetic PII or SSJ500k, one generated variant of `variants.yaml` and one run seed.
- **Output**: One substitutes file and one rebuilt test set per variant, dataset and seed in `generations/<tier>/<dataset>/<variant>/`; speed and failed-reply counts in MLflow. The four English variants reuse the earlier experiments' tracked files.
- **How**: the earlier experiment's generation and rebuild with another prompt ([substitute-quality-metrics:M2], [substitute-quality-metrics:M3]).
  1. Each distinct gold span makes one request with the messages of [M1]; its seed depends on the run seed and the span's place, so every prompt gets the same seed for the same entity.
  2. The model answers in a JSON object with one replacement field, the same for every prompt.
- **Settings**: `configs/ablation-prompt-language.yaml`: `originals` (the test sets), `paths` (the output files), `generation` (temperature 0.7, top-p 0.95, seeds 0, 1 and 2), `variants` (each model's earlier settings and its `prompt`; a test asserts that only the prompt differs)
- **Code**: `experiments/programmes/substitution-evaluation/new-models-substitution/generate_substituted_test_sets.py::main`, `src/utils/vllm_label_generator.py::generate_substitutes`

### M3 — Score each rebuilt set with copies charged

- **Input**: The rebuilt test sets and substitutes of [M2], three seeds per variant.
- **Output**: One predictions file per variant, dataset and seed in `predictions/<tier>/<dataset>/`; protected exact F1 per set.
- **How**: the earlier experiment's prediction and score, unchanged ([substitute-quality-metrics:M4], [substitute-quality-metrics:M5]).
  1. The multilingual GLiNER predicts every sentence, prompted with the dataset's labels.
  2. A gold entity whose substitute copies or nearly copies its source counts as a miss, and its matching prediction is dropped.
- **Settings**: the earlier `configs/detector.yaml`: the pinned detector and its threshold of 0.5
- **Code**: `experiments/programmes/substitution-evaluation/substitute-quality-metrics/predict_test_sets.py::main`, `src/utils/substitute_metrics.py::protected_counts`

### M4 — Rate every distinct substitute of an entity

- **Input**: The seed-0 substitutes of all 13 variants from [M2] and the original sentences in the six non-English languages.
- **Output**: One JSON line per call in `ratings/<tier>/order<n>.jsonl`: each entity's candidates with their ratings from 1 to 5, the tokens used and any failed attempt.
- **How**:
  1. Replace the entity in its sentence by a gap. Collect the distinct substitutes, ignoring whitespace runs, and add the original entity as the sentence writes it. A person also gets one name without a title from the English sentences, a single word or several as the original is [D5].
  2. Leave out near-copies of the source, copies that only change its spaces, and empty replies: they rate 1 by rule [D2].
  3. Deal the entities into calls of at most 20, each of one dataset and language. No call holds two entities of one sentence, since each would show the other's original.
  4. Claude Opus gets the language, the sentence, the type word and the lettered candidates in a seeded order, and returns one rating per letter. A reply that misses a letter or leaves the scale is asked for again, three tries at most.
  5. Two calls per dataset and language are repeated with the candidates in another order.
- **Settings**: `configs/judge-substitute-fit.yaml`: `model` and `effort` (Claude Opus 5.5 at high effort), `gaps_per_call` (20), `repeat_calls` (2, per dataset and language), `seed` (the rated run seed), `person_labels` (the type words that name a person, per language)
- **Code**: `experiments/programmes/substitution-evaluation/prompt-language-effect/rate_substitute_fit.py::rate_batch`, `::build_gaps`, `::batch_gaps`

## Decisions

### D1 — Read the clauses on the six non-English languages of Synthetic PII

- **Decision**: Q1 and Q2 pool the 2,852 entities of the Slovene, German, Dutch, French, Italian and Greek sentences. The English sentences are left out, and SSJ500k is read beside them.
- **Why**: For English text the translated prompt is the English prompt, so those sentences can only dilute the effect. SSJ500k covers one language, so pooling it would weight Slovene over the others.
- **Alternatives**:
  - Average the languages with equal weight — their sizes are close, from 376 to 537 entities, and pooling keeps one plain count.
  - Add MAPA's court sentences — they need fifteen more translated prompts that nobody here can check.
- **History**:
  - 2026-12-17 (before runs) first version

### D2 — Let Claude Opus rate every substitute blind, with copies rated lowest by rule

- **Decision**: Claude Opus 5.5, with reasoning at high effort, sees the sentence with a gap and every distinct substitute for it, shuffled and unlabelled, the original entity among them. It rates each from 1 to 5 for fit. Equal texts share one rating. A near-copy of the source counts as 1.
- **Why**: The detection score counts an English name in a German sentence as a success [substitute-quality-metrics:F7]. Rating all candidates of a gap side by side puts prompts and models on one scale, and the original shows what a real entity scores.
- **Alternatives**:
  - Mistral Small 3.2 24B as judge — free and local, but weaker at reasoning.
  - Pairwise choices in both orders — many more calls, and they give no value per prompt.
  - The Claude API in batch mode — needs a separate paid account.
  - A human reading — the strongest evidence, but six languages need six readers.
- **History**:
  - 2026-12-17 (before runs) first version
  - 2026-12-17 (before runs; user) Claude Opus replaces Mistral Small as judge, for its reasoning; ratings replace pairwise choices
  - 2026-12-17 (before runs; user) the judge runs through `claude -p`, with no tools, project instructions, memory or plugins loaded

### D3 — Report the copy-charged detection score beside the ratings

- **Decision**: Q2 reports protected exact F1 under the multilingual GLiNER, with no margin.
- **Why**: It is the score the paper adopts, and it shows whether that score sees an effect of the prompt. Differences of 0.02 or less between sets were mostly noise [fixed-scoring-significance:F2].
- **History**:
  - 2026-12-17 (before runs) first version
  - 2026-12-17 (before runs; user) the 0.02 floor dropped, the values are only compared

### D4 — Decide on Gemma3-12B and read three more models beside it

- **Decision**: Only Gemma3-12B's ratings answer the question. Gemma3-4B, Qwen3-8B and OLMo 2 13B run the same three prompts and are reported with intervals.
- **Why**: Gemma3-12B is the model the paper recommends. The others show whether the effect is general: a small model, the model that copies most, and one trained mainly on English.
- **History**:
  - 2026-12-17 (before runs) first version

### D5 — Show how the judge rates known cases in each language

- **Decision**: For every person gap the judge also rates the original name and one name from the English sentences, unmarked among the rest. Both ratings are reported per language, with no bar.
- **Why**: The gap between the two says how well the judge tells a fitting name from an English one, which a reader needs to weigh the other values.
- **History**:
  - 2026-12-17 (before runs) first version
  - 2026-12-17 (before runs; user) the 85% bar dropped with the other pass marks

### D6 — Translate the whole prompt and keep the type word as the dataset has it

- **Decision**: The translated prompt renders the system message, and the user message as a request, in Slovene "Predlagaj naključno zamenjavo za: {entity} (vrsta: {type}). Odgovori samo z zamenjavo." The bracketed type needs no inflection. On Synthetic PII the type is already in the text's language; on SSJ500k the three English type words are translated. The JSON field name stays English for every prompt.
- **Why**: The comparison should change the language and nothing else. A fixed field name keeps the reply schema, and so the earlier substitutes, unchanged.
- **Alternatives**:
  - Also name the language in the translated prompt — it would change two things at once.
- **History**:
  - 2026-12-17 (before runs) first version
  - 2026-12-17 (before runs; user) the request form chosen over a question, so the translated prompt also turns the English question into an instruction

### D7 — Compare the values without a pass mark

- **Decision**: No clause has a threshold. The record gives each prompt's value, the paired differences and their 95% intervals, and says when an interval includes zero.
- **Why**: The question is how the prompts compare, not whether one clears a level. A level would also hide a small gain that sits in person names only.
- **History**:
  - 2026-12-17 (before runs; user) first version, replacing the 0.05 and 0.02 margins

### D8 — Add an English request form for Gemma3-12B

- **Decision**: Gemma3-12B also runs an English prompt in the translated prompt's form: "Suggest a random replacement for: {entity} (type: {type}). Respond only with the replacement."
- **Why**: The translated prompt changes language, layout and sentence form at once ([D6]). This prompt changes all but the language, so the two together separate them.
- **History**:
  - 2026-12-17 (before runs) first version, from the design review

## Findings

## Verdict

## Reproduce
