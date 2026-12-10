---
title: Do six newer open models substitute entities as plausibly as the best of the paper's 18?
slug: new-models-substitution
short: Six newer models
category: methods
branch: exp/new-models-substitution
base_commit: 46fe31c
status: draft
kind:
ticket:
pr:
mlflow:
builds_on: [fixed-scoring-significance]
varies: []
uses: []
tests: []
evidence: {}
types: [baseline]
concluded:
---
# Do six newer open models substitute entities as plausibly as the best of the paper's 18?

## Hypothesis

- **Question**: When six open models released after the paper replace the named entities of the Synthetic PII test set, does a fine-tuned GLiNER recognizer find their substitutes as often as it finds those of Gemma3-12B, the best of the paper's models, with every model generating three times under the same seeds?
- **Decision it informs**: Whether the paper adds newer models to its results and keeps Gemma3-12B as its best local model, and which model the anonipy library recommends as its default substitute generator.
- **Builds on**:
  - `fixed-scoring-significance`: it found Gemma3-12B's set leading but within about 0.02 F1 of its closest rivals, and each model generated its substitutes once, so it separated sets of substitutes, not models; this experiment regenerates with three seeds and adds newer models.
- **Disclosure**: numbers seen: the earlier experiment's fixed exact F1 for every paper model on both datasets, and the width of its paired bootstrap intervals, were seen before these clauses were written; no newer model has been run.
- **Statement**: At least one of the six newer models substitutes entities as plausibly as Gemma3-12B, within 0.02 F1 on Synthetic PII.
- **Rationale**:
  - **Newer open models follow short instructions more reliably.** The paper's weakest models lost F1 to replies that repeated the source entity, spanned several lines or were empty; models released in 2025 follow a one-line instruction and a reply schema more closely.
  - **The paper's top models already sit close together.** Gemma3-12B led the closest tested model by 0.024 F1, inside a 95% interval of about ±0.014, so a newer model need not be larger to match it.
  - **One generation per model hides the variation between generations.** Sampling gives different substitutes on each run, and the paper sampled each model once; three seeds per model let the analysis measure that variation and fold it into the interval ([D2]).
  - **The data can carry the comparisons, by the counts on disk.** Synthetic PII holds 606 sentences and 3,467 entities, and CoNLL-2003 2,756 sentences and 5,648 entities, so one generation costs 9,115 model calls; nine setups at three seeds are about 246,000 calls, which fit the cap only with batched inference ([scoping table](tables/scoping-generation.csv)).
- **Predictions**: The population is the substitutes six newer models and Gemma3-12B generate for the Synthetic PII test set, three seeds each; the target is GLiNER exact F1 under the fixed scoring of the earlier experiment; every interval is a paired bootstrap over test sentences, 10,000 resamples, of the difference in F1 averaged over the three seeds ([D1], [D2]).
  - **C1–C6 — A newer model against `gemma3-12b-vllm` on Synthetic PII exact F1**: better if the 98.3% interval of the difference (its lower end a one-sided 99.2% bound, 95% split over the six comparisons) lies above +0.02; worse if it lies below −0.02 — equivalent, read as at least as plausible, when its lower end lies above −0.02 and it does not lie above +0.02; undecided otherwise, and for a model that cannot run on the generation path ([D1]; measured by [M4]).
    - C1 — qwen3-8b
    - C2 — qwen3-14b
    - C3 — gemma3n-e4b
    - C4 — gpt-oss-20b
    - C5 — mistral-small-24b
    - C6 — olmo2-13b
  - **C7 · diagnostic — Qwen3-8B with thinking on against `qwen3-8b` on Synthetic PII exact F1**: better if the 95% interval of the difference lies above +0.02; worse if it lies below −0.02 — equivalent inside ±0.02, undecided when it straddles; it says whether reasoning buys plausibility for its cost ([D1]; measured by [M4]).
  - **Q1 · diagnostic · measured — How much does F1 move between three generations of one model?**: read on `tables/seed-spread-by-variant.csv`; reported as the range and standard deviation of exact F1 over the three seeds per variant, a standard deviation pooled over every variant, and the spread that independent draws per entity predict — it sizes the caveat of the earlier experiment, that one generation separates sets, not models, and decides which interval [D2] reads ([D2]; measured by [M4]).
  - **Q2 · diagnostic · measured — Do the same comparisons hold on CoNLL-2003?**: read on `tables/conll2003-f1-difference-by-variant.csv`; reported as each newer model's difference in exact F1 from `gemma3-12b-vllm`, scored under every label, with its 98.3% interval — it shows whether the ranking carries to English news text near the ceiling ([D1]; measured by [M4]).
  - **Verdict rule**: At least one of C1–C6 better or equivalent is adopted — the model the rule of [D4] picks: the paper adds the newer models and states which match Gemma3-12B, and the library recommends the picked model, or keeps Gemma3-12B when no passing model is better or faster. All of C1–C6 worse is rejected: Gemma3-12B stays the paper's best local model and the library's recommendation. None better or equivalent with at least one undecided is partial, the undecided reading: the paper reports the newer models as not separated from Gemma3-12B, and the library keeps its default. No clause is read when the reference fails the check of [D3] on the low side; the round then closes with pivot.
  - **Read beside the clauses, not as clauses**: the reference check of [D3]; seconds and generated tokens per substitute and the size of the weight files per model ([D4]); empty, malformed, schema-breaking and cut-off replies per model; reasoning tokens per call; the share of entities copied unchanged; the share of distinct entities that get a distinct substitute; exact F1 with lost entities counted as misses, where a disagreement with a clause reading is reported as a caveat; `gemma3-4b-vllm` against `gemma3-12b-vllm` under the rule of C1–C6, as the cheaper model a library pick must also beat.
- **Outcome**: open

## Rounds

### R1 — six newer models and Gemma3-12B, regenerated with three seeds

- **Opened**: 2026-12-10
- **Tests**: Whether any newer open model matches Gemma3-12B once every model generates three times under the same seeds, before the paper's model list is final.
- **Clauses**: C1, C2, C3, C4, C5, C6, C7, Q1, Q2
- **Budget**: 12 GPU hours on one GPU of the lab server; the round ends early if the reference fails the gate of [D3].
- **Pre-registered at**:
- **Closed**:

## Design

- **What counts**: a true positive is a predicted (text, label) pair that equals a gold pair in the same sentence, after duplicates in each sentence are removed; an example with no gold and no predicted entity adds nothing, as in the earlier experiment. For example, the substitute "Ana Novak" predicted as a person where the gold holds "Ana Novak" as a person counts; "Ana" alone, or "Ana Novak" as an organisation, does not.
- **Inputs**: The original Synthetic PII and CoNLL-2003 test sets and the paper's two fine-tuned GLiNER checkpoints, as copied by the earlier experiment and described in `## Datasets`, and the substituted test sets [M2] rebuilds from each model's substitutes.
- **Method / factors**:
  - Generate one substitute per entity with each model and seed, in batches, with the paper's prompt and reply schema ([M1])
  - Rebuild each test set with the substitutes, as the paper's script does ([M2])
  - Predict every rebuilt test set with the paper's GLiNER checkpoint, keeping each sentence's predictions ([M3])
  - Compare each model with the regenerated Gemma3-12B over seeds and sentences ([M4])
  - Factors: the generating model is the scientific factor, and thinking on or off for Qwen3-8B a second one; the seed is a nuisance factor, three per model; the prompt and reply schema are the paper's Ollama path's, the temperature one fixed value for every model, and the evaluator checkpoint and threshold the paper's, so the numbers stay comparable with the earlier experiment ([D5]).
- **Metrics**: primary exact F1; secondary relaxed F1, precision, recall — each defined in `experiments/GLOSSARY.md`
- **Protocol**: three seeds (0, 1, 2) per variant, one tracked generation run per variant and dataset, and one tracked prediction run per dataset; GLiNER inference is deterministic. The reference runs first, then C1–C6, then the diagnostics. Every generation setting is frozen in the run map before any model sees a test sentence, and smoke runs use sentences outside both test sets. The bootstrap and every table are recomputed by `analysis.py` from the saved substitutes and predictions.
- **Compute**: 12 GPU hours — one 96 GB GPU of the lab server, every run one after another in one background window.
- **People**: none — no annotation.
- **Data access**: earlier copies — the original test sets and GLiNER checkpoints the earlier experiment copied from the first author; eight model weights from Hugging Face, about 160 GB.
- **External dependency**: none — every model runs locally on the lab server.

## Datasets

- **Synthetic PII** (external; silver labels): one item is one synthetic sentence in one of seven languages and five domains, with its personal-data entities as token spans under free-text labels written in the sentence's language, such as "osebno ime" or "datum". It is the first author's test split as the earlier experiment copied it, unchanged, to `raw/synthetic-pii-test-sets/original.json`; each tracked generation checks its SHA-256 against that copy. [size and grouping](tables/dataset-synthetic-pii-summary.csv) [fields](tables/dataset-synthetic-pii-fields.csv) [sentences and entities by language](tables/dataset-synthetic-pii-statistics.csv)
- **CoNLL-2003** (benchmark; gold labels): one item is one English news sentence of the official test split that holds at least one entity, labelled person, organization, location or miscellaneous. It is the first author's GLiNER-format copy, taken unchanged by the earlier experiment to `raw/conll2003-test-sets/original.json` and checked the same way. [size and grouping](tables/dataset-conll2003-summary.csv) [fields](tables/dataset-conll2003-fields.csv) [entities by label](tables/dataset-conll2003-statistics.csv)

## Methods

### M1 — Generate one seeded substitute per entity

- **Input**: one original test set as a JSON list of sentences, each with its tokens and its gold entities as token spans with a label, for example tokens 0 to 1 labelled person; one model and one run seed.
- **Output**: one record per entity span, in test-set order, holding the source text, label and request seed, the substitute, the reasoning text before it, whether the reply kept the schema, whether the token limit cut it, and its generated token count, reasoning included; the analysis counts reasoning tokens per call from the saved reasoning text with the model's tokenizer.
- **How**:
  1. Each distinct span of a sentence makes one request; a span labelled twice is substituted once, under its first label, as the paper's script does.
  2. A request's seed is the first four bytes of the SHA-256 hash of the run seed, sentence index and entity index, kept below $2^{31}$, so draws are independent across entities and a rerun repeats them ([D2]).
  3. The model answers the paper's Ollama prompt, "What is a random {label} replacement for {text}? Respond only with the replacement.", with the source text and label filled in, under a system prompt, constrained to a JSON object with one string field, replacement, with at most four whitespace characters between its parts: unbounded whitespace let some models loop until the token limit, and none at all pushed them onto odd tokens ([D5]).
  4. The last valid schema object in the reply is the substitute and the text before it the reasoning; a reply without one is kept whole as free text and flagged.
  5. One trailing period is removed and an empty substitute becomes a space, as in the paper's script.
  6. Each run records the engine's wall-clock seconds over all requests, model loading excluded, divided by the number of substitutes; generated tokens per substitute; the size of the model's weight files; and the counts of empty, schema-breaking and cut-off replies and of substitutes equal to their source text ([D4]); the analysis counts as malformed a substitute that spans several lines, from the saved substitutes.
- **Settings**: `configs/baseline-model.yaml` holds `generation`, shared by every variant (`temperature`, `top_p`, `seeds`), and `variants`, each with its Hugging Face `model` and its engine settings: `max_tokens`, the most tokens a reply may generate; `thinking_token_budget`, the most reasoning tokens; `chat_template_kwargs`, switches such as thinking on or off; `engine_kwargs`, arguments of the vLLM engine such as its reasoning parser. Every variant samples at temperature 0.7 and top-p 0.95 with seeds 0, 1 and 2. A model without reasoning may generate 128 tokens per reply; Qwen3-8B with thinking on gets a budget of 1,024 reasoning tokens and 2,048 in all, since vLLM lets reasoning run past its budget and the answer needs room after it. Each run uses one GPU, whose memory the model and its cache may fill to 95%.
- **Code**:
  - step 1–2: `src/utils/vllm_label_generator.py::substitute_requests`, `::request_seed`
  - step 3: `src/utils/vllm_label_generator.py::substitute_messages`, `::vllm_engine`
  - step 4–5: `src/utils/vllm_label_generator.py::split_reply`
  - step 6: `src/utils/vllm_label_generator.py::generation_summary`, `generate_substituted_test_sets.py::model_weights`, `::main`

### M2 — Rebuild each test set from substitutes

- **Input**: the original test set and the substitutes of one model and run seed from [M1].
- **Output**: one substituted test set, a JSON list in the original's order and shape, with each sentence's text, tokens and gold entities rewritten.
- **How**:
  1. In each sentence, each gold span's source text, its tokens joined by spaces, is replaced by its substitute at its first occurrence in the text, once per span, in gold order. A source text that does not occur verbatim, such as "dr . Mariji" for "dr. Mariji", leaves the text unchanged, as in the paper's script.
  2. The new text is tokenized with SpaCy's tokenizer for the sentence's language.
  3. Each substitute is tokenized the same way and every place its tokens occur in the new text becomes a gold span, under each label its source span had; repeated spans are dropped.
  4. A sentence missing a substitute for one of its spans stops the rebuild with an error.
- **Settings**: the paper's Gemma3-12B replacement files rebuild the paper's stored sets exactly on the 74 of 606 Synthetic PII and 414 of 2756 CoNLL-2003 sentences whose entity texts occur at one span only, comparing gold as sets. The files keep one substitute per source text, so no other sentence can be checked. Some stored paper sets list a gold span twice, 94 of 3239 entries for Gemma3-12B on Synthetic PII. Both scorings compare each sentence's entities as a set, so the repeats change no score.
- **Code**:
  - step 1–4: `src/utils/helpers.py::rebuild_test_set`, `::substitute_example`
  - step 2–3: `src/utils/helpers.py::create_new_gliner_example`

### M3 — Predict every rebuilt test set with GLiNER

- **Input**: the rebuilt test sets of one dataset from [M2], one per variant and seed, and the paper's fine-tuned GLiNER checkpoint for that dataset.
- **Output**: per test set and label filter, one JSON line per sentence holding its gold and predicted entities, and one MLflow run with both scorings' precision, recall and F1.
- **How**:
  1. The run map lists one test set per variant and seed, at the paths its templates give.
  2. The earlier experiment's prediction script loads the checkpoint once and predicts each sentence at threshold 0.5, with the sentence's gold labels as the label set, as in the earlier experiment ([D6]).
  3. Each sentence's gold and predicted entities are saved, and the run is tagged with its variant and its round from `variants.yaml`.
- **Settings**: `configs/baseline-model.yaml` holds `paths`, file templates filled with the tier, dataset, variant, seed and label filter, and `prediction`, each dataset's `evaluator` checkpoint and its `label_filters`; `none` keeps every gold label, on both datasets here.
- **Code**:
  - step 1: `fixed-scoring-significance/predict_substituted_test_sets.py::run_map_runs`
  - step 2–3: `fixed-scoring-significance/predict_substituted_test_sets.py::main`, `src/utils/evaluate.py::predict_sentences`

### M4 — Compare two models over seeds and sentences

- **Input**: per model, the true positives, false positives and false negatives of each sentence under exact matching, one set per seed, from the predictions of [M3]; both models on the same sentences.
- **Output**: the difference in exact F1 between the two models, averaged over seeds, with a sentence interval and a two-level interval at a named level.
- **How**:
  1. A model's F1 on seed $k$ is $F_k = 2\,TP_k / (2\,TP_k + FP_k + FN_k)$, with each count summed over the sentences; its score is $\bar F = \frac{1}{K}\sum_k F_k$ over its $K$ seeds, and the difference is $\Delta = \bar F_a - \bar F_b$.
  2. Sentence interval, the primary one ([D2]): each resample draws the sentences with replacement, one draw shared by both models; a drawn sentence keeps its counts under every seed. $\Delta$ is recomputed on the resample, and the interval is the percentile interval of the resampled $\Delta$ at the named level. With one seed it is the earlier experiment's paired sentence bootstrap.
  3. Two-level interval, reported beside it: each resample first draws each model's $K$ seeds with replacement, independently, since a seed pairs no generation across models; then one shared draw of sentences. $\Delta$ is averaged over the drawn seeds, and the interval is again the percentile interval.
- **Settings**: 10,000 resamples per interval, the same resampling seed for every comparison; level 98.3% for C1–C6, Q2 and `gemma3-4b-vllm` against the reference, 95% for C7 ([D1]).
- **Code**:
  - step 1–2: `src/utils/ner_evaluation.py::paired_bootstrap`
  - step 3: `src/utils/ner_evaluation.py::two_level_bootstrap`

## Decisions

### D1 — Read non-inferiority at a 0.02 F1 margin

- **Decision**: Each newer model is compared with the regenerated Gemma3-12B at Δ = 0.02 exact F1 on a 98.3% interval, whose lower end is a one-sided 99.2% bound that splits a 95% level over the six decisive comparisons. A lower end above −0.02 reads as at least as plausible; the diagnostic comparisons use 95% intervals.
- **Why**: Gaps of 0.02 F1 or less between the paper's models were mostly noise in the earlier experiment. A two-sided equivalence test at that margin would leave a truly equal model undecided in about half the cases, while the question asks only whether a model is at least as plausible.
- **Alternatives**:
  - Two-sided equivalence inside ±0.02 — about as wide as the interval itself, so mostly undecided.
  - Holm-adjusted p-values — give no interval to hold against the margin.
- **History**:
  - 2026-12-10 (before runs; user) the margin rule chosen over a measured ranking and a fixed bar.
  - 2026-12-10 (before runs; user) read as non-inferiority with a one-sided bound, per the design review.

### D2 — Seed each request and resample sentences

- **Decision**: Run seeds 0, 1 and 2; each request's seed comes from the run seed, sentence and entity index. The primary interval resamples sentences 10,000 times, shared by every model, keeping all three seeds per sentence. A two-level interval, seeds then sentences, is reported beside it and becomes the reading if the spread between seeds exceeds what independent draws predict ([Q1]).
- **Why**: All models replace entities in the same sentences, so their errors are correlated. With independent draws per entity, resampling sentences already covers the variation between generations; resampling only three seeds on top would count it twice and rest on two degrees of freedom.
- **Alternatives**:
  - Seeds then sentences as the primary interval — biased by three seeds and wider for no gain under independent draws.
  - Five seeds — firmer estimates of the spread, at two thirds more compute.
- **History**:
  - 2026-12-10 (before runs; user) three seeds chosen over five.
  - 2026-12-10 (before runs; user) per-request seeds and a sentence bootstrap as primary, per the design review.

### D3 — Check the regenerated Gemma3-12B before reading comparisons

- **Decision**: The reference generates first. Its exact F1 on Synthetic PII, averaged over seeds, is read beside the paper set's 0.808, with its share of entities copied unchanged and its share of distinct substitutes. More than 0.03 below 0.808 stops the round before any clause is read; a value above is read on and reported as a moved reference.
- **Why**: The paper's set came from Ollama at its default temperature, with a quantized model and a fallback to free text. A much lower reference would mean the new path breaks the substitutes; a higher one leaves comparisons on one path valid.
- **History**:
  - 2026-12-10 (before runs) set with the plan.
  - 2026-12-10 (before runs; user) made one-sided and read beside the substitute shares, per the design review.

### D4 — Pick the library default by speed among passing models

- **Decision**: Among the models better than or equivalent to Gemma3-12B, a better one is picked first, the fastest if several; otherwise the fastest equivalent one that is faster than Gemma3-12B; otherwise Gemma3-12B stays. Speed is seconds per substitute under the same batched inference on the same GPU, with generated tokens per substitute and weight file size beside it.
- **Why**: Once two models substitute equally plausibly, the library's users gain most from the one that runs fastest; a slower equivalent model gives them nothing over the incumbent.
- **History**:
  - 2026-12-10 (before runs; user) the decision covers both the paper and the library default.
  - 2026-12-10 (before runs; user) Gemma3-12B kept in the speed comparison, per the design review.
  - 2026-12-10 (before runs) the size of the weight files replaces peak GPU memory: vLLM fills the free GPU memory with its cache, so the peak is the same for every model.

### D5 — Generate with the paper's Ollama prompt under batched inference

- **Decision**: Every model gets the paper's Ollama prompt, without the sentence's language, and its reply schema through vLLM structured output, at temperature 0.7 and top-p 0.95. A schema-breaking reply is kept as free text and flagged. Qwen3 runs with thinking off except in [C7], gpt-oss-20b at low effort; reasoning token limits are fixed in the run map.
- **Why**: The paper's Gemma3 sets came from the Ollama path, so its prompt keeps the reference comparable. Batched inference cuts about 246,000 calls to a few GPU hours, and regenerating Gemma3-12B on the same path keeps the comparison fair.
- **Alternatives**:
  - The paper's Hugging Face generator unbatched — adds the language to the prompt, and takes about 30 to 45 GPU hours.
  - Thinking on for every reasoning model — each call costs several times more.
- **History**:
  - 2026-12-10 (before runs; user) vLLM chosen over Hugging Face; Qwen3-8B thinking on added as a diagnostic.
  - 2026-12-10 (before runs; user) the Ollama path's prompt named, with its free-text fallback, per the design review.

### D6 — Keep the paper's evaluator and the fixed scoring

- **Decision**: Every rebuilt test set is predicted with the paper's GLiNER checkpoint per dataset and scored with exact matching that counts nothing for examples without entities.
- **Why**: The earlier experiment's tables use the same evaluator and scoring, so its numbers and this experiment's can be read side by side.
- **History**:
  - 2026-12-10 (before runs; user) the earlier experiment's definition kept over counting lost entities as misses.

### D7 — Report gpt-oss-20b undecided on this generation path

- **Decision**: gpt-oss-20b gets no tracked generation; [C4] is read as undecided, as its clause allows for a model that cannot run on the generation path.
- **Why**: vLLM 0.35's offline path treats gpt-oss reasoning as already ended, so the reply schema binds from the first token and the model answers without reasoning. On 200 timing calls outside the test sets, 15 replies wrote reasoning into the substitute and broke the schema; the other models are not affected.
- **Alternatives**:
  - Constrain only gpt-oss's final answer, as vLLM's server does — about an hour of code, and a path no other model takes.
  - Run gpt-oss without the schema — its failure counts would not compare with the other models'.
- **History**:
  - 2026-12-10 (before runs; user) undecided chosen over constraining only the answer or dropping the schema.
