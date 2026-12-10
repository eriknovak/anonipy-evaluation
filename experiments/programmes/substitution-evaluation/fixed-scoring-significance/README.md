---
title: Which model differences survive the fixed scoring and test-set noise?
slug: fixed-scoring-significance
short: Fixed scoring, significance
category: validation
branch: exp/fixed-scoring-significance
base_commit: 362cb23
status: draft
kind:
ticket:
pr:
mlflow:
builds_on: []
varies: []
uses: []
tests: []
evidence: {}
types: [baseline]
concluded:
---
# Which model differences survive the fixed scoring and test-set noise?

## Hypothesis

- **Question**: Once the exact-match scoring bug is fixed and the test sentences are resampled, which differences in GLiNER F1 between the substituted test sets the paper's models produced are larger than the test-set noise?
- **Decision it informs**: Which model differences the paper's abstract and results may state as differences, and whether the lead of the two Gemma3 models stays the headline result.
- **Disclosure**: numbers seen: the paper's Table 1 aggregate precision, recall and F1 for all 18 models on both datasets were seen before these clauses were written, and several gaps between models are 0.02 F1 or less.
- **Statement**: After the fix, the Gemma3 lead on Synthetic PII holds, and most gaps of 0.02 F1 or less between models fall inside the test-set noise.
- **Rationale**:
  - **The paper reads small gaps as differences from a single run.** Each model generated its substitutes once and was scored once, with no interval, so a gap of 0.01 to 0.02 F1 may come from which sentences happen to be in the test set.
  - **The scoring bug moves exact scores, not relaxed ones.** The exact matcher counts an example with neither gold nor predicted entities as one true positive, so models whose substitutes leave more sentences empty gain more; the ranking may shift.
  - **The intervals cover the test sentences, not the generation.** Each model sampled its substitutes once, at temperature 0.7 under Hugging Face, so a significant gap separates two sets of substitutes, not two models in general; the planned follow-up with newer models regenerates with seeds.
  - **The gold set differs per model.** The gold entities are rebuilt by searching each substituted sentence for its substitutes, so a substitute that cannot be found drops out of the gold; [Q4] scores those as misses to show whether this moves the ranking ([D5]).
  - **The data can carry the clauses, by the counts on disk.** The repository stores replacement files for every run on both datasets, but no per-sentence predictions, no Synthetic PII test split and no fine-tuned GLiNER checkpoint ([scoping table](tables/scoping-inputs.csv)); every clause waits on those files from the first author ([D3]).
- **Predictions**: The population is the substituted test sets of the 18 models in the paper, on Synthetic PII and CoNLL-2003; the target is GLiNER F1 with fixed exact matching; every interval is a paired bootstrap 95% interval over test sentences ([D2]).
  - **H1 — The Gemma3 substituted sets still lead on Synthetic PII after the fix**: confirmed if the higher-scoring Gemma3 model's (on a tie at three decimals, the one with the higher relaxed F1) fixed exact F1 on Synthetic PII exceeds every non-Gemma model's with a Holm-adjusted paired permutation p below 0.05; refuted if any non-Gemma model scores higher with an adjusted p below 0.05 — a refutation removes the Gemma3 headline; inconclusive otherwise ([D1]; measured by [M1]).
  - **Q1 · measured — Which of the gaps the paper names exceed the test-set noise?**: read on `tables/pairwise-tests.csv`; reported as the difference in fixed exact F1 between two models' substituted sets, with its bootstrap 95% interval and Holm-adjusted permutation p, for the pairs listed in `tables/pair-list.csv` before the runs: Gemma3-4B against Gemma3-12B, the four models tied on CoNLL-2003, and each model against the original test set ([D1]; measured by [M1]).
  - **Q2 · diagnostic · measured — How much did the scoring bug inflate exact F1?**: read on `tables/scoring-fix-delta.csv`; reported as old minus fixed exact F1 per model and dataset — it sizes the correction the paper must state ([D4]; measured by [M1]).
  - **Q3 · diagnostic · measured — How does F1 vary by language on Synthetic PII?**: read on `tables/f1-by-language.csv`; reported as fixed exact F1 with its bootstrap 95% interval per model and language — it tests the paper's reading that Slovenian and Greek are harder ([D2]; measured by [M1]).
  - **Q4 · diagnostic · measured — Does the ranking hold when lost source entities count as misses?**: read on `tables/f1-with-dropped-entities.csv`; reported as fixed exact F1 per model with every source entity whose substitute is missing from the gold counted as a false negative, beside the per-model gold-entity count — it shows whether losing entities raises a model's score ([D5]; measured by [M1]).
  - **Verdict rule**: H1 confirmed or refuted with Q1 answered is answered: the paper states only the differences Q1 separates and keeps or drops the Gemma3 headline by H1. H1 inconclusive with Q1 answered is partial, the tie reading: the paper reports the top models as a group. Q1 unanswered, because the evaluation files never arrive, is unanswered.
  - **Read beside the clauses, not as clauses**: the Table 1 reproduction gate ([D6]); gold entities per model; empty and malformed replies per model; the share of distinct entities that get a distinct substitute; the share of entities copied unchanged.
- **Outcome**: open

## Rounds

### R1 — the paper's 18 models re-scored with intervals

- **Opened**: 2026-12-10
- **Tests**: Whether the comparisons the paper draws hold once the scoring is fixed and noise is measured, before any new model is added.
- **Clauses**: H1, Q1, Q2, Q3, Q4
- **Budget**: 4 GPU hours on two GPUs of the lab server; the round ends early if the first author's files cannot be obtained.
- **Pre-registered at**:
- **Closed**:

## Design

- **What counts**: a true positive is a predicted (text, label) pair that equals a gold pair in the same sentence, after duplicates in each sentence are removed; an example with no gold and no predicted entity adds nothing. For example, the substitute "Ana Novak" predicted as a person where the gold holds "Ana Novak" as a person counts; "Ana" alone, or "Ana Novak" as an organisation, does not.
- **Inputs**: The substituted test sets of the 18 models on Synthetic PII and CoNLL-2003, the original test sets and the two fine-tuned GLiNER checkpoints the paper used, described in `## Datasets`.
- **Method / factors**:
  - Re-score every substituted test set with the paper's GLiNER checkpoint and fixed exact matching, keeping each sentence's predictions ([M1])
  - Factors: the generating model is the scientific factor; the evaluator checkpoint, the test split and the GLiNER threshold are fixed to the paper's, so the numbers stay comparable with Table 1.
- **Metrics**: primary exact F1; secondary relaxed F1, precision, recall — each defined in `experiments/GLOSSARY.md`
- **Protocol**: one tracked inference run per dataset, on one GPU each; GLiNER inference is deterministic, so one seed. The bootstrap, the permutation tests and the per-language table are recomputed by `analysis.py` from the saved predictions.
- **Compute**: 4 GPU hours — two GPUs of the lab server, each run in a tmux session shown in its own Rex window.
- **People**: none — no annotation.
- **Data access**: first author's files — the GLiNER checkpoints, the Synthetic PII test split and the substituted test sets exist only with the first author.
- **External dependency**: none — no hosted model or API.

## Datasets

- **Synthetic PII** (external; silver labels): one item is one synthetic sentence in one of seven languages and five domains, with its personal-data entities as token spans under free-text labels written in the sentence's language, such as "osebno ime" or "datum". It is the first author's test split, copied unchanged from the first author's checkout at commit 52cec76 to `raw/synthetic-pii-test-sets/original.json` with a checksum. [size and grouping](tables/dataset-synthetic-pii-summary.csv) [fields](tables/dataset-synthetic-pii-fields.csv) [sentences and entities by language](tables/dataset-synthetic-pii-statistics.csv)
- **CoNLL-2003** (benchmark; gold labels): one item is one English news sentence of the official test split that holds at least one entity, labelled person, organization, location or miscellaneous. It is the first author's GLiNER-format copy, taken unchanged with the files above to `raw/conll2003-test-sets/original.json`. [size and grouping](tables/dataset-conll2003-summary.csv) [fields](tables/dataset-conll2003-fields.csv) [entities by label](tables/dataset-conll2003-statistics.csv)
- **Substituted test sets** (derived from Synthetic PII and CoNLL-2003; silver labels): one item is a sentence of an original test set with each entity replaced by one model's substitute, its gold rebuilt by searching the sentence for each substitute, so a substitute found twice counts twice and one never found drops out. There are 18 per dataset, one per model of Table 1, copied unchanged with the originals and renamed to the run map's ids; each keeps the original's sentences in the original's order. [gold entities and length by test set](tables/dataset-substituted-test-sets-statistics.csv) [fields](tables/dataset-synthetic-pii-fields.csv)

## Methods

### M1 — Predict and keep each test sentence's entities

- **Input**: one test set, original or substituted, as a JSON list of sentences; each sentence carries its text, its tokens, its language and its gold entities as token spans with a label, for example tokens 0 to 1 labelled person.
- **Output**: one JSON line per sentence, in test-set order, holding its index, language, the labels GLiNER was prompted with, its gold entities and GLiNER's predicted entities with their scores; the run's exact and relaxed precision, recall and F1 under both scorings go to MLflow.
- **How**:
  1. Keep the gold entities whose label passes the label filter: the paper's script keeps only the Synthetic PII label list on its overall path and every label on its per-language path ([D7]).
  2. Turn each kept span into a (text, label) pair by joining its tokens with spaces.
  3. Prompt GLiNER with the sorted set of the sentence's kept gold labels and keep every prediction scoring at least the threshold; a sentence with no kept label is prompted with none ([D8]).
  4. Score the predictions once over all sentences and, per language, over that language's sentences, with the chosen scoring.
  5. Repeat for every test set of the dataset with the evaluator loaded once, under each label filter the run map gives the dataset: every label on Synthetic PII; on CoNLL-2003, both the Synthetic PII list and every label ([D7]).
- **Code**:
  - step 1–3: `src/utils/evaluate.py::predict_sentences`
  - step 4: `src/utils/evaluate.py::score_sentences`
  - step 5: `experiments/programmes/substitution-evaluation/fixed-scoring-significance/predict_substituted_test_sets.py::main`
- **Settings**: `--threshold` (GLiNER's prediction threshold, 0.5), `label_filters` (the label filters each dataset is predicted under, in `configs/runs.yaml`), `evaluator` (the paper's GLiNER checkpoint per dataset, 265 for Synthetic PII and 1392 for CoNLL-2003, in `configs/runs.yaml`).

### M2 — Map each stored run to its paper row

- **Input**: the 38 rows of the paper's Table 1 and its appendix tables, 19 per dataset with the original test set, each with exact and relaxed precision, recall and F1 at two decimals; and the stored aggregate scores files under `results/`.
- **Output**: `configs/runs.yaml`, naming for each row the stored run, its replacement file and the stored scores entry it reproduces; the analysis script prints every value that differs.
- **How**:
  1. For each row, pick the stored run whose six stored scores each lie within 0.005 of the paper's.
  2. Where two stored runs both lie within 0.005, keep the one whose framework and quantization the paper's model table names, and say so in the row's note: on CoNLL-2003, Llama3-8B (a Hugging Face run against an Ollama twin) and Llama3.2-3B (unquantized against a quantized twin).
  3. Check every row again from the files each time the analysis runs.
- **Code**: `experiments/programmes/substitution-evaluation/fixed-scoring-significance/analysis.py::run_map_mismatches`
- **Settings**: none; the map is `configs/runs.yaml`.

### M3 — Recompute both scorings and check Table 1

- **Input**: the saved predictions of [M1], one file per test set and label filter, and the paper's values in `configs/runs.yaml` ([M2]).
- **Output**: `tables/paper-score-reproduction-by-run.csv`, one row per test set and label filter with the recomputed paper scores beside Table 1's and whether all six match; `tables/scoring-fix-delta.csv`, one row per test set and label filter with exact F1 under both scorings and the count of sentences with no gold and no predicted entity.
- **How**:
  1. Count true positives, false positives and false negatives per sentence under the paper's scoring, where a sentence with no gold and no predicted entity counts one true positive, and under the fixed scoring, where it counts nothing ([D4]).
  2. Sum the counts over the test set; precision is $TP/(TP+FP)$, recall $TP/(TP+FN)$ and F1 their harmonic mean, with $TP$, $FP$ and $FN$ the summed true positives, false positives and false negatives.
  3. A row reproduces Table 1 when each of its six paper-scoring values lies within 0.005 of the paper's; on CoNLL-2003 the check runs under both label filters, and the filter that reproduces names the paper's path ([D6], [D7]).
  4. A test set passes when any of its label filters reproduces; every fixed-score table leaves out the sets that do not ([D6]).
  5. The inflation is paper-scoring exact F1 minus fixed-scoring exact F1, from the same predictions.
- **Code**:
  - step 1–2: `src/utils/ner_evaluation.py::count_ner_matches`
  - step 3: `experiments/programmes/substitution-evaluation/fixed-scoring-significance/analysis.py::reproduction_rows`
  - step 4: `experiments/programmes/substitution-evaluation/fixed-scoring-significance/analysis.py::passing_test_sets`
  - step 5: `experiments/programmes/substitution-evaluation/fixed-scoring-significance/analysis.py::scoring_fix_rows`

### M4 — Score lost source entities as misses

- **Input**: the saved predictions of [M1] under every label, for each substituted test set and for the original test set of the same dataset, aligned by sentence index.
- **Output**: `tables/f1-with-dropped-entities.csv`, one row per substituted test set with its gold-entity count, its lost entities and fixed exact F1 with and without them.
- **How**:
  1. Per sentence, the lost entities are the distinct (text, label) pairs of the original gold minus the distinct pairs of the substituted gold, floored at zero; this is a lower bound, since two source entities given one shared substitute count as one ([D5]).
  2. Add each sentence's lost entities to its false negatives under the fixed scoring, then recompute exact F1 from the summed counts as in [M3].
  3. The gold-entity count is the summed distinct gold pairs per sentence, the denominator of recall before the lost entities are added.
- **Code**:
  - step 1: `src/utils/ner_evaluation.py::count_lost_entities`
  - step 2–3: `experiments/programmes/substitution-evaluation/fixed-scoring-significance/analysis.py::dropped_entity_rows`

### M5 — Test each named gap against test-set noise

- **Input**: the 59 pairs of `tables/pair-list.csv`, fixed before the runs, and for each test set its per-sentence true positives, false positives and false negatives under the fixed scoring and every label, from [M3].
- **Output**: `tables/pairwise-tests.csv`, one row per pair with the difference in fixed exact F1, its bootstrap 95% interval, the permutation p, the Holm-adjusted p and whether the gap counts as a difference.
- **How**:
  1. Resolve the top Gemma3 of H1: the Gemma3 test set with the higher fixed exact F1 on Synthetic PII, at three decimals, with relaxed F1 breaking a tie.
  2. The interval is a paired bootstrap (resampling the test sentences with replacement, 1,000 times, and scoring both test sets on each resample): the 2.5th and 97.5th percentiles of the 1,000 differences in F1, each recomputed from the resampled sentences' summed counts ([D2]).
  3. The p-value is a paired permutation test (10,000 times, each sentence's counts are swapped between the two test sets with probability one half): two-sided, it is twice the smaller of the two one-sided tail shares, each with one added to its count and to the number of permutations, capped at 1.
  4. Holm's correction runs over all 59 pairs at once: the $k$-th smallest of the $m = 59$ p-values is multiplied by $m - k + 1$, then the products are made non-decreasing in that order and capped at 1; it is left empty while any pair lacks predictions, and a pair left out by the Table 1 check enters with p = 1, so the family never shrinks ([D6]).
  5. A gap counts as a difference when its Holm-adjusted p is below 0.05 ([D1]).
- **Code**:
  - step 1: `experiments/programmes/substitution-evaluation/fixed-scoring-significance/analysis.py::top_gemma3`
  - step 2: `src/utils/ner_evaluation.py::paired_bootstrap`
  - step 3: `src/utils/ner_evaluation.py::permutation_test`
  - step 4: `src/utils/ner_evaluation.py::holm`
  - step 5: `experiments/programmes/substitution-evaluation/fixed-scoring-significance/analysis.py::pairwise_test_rows`
- **Settings**: `BOOTSTRAP_RESAMPLES` (resamples per interval, 1000), `PERMUTATIONS` (permutations per test, 10000), `SEED` (one seed for every pair, so all pairs see the same resampled sentences, 0), `SIGNIFICANCE_LEVEL` (the Holm-adjusted p below which a gap counts, 0.05), constants of `analysis.py`.

### M6 — Score each language of Synthetic PII

- **Input**: the saved predictions of [M1] for each Synthetic PII test set under every label, each sentence carrying its language.
- **Output**: `tables/f1-by-language.csv`, one row per test set and language with its sentence count, fixed exact F1 and bootstrap 95% interval.
- **How**:
  1. Split each test set's per-sentence fixed-scoring counts from [M3] by the sentence's language; every language keeps the same label filter, every label, so languages differ only in their sentences.
  2. Fixed exact F1 per language is recomputed from that language's summed counts, with a percentile bootstrap 95% interval over that language's sentences, 1,000 resamples, as in [M5].
- **Code**: `experiments/programmes/substitution-evaluation/fixed-scoring-significance/analysis.py::language_rows`

## Decisions

### D1 — Test each named pair at 0.05 with Holm correction

- **Decision**: A gap counts as a difference when its paired permutation test, 10,000 permutations, gives a p below 0.05 after Holm correction over all pairs Q1 and H1 name.
- **Why**: The paper compares many pairs at once; Holm keeps the chance of any false difference at 5% without the loss of power of Bonferroni.
- **Alternatives**:
  - Bonferroni correction — stricter than needed for the same guarantee.
  - No correction — with about 25 pairs, one false difference is likely.
- **History**:
  - 2026-12-10 (before runs) set with the plan.
  - 2026-12-10 (before runs; user) the family is about 59 pairs, fixed in `tables/pair-list.csv` before the runs, per the design review.

### D2 — Resample whole sentences, paired across models

- **Decision**: The bootstrap draws 1,000 resamples of test sentences, and every model is scored on the same resampled sentences, so an interval on a difference is paired.
- **Why**: Every model substituted entities in the same source sentences, so their errors are correlated; unpaired intervals would overstate the noise in a difference.
- **History**:
  - 2026-12-10 (before runs) set with the plan.

### D3 — Keep the paper's GLiNER checkpoints as the evaluator

- **Decision**: Re-score with the two fine-tuned GLiNER checkpoints the paper used, obtained from the first author, rather than a newly trained evaluator.
- **Why**: A new evaluator would change every number in the paper, and the question is about the comparisons the paper already draws.
- **Alternatives**:
  - Fine-tune a new GLiNER on the official CoNLL-2003 training split — runs without the first author, but no Synthetic PII and no comparability.
- **History**:
  - 2026-12-10 (before runs; user) chosen over rebuilding CoNLL-2003 alone.

### D4 — Count nothing for examples without entities

- **Decision**: In exact matching, an example with neither gold nor predicted entities adds no true positive, as relaxed matching already does. The fix is a scoring choice the caller names; the default stays the paper's, so Table 1 reproduces unchanged.
- **Why**: Counting such an example as a match inflates exact scores and rewards substitutes that remove entities.
- **History**:
  - 2026-12-10 (before runs) set with the plan.

### D5 — Score lost source entities as misses too

- **Decision**: Beside the paper's score, report a second fixed exact F1 where every source entity whose substitute is missing from the rebuilt gold counts as a false negative.
- **Why**: The paper's gold drops a substitute the search cannot find, so a model that loses entities is never charged for them.
- **History**:
  - 2026-12-10 (before runs; user) added from the design review.
  - 2026-12-10 (before runs; user) counted as failed searches and merged entities, split exactly only for source names in one sentence, since the replacement files keep one substitute per name; the full-set count is reported beside it as an upper bound.

### D6 — Reproduce Table 1 before reading the fixed scores

- **Decision**: Each stored run is mapped to its paper row; the paper scoring recomputed from the saved predictions must match Table 1 at two decimals before any fixed score is read. A test set passes when any of its label filters matches; a failing set leaves every fixed-score table, and its pairs stay in the Holm family untested, with p = 1.
- **Why**: The repository holds 26 CoNLL-2003 runs for 18 paper models, including structured-output and quantized twins, so a wrong file would test the wrong set.
- **History**:
  - 2026-12-10 (before runs; user) added from the design review.
  - 2026-12-10 (before runs; user) a test set passes on any label filter; a left-out set's pairs keep their place in the Holm family with p = 1, chosen at the code review.

### D7 — Score CoNLL-2003 with all four labels

- **Decision**: The fixed scores of CoNLL-2003 prompt and score all four labels, person, organization, location and miscellaneous; the reproduction gate scores both with and without the Synthetic PII label filter and reports which one matches Table 1.
- **Why**: The evaluation script's overall path keeps only labels on the Synthetic PII list, which holds person and organization but not location or miscellaneous, so under it half of CoNLL-2003's label set is never scored.
- **History**:
  - 2026-12-10 (before runs) found while reading `scripts/evaluate_model.py` in step 1.

### D8 — Prompt GLiNER with the labels in sorted order

- **Decision**: GLiNER is prompted with each sentence's gold labels in sorted order, where the paper's script passed them in Python's set order.
- **Why**: Python orders a set of strings differently in every process, and GLiNER's predictions can depend on the order of the labels in its prompt, so the paper's scores may move slightly between two runs; sorting makes a rerun give the same predictions.
- **Alternatives**:
  - Keep the set order — matches the paper's code, but two runs of the same set may disagree, and the reproduction gate ([D6]) could fail on order alone.
- **History**:
  - 2026-12-10 (before runs) found while saving the predictions in step 2.

## Findings

## Verdict

## Reproduce
