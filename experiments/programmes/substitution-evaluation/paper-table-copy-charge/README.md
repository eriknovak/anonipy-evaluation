---
title: Does Gemma3-12B still lead the paper's 18 models once copied substitutes count as misses?
slug: paper-table-copy-charge
short: Copy-charged Table 1
category: validation
branch: exp/paper-table-copy-charge
base_commit: 1f0da61
status: draft
kind:
ticket:
pr:
mlflow:
builds_on: [fixed-scoring-significance, substitute-quality-metrics]
varies: []
uses: []
tests: []
evidence: {}
types: [evaluation]
concluded:
---
# Does Gemma3-12B still lead the paper's 18 models once copied substitutes count as misses?

## TL;DR

- **Hypothesis**: open — no analysis has run yet.
- **Next**: Build the scoring of the paper's 18 models with copies charged, then read it.

## Hypothesis

- **Question**: When a substitute that copies or nearly copies its source entity counts as a miss, does Gemma3-12B still score highest among the paper's 18 models on Synthetic PII, and which models change place in the paper's Table 1?
- **Decision it informs**: Whether the paper keeps Gemma3-12B as its best model on Synthetic PII and which models it names as the top group on each dataset, now that Table 1 gets a copy-charged column. The diagnostic clauses settle two sentences beside it: what makes Slovene score lowest, and why some source entities stay in the substituted text.
- **Builds on**:
  - `fixed-scoring-significance`: it re-scored the paper's 18 models but counted copied entities as found, left out the original test set's scores per language, and did not explain why about one in eight source entities stays in the text.
  - `substitute-quality-metrics`: it found that charging copies overturns one model's match with Gemma3-12B, but scored only newer models, never the 18 in the paper's Table 1.
- **Disclosure**: numbers seen: the plain exact F1 of all 18 models and every gap to Gemma3-12B were known from the first experiment, the smallest 0.023 over Llama3-8B. Scoping counted, per model, how many single-sentence source entities still stand in the substituted text, which hints at copying: about 1% of found substitutes for Gemma3-12B and over a third for SmolLM2-1.7B. It also showed that a spacing mismatch accounts for most entities left in place ([scoping table](tables/scoping-unreplaced-entities-by-test-set.csv)). No copy-charged score was computed for any of the 18 models, and the original set's scores per language were not looked at.
- **Statement**: Gemma3-12B keeps its lead on Synthetic PII with copies charged, while the smallest models, which copy most, fall furthest.
- **Rationale**:
  - **Charging copies can only lower a score, and Gemma3-12B copies little.** Its regenerated substitutes were charged for 0.8% of Synthetic PII entities ([substitute-quality-metrics:F4]), so its lead can shrink by about 0.01 at most; a lead of 0.023 over Llama3-8B should hold unless the paper's own run copied more.
  - **The paper's smallest models may owe their score to copies.** GLiNER finds a name left in place as readily as a substitute, so a model that repeats its input scores near the original test set.
  - **Slovene may be hard for the detector itself.** It scored lowest on average over 11 substituted sets ([fixed-scoring-significance:F6]), but the original set was left out, so the substitutes and the detector could not be told apart.
  - **The data can carry the clauses, by the counts on disk.** The replacement files keep one substitute per source text, so alone they identify the source of only 48% to 83% of the rebuilt gold entities. Aligning each substituted sentence with its original raises this to at least 97% for every set and 99.8% for the six highest-scoring models on Synthetic PII. On 16 later sets whose true substitutes are stored, the charge decided from aligned substitutes agrees with the true one for at least 99.3% of gold entities ([recovery table](tables/scoping-substitute-recovery-by-test-set.csv)).
  - **One language can resolve a gap of about 0.05 F1.** Each language holds 80 to 92 sentences, and the first experiment's intervals per language span about ±0.04 F1.
- **Predictions**: The population is the substituted test sets of the paper's 18 models on Synthetic PII and CoNLL-2003, one generation each, scored by the paper's fine-tuned GLiNER checkpoints with fixed exact matching and every label; the target is protected exact F1, exact F1 with copied, near-copied and contained substitutes counted as misses; every interval is a paired bootstrap 95% interval over test sentences ([D1], [D2]).
  - **H1 — Gemma3-12B's set still leads every non-Gemma set on Synthetic PII with copies charged**: confirmed if its protected exact F1 exceeds that of each of the 16 non-Gemma sets with a Holm-adjusted paired permutation p below 0.05; refuted if any of the 16 scores higher with an adjusted p below 0.05 — a refutation removes the paper's Gemma3 headline; inconclusive otherwise ([D1]; measured by [M2]).
  - **Q1 · measured — How far does each model fall, and which models change place in Table 1?**: read on `tables/protected-f1-by-test-set.csv`; reported as protected exact F1 with its interval, the drop from plain exact F1 with its interval, the difference from the dataset's highest set with its interval, and the rank under both scores, for 18 sets on each of the two datasets — it fills the paper's new column and names the top group on each dataset ([D2], [D3]; measured by [M2]).
  - **Q2 · diagnostic · measured — Is Slovene hard for the detector or for the substitutes?**: read on `tables/f1-by-language.csv`; reported as plain exact F1 per language on the original Synthetic PII set and the 18 substituted sets with intervals, the Slovene gap (Slovene minus the mean of the other six languages) on the original set and averaged over the 18, and the paired difference of those two gaps — a gap on the original set whose interval lies below zero points to the detector, and a wider gap on the substituted sets to the substitutes ([D5]; measured by [M3]).
  - **Q3 · diagnostic · measured — Why do some source entities stay in the substituted sentence?**: read on `tables/unreplaced-entities-by-cause.csv`; reported as the count and share of source entities left in place per cause, with the range over the 18 models, for every entity whose text still stands in its sentence and for the unfound single-sentence entities the first experiment counted, on each dataset — it says whether the paper's rebuild step or the models leave the names in ([D6]; measured by [M4]).
  - **Verdict rule**: H1 confirmed or refuted with Q1 answered is answered: the paper keeps or drops the Gemma3-12B headline by H1 and takes its top groups and rank changes from Q1. H1 inconclusive with Q1 answered is partial, the tie reading: the paper names a top group on Synthetic PII instead of one best model. Q1 unanswered, because too few substitutes can be traced to their source ([D3]), is unanswered, whatever H1 reads.
  - **Read beside the clauses, not as clauses**: the regenerated Table 1, exact and relaxed precision, recall and F1 at three decimals under fixed scoring for all 38 sets, each checked against the first author's unrounded scores ([D4]); the share of gold entities traced to a source per set; protected exact F1 with every untraced gold entity charged, and with source entities left in place counted as misses; the copied, near-copied and contained counts per set; Gemma3-4B against Gemma3-12B.
- **Outcome**: open

## Rounds

### R1 — the paper's 18 models with copies charged, the original set by language, and the entities left in place

- **Opened**: 2026-12-12
- **Tests**: Whether the paper's ranking holds once copies are charged, before the text and Table 1 of the paper change.
- **Clauses**: H1, Q1, Q2, Q3
- **Budget**: No runs; minutes on a laptop CPU. The round ends early if the substitutes of the top models cannot be traced to their sources ([D3]).
- **Pre-registered at**: 30c7656
- **Closed**:

## Design

- **What counts**: a true positive is a predicted (text, label) pair that equals a gold pair of the substituted sentence and whose substitute is not a copy, near-copy or container of its source entity. For example, "Janez Horvat" replacing "Ivan Novak" and found as a person counts; "Ivan Novak" left in place, or "dr. Ivan Novak", does not, even when GLiNER finds it.
- **Inputs**: The substituted test sets of the paper's 18 models on Synthetic PII and CoNLL-2003, the two original test sets, the first experiment's saved GLiNER predictions on all 38, and the paper's replacement files, described in `## Datasets`.
- **Method / factors**:
  - Trace every substituted entity to its source by aligning the substituted sentence with the original ([M1])
  - Score each set with copies charged and compare it with Gemma3-12B's ([M2])
  - Score the original and substituted Synthetic PII sets per language ([M3])
  - Sort the source entities left in place by cause ([M4])
  - Factors: the scoring, plain or copy-charged, and the generating model are the scientific factors; the detector, its threshold, the test sentences and the substitutes are fixed to the paper's, so the new column sits beside Table 1.
- **Metrics**: primary protected exact F1; secondary plain exact F1, relaxed F1, precision, recall, charged share — each defined in `experiments/GLOSSARY.md`
- **Protocol**: analysis-only: no runs; `analysis.py` recomputes every result from the saved predictions, test sets and replacement files.
- **Compute**: local CPU — minutes on a laptop; no GPU and no new generation.
- **People**: none — no annotation.
- **Data access**: first author's files — the test sets are already copied from the first author's checkout and are not public.
- **External dependency**: none — no hosted model or API.

## Datasets

- **Synthetic PII** (external; silver labels): one item is one synthetic sentence in one of seven languages and five domains, with its personal-data entities as token spans under free-text labels written in the sentence's language. It is the first author's test split, as the fixed-scoring-significance experiment copied it with a checksum, read unchanged. [size and grouping](tables/dataset-synthetic-pii-summary.csv) [fields](tables/dataset-synthetic-pii-fields.csv) [sentences and entities by language](tables/dataset-synthetic-pii-statistics.csv)
- **CoNLL-2003** (benchmark; gold labels): one item is one English news sentence of the official test split that holds at least one entity, labelled person, organization, location or miscellaneous, in the first author's GLiNER-format copy, read unchanged from the same place. [size and grouping](tables/dataset-conll2003-summary.csv) [fields](tables/dataset-conll2003-fields.csv) [entities by label](tables/dataset-conll2003-statistics.csv)
- **Substituted test sets** (derived from Synthetic PII and CoNLL-2003; silver labels): one item is a sentence of an original test set with each entity replaced by one model's substitute and its gold rebuilt by searching the sentence for each substitute. There are 18 per dataset, one per model of the paper's Table 1, each holding the original's sentences in the original's order. [gold entities and length by test set](tables/dataset-substituted-test-sets-statistics.csv)
- **Saved predictions and replacement files** (derived from the 38 test sets; none labels): one item is one sentence of a test set with its gold spans and the spans the paper's fine-tuned GLiNER predicted, saved by the fixed-scoring-significance experiment for all 38 test sets with every gold label kept. One replacement-file item maps a source entity's text to the last substitute the model gave it, so a source text met in several sentences keeps one substitute ([D3]). [sentences, gold and predicted entities and replacement sources by test set](tables/dataset-saved-predictions-statistics.csv)

## Methods

### M1 — Trace each substitute to its source entity

- **Input**: one original test set and one model's substituted copy of it, sentence by sentence in the same order, and the model's replacement file, which maps each source text to the last substitute it got.
- **Output**: one record per source span, with its sentence, source text, substitute and how it was traced, plus one record per gold entity of a substituted sentence that no substitute explains; read by [M2] and [M4].
- **How**:
  1. Rebuild each original sentence as a template: in the order of its gold spans, the first occurrence of each span's text, its tokens joined by spaces, becomes a slot, as the paper's rebuild replaced it. A span whose joined text does not occur in the sentence gets no slot.
  2. Match the substituted sentence to the template, the text around the slots kept literally. Each slot first matches only a gold text of the substituted sentence under one of its span's labels, whitespace ignored; a sentence that does not fit is matched again with any text in each slot. The leftmost, shortest match gives each slot's substitute.
  3. A span with no slot, or in a sentence that fits neither way, takes its substitute from the replacement file.
  4. A gold entity of the substituted sentence that equals no substitute of its sentence, whitespace ignored, is untraced: it gets a record with an empty source, so the copy test of [M2] never charges it ([D3]).
- **Code**: `experiments/programmes/substitution-evaluation/paper-table-copy-charge/trace_substitutes.py::trace_substitutes`

### M2 — Score each set with copies charged

- **Input**: one substituted test set, GLiNER's saved predictions on it with every gold label kept, and the substitute records of [M1].
- **Output**: per sentence, the exact true positives, false positives and false negatives with and without the charge; from them `tables/protected-f1-by-test-set.csv` and `tables/protected-f1-difference-by-model.csv`.
- **How**:
  1. Score each sentence with fixed exact matching: plain exact F1.
  2. Charge each gold entity whose text a copied, near-copied or contained substitute of its sentence produced: it becomes a false negative, and every prediction with its text and label is dropped ([D2]). The result is protected exact F1. A gold entity traced to no source is left uncharged ([D3]).
  3. Resample the test sentences 10,000 times with one seed, the same draw for every set, and take the 2.5th and 97.5th percentiles: the interval of protected exact F1, of its drop from plain exact F1, and of its gap to the dataset's highest set ([D1]).
  4. On Synthetic PII, test Gemma3-12B against each of the 16 non-Gemma sets with a paired permutation test of 10,000 sentence swaps, and adjust the 16 p-values by Holm's method ([D1]).
  5. Read beside the clauses: protected exact F1 with every untraced gold entity also charged, and with each source entity left in place ([M4]) that is no gold entity counted as one more miss, its predictions dropped.
- **Code**: `experiments/programmes/substitution-evaluation/paper-table-copy-charge/analysis.py::score_set`, `protected_rows`, `reference_rows`; the charge is `src/utils/substitute_metrics.py::protected_counts`

### M3 — Score each language of Synthetic PII

- **Input**: the per-sentence plain exact counts of [M2] on the 18 substituted sets, and the same counts on the original Synthetic PII test set.
- **Output**: `tables/f1-by-language.csv`: plain exact F1 per language and test set, the mean over the 18 substituted sets, and the Slovene gaps, each with its interval.
- **How**:
  1. Pool each language's sentences and compute plain exact F1 from the summed counts.
  2. Draw 10,000 resamples of the sentences within each language, one seed, and use the same draws for all 19 sets, so the sets are compared on the same sentences ([D5]).
  3. The Slovene gap is Slovene F1 minus the unweighted mean F1 of the other six languages, computed on all sentences and on each resample; the mean over the 18 substituted sets is taken per resample as well.
  4. The paired difference of gaps is the substituted sets' mean gap minus the original's, per resample; each interval is the 2.5th to 97.5th percentile.
- **Code**: `experiments/programmes/substitution-evaluation/paper-table-copy-charge/analysis.py::language_rows`

### M4 — Sort the entities left in place by cause

- **Input**: each source span of an original test set, the substituted sentence it belongs to, and the substitute [M1] traced for it.
- **Output**: one cause per source span whose text still stands in its substituted sentence, counted per model and cause in `tables/unreplaced-entities-by-cause.csv`.
- **How**:
  1. A source span stands when its text, whitespace ignored, still occurs in the substituted sentence.
  2. It takes the first cause that fits ([D6]): a spacing mismatch, when its tokens joined by spaces do not occur in the original sentence, so the rebuild never found it; an empty reply, when the substitute is blank; copied or contained, when the substitute copies, nearly copies or contains the source by the rule of [M2]; repeated in sentence, when its text occurs more than once in the original sentence; other.
- **Code**: `experiments/programmes/substitution-evaluation/paper-table-copy-charge/trace_substitutes.py::left_in_place_cause`

## Decisions

### D1 — Test Gemma3-12B's lead at 0.05 with Holm correction over 16 pairs

- **Decision**: Gemma3-12B is the fixed reference. Each of the 16 non-Gemma sets is compared with it by a paired permutation test over sentences, 10,000 permutations, with Holm correction over the 16. Intervals are paired bootstraps of 10,000 sentence resamples, the same draw for every set.
- **Why**: Gemma3-12B is the model the paper names best, so fixing it before the scores are seen avoids picking a winner. The first experiment's family held 59 pairs, most of which no claim here reads.
- **Alternatives**:
  - Compare against the higher-scoring Gemma3 model: the two differ by 0.002 F1, so noise would pick the reference.
- **History**:
  - 2026-12-12 (before runs) set with the plan.

### D2 — Charge copies by the rule of the broader-scoring experiment

- **Decision**: A substitute that equals its source, reaches an edit similarity of 0.85 with it, or contains or sits inside it counts as a miss, and its matching prediction is dropped. This is the rule of [substitute-quality-metrics D2], unchanged.
- **Why**: One rule keeps the paper's 18 models comparable with the newer models already scored that way.
- **History**:
  - 2026-12-12 (before runs; user) set with the request.

### D3 — Recover each sentence's own substitutes by alignment

- **Decision**: The substitute of each entity is read from the substituted sentence, aligned with the original; the replacement file serves only sources that alignment cannot place. A gold entity traced to no source is not charged. A set with under 95% of its gold entities traced leaves H1 and Q1.
- **Why**: The replacement files keep one substitute per source text, so a name in several sentences keeps only its last. Judging the other sentences by it would charge or clear the wrong substitutes.
- **Alternatives**:
  - Use the replacement files alone: they trace only 48% to 83% of the gold entities.
  - Score only entities that occur in one sentence: drops over a third of Synthetic PII.
- **History**:
  - 2026-12-12 (before runs) set from the scoping counts.

### D4 — Keep every set that matches the unrounded stored scores

- **Decision**: All 38 sets enter. Each is checked against the first author's unrounded scores, within 0.005, instead of the two-decimal Table 1.
- **Why**: The first experiment's check against the rounded table left out 17 sets over gaps of at most 0.0075 ([fixed-scoring-significance:F3]), and every set lies within 0.005 of the unrounded scores.
- **History**:
  - 2026-12-12 (before runs; user) all sets re-scored, set with the request.

### D5 — Read Slovene against the mean of the other six languages

- **Decision**: The Slovene gap is plain exact F1 in Slovene minus the unweighted mean over the other six languages. Sentences are resampled within each language, and the original and substituted sets share each draw.
- **Why**: The original set holds no substitutes, so only plain exact F1 compares the two. A mean over six languages is steadier than a gap to English alone.
- **Alternatives**:
  - Compare with English: rests the reading on one other language's 92 sentences.
- **History**:
  - 2026-12-12 (before runs) set with the plan.

### D6 — Give each entity left in place one cause, in a fixed order

- **Decision**: A source entity is left in place when its text still stands in the substituted sentence. It takes the first cause that fits: its tokens, joined by spaces, do not occur in the original; the reply was empty; the substitute copies, nearly copies or contains it; its text occurs more than once in the original; other.
- **Why**: The rebuild searches for the joined tokens, so a mismatch there stops any replacement whatever the model replied. A fixed order makes the causes add up.
- **History**:
  - 2026-12-12 (before runs) set from the scoping counts.

## Findings

## Verdict

## Reproduce
