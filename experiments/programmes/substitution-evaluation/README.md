---
title: Does the evaluation of LLM entity substitution support the paper's claims?
slug: substitution-evaluation
short: Substitution evaluation
why: The paper's results section and abstract state model differences that rest on one run per model and a scoring bug.
status: open
planned: []
---
# Does the evaluation of LLM entity substitution support the paper's claims?

## Question

The paper scores how plausibly locally run language models replace named entities, by how well a fine-tuned GLiNER recognizer still finds the substitutes. This programme asks whether those scores support the comparisons the paper draws: whether the ranking holds once the scoring is fixed and the test-set noise is measured, and whether newer models change it. An answer is a ranking with intervals, and a list of differences the paper may state.

## What we now believe

- **Only the large differences in the paper survive the fixed scoring and the test-set noise**: re-scoring the paper's substituted test sets, Gemma3-12B scores highest on Synthetic PII, but its lead over the next sets is about 0.02 F1, and the closest tested lead is not significant after the Holm correction, so the top models read as a group ([fixed-scoring-significance:F1], [fixed-scoring-significance:F2]).
- **Figure**: ![Gemma3-12B's lead over each other model on Synthetic PII, with paired-bootstrap 95% intervals; grey rows were not tested because their sets did not reproduce the paper's Table 1.](fixed-scoring-significance/figures/h1-f1-difference-by-model.svg)
- **The scoring bug and lost entities do not explain the ranking**: fixing the exact matcher moves exact F1 by 0.003 at most, and charging lost entities as misses keeps the order of the models ([fixed-scoring-significance:F4], [fixed-scoring-significance:F5]).
- **No newer open model matches Gemma3-12B once copied substitutes count as misses**: on Synthetic PII alone four newer models scored within 0.02 F1 of Gemma3-12B, but averaged over five datasets with copies charged three read worse and three undecided, all below it ([new-models-substitution:F1], [substitute-quality-metrics:F1]).
- **Figure**: ![Each newer model's protected exact F1 minus Gemma3-12B's, averaged over three seeds and five datasets, with 98.3% paired cluster-bootstrap intervals; no interval lies right of the dashed bound at −0.02.](substitute-quality-metrics/figures/protected-f1-difference-by-variant.svg)
- **The paper's single score misses names left in place**: GLiNER finds a copied name as readily as a substitute, so Qwen3-8B read as matching Gemma3-12B on Synthetic PII until copies were charged ([substitute-quality-metrics:F2], [substitute-quality-metrics:F4]).
- **One generation of substitutes is nearly as informative as three**: seeds move exact F1 by about 0.004, no more than independent draws predict, so intervals that resample sentences already cover the variation between generations ([new-models-substitution:F3]).
- **The ranking depends on the dataset and on the detector**: on CoNLL-2003 the paper's checkpoint puts newer models ahead of the regenerated Gemma3-12B, and a multilingual GLiNER puts all of them behind ([new-models-substitution:F4], [substitute-quality-metrics:F3]).
- **Substitutes are easier to detect than the entities they replace**: almost every model's substituted set scores above the original test set, Gemma3-12B's most, so a detection score partly rewards typical strings ([substitute-quality-metrics:F5], [substitute-quality-metrics:F7]).
- **Caveat:** every score is read through a GLiNER detector, which cannot tell an easy filler from a plausible substitute ([substitute-quality-metrics:F7]), and the speed that picks a library default was measured on whole-test-set batches ([new-models-substitution:F5]).

## Threads

- **Model ranking**: which models substitute entities most plausibly, and which differences between them are real — [fixed-scoring-significance:H1], [fixed-scoring-significance:Q1], [new-models-substitution:C1], [new-models-substitution:C2], [new-models-substitution:C3], [new-models-substitution:C4], [new-models-substitution:C5], [new-models-substitution:C6], [new-models-substitution:C7], [new-models-substitution:Q2], [substitute-quality-metrics:C1], [substitute-quality-metrics:C2], [substitute-quality-metrics:C3], [substitute-quality-metrics:C4], [substitute-quality-metrics:C5], [substitute-quality-metrics:C6], [paper-table-copy-charge:H1], [paper-table-copy-charge:Q1]
  - **Standing**: in part, [fixed-scoring-significance:F1], [fixed-scoring-significance:F2], [substitute-quality-metrics:F1], [substitute-quality-metrics:F3]
- **Evaluation validity**: how much the scoring and the language of the text move the scores — [fixed-scoring-significance:Q2], [fixed-scoring-significance:Q3], [fixed-scoring-significance:Q4], [new-models-substitution:Q1], [substitute-quality-metrics:H1], [substitute-quality-metrics:Q1], [substitute-quality-metrics:Q2], [paper-table-copy-charge:Q2], [paper-table-copy-charge:Q3]
  - **Standing**: in part, [fixed-scoring-significance:F4], [fixed-scoring-significance:F5], [fixed-scoring-significance:F6], [new-models-substitution:F3], [substitute-quality-metrics:F2], [substitute-quality-metrics:F7]

## Open

- Do the passing newer models and Gemma3-4B keep their speed order at the batch sizes the library runs? — not yet planned
- Why does the regenerated Gemma3-12B score below the paper's set on CoNLL-2003? — not yet planned
- Does resampling by source entity keep the 0.02 F1 leads separated? — not yet planned
- What does GLiNER score per language on the original Synthetic PII set? — answered by paper-table-copy-charge
- Does a second detector, or a human or model judgment of how natural a substitute reads, keep Gemma3-12B ahead? — not yet planned
