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

- **Gemma3-12B leads every non-Gemma model of the paper on Synthetic PII, but the two Gemma3 models read as one group**: with all 36 substituted sets re-scored and copies charged, its closest lead is 0.019 F1 and all 16 leads survive the Holm correction, while Gemma3-4B trails by 0.002 ([paper-table-copy-charge:F1]). Gaps of 0.02 F1 or less are otherwise mostly noise, and the CoNLL-2003 top five lie within 0.007 ([fixed-scoring-significance:F2], [paper-table-copy-charge:F2]).
- **Figure**: ![Gemma3-12B minus each other model of the paper in protected exact F1 on Synthetic PII, with paired sentence intervals and Holm-adjusted p-values; all 16 tested intervals lie right of zero, and Gemma3-4B sits on zero.](paper-table-copy-charge/figures/protected-f1-difference-by-model.svg)
- **The scoring bug and lost entities do not explain the ranking**: fixing the exact matcher moves exact F1 by 0.003 at most, and charging lost entities as misses keeps the order of the models ([fixed-scoring-significance:F4], [fixed-scoring-significance:F5]).
- **No newer open model matches Gemma3-12B once copied substitutes count as misses**: on Synthetic PII alone four newer models scored within 0.02 F1 of Gemma3-12B, but averaged over five datasets with copies charged three read worse and three undecided, all below it ([new-models-substitution:F1], [substitute-quality-metrics:F1]).
- **Figure**: ![Each newer model's protected exact F1 minus Gemma3-12B's, averaged over three seeds and five datasets, with 98.3% paired cluster-bootstrap intervals; no interval lies right of the dashed bound at −0.02.](substitute-quality-metrics/figures/protected-f1-difference-by-variant.svg)
- **The paper's single score misses names left in place**: GLiNER finds a copied name as readily as a substitute, so Qwen3-8B read as matching Gemma3-12B on Synthetic PII until copies were charged ([substitute-quality-metrics:F2], [substitute-quality-metrics:F4]). The paper's rebuild also leaves about 8% of Synthetic PII names unreplaced, by a spacing mismatch rather than by any model ([paper-table-copy-charge:F4]).
- **One generation of substitutes is nearly as informative as three**: seeds move exact F1 by about 0.004, no more than independent draws predict, so intervals that resample sentences already cover the variation between generations ([new-models-substitution:F3]).
- **The ranking depends on the dataset and on the detector**: on CoNLL-2003 the paper's checkpoint puts newer models ahead of the regenerated Gemma3-12B, and a multilingual GLiNER puts all of them behind ([new-models-substitution:F4], [substitute-quality-metrics:F3]).
- **Substitutes are easier to detect than the entities they replace**: almost every model's substituted set scores above the original test set, Gemma3-12B's most, so a detection score partly rewards typical strings ([substitute-quality-metrics:F5], [substitute-quality-metrics:F7]).
- **Slovene is hard for the detector before any substitution**: on the original Synthetic PII set Slovene trails the other six languages by 0.054 F1, and the substituted sets add no gap the data can resolve; English, not Slovene, is the lowest language there ([paper-table-copy-charge:F3]).
- **Telling the model the language of the text gives substitutes that fit better**: rated blind by Claude Opus, naming the language in the English prompt helps all four tested models on Synthetic PII and SSJ500k, though not in Greek, while translating the prompt helps three and harms OLMo 2 13B; for Gemma3-12B on real Slovene text the translated prompt leads ([prompt-language-effect:F1], [prompt-language-effect:F2]). For Gemma3-12B the detection score does not see the gain ([prompt-language-effect:F3]). The paper's Synthetic PII runs already named the language; the runs of the newer models did not ([prompt-language-effect:F5]).
- **Figure**: ![Change in the fit rating against the English prompt without the language, per model and prompt, on Synthetic PII and SSJ500k; every language-naming mark lies right of zero, and only OLMo 2 13B's translated prompt lies left of it.](prompt-language-effect/figures/fit-by-model-and-dataset.svg)
- **Caveat:** every F1 score is read through a GLiNER detector, which cannot tell an easy filler from a plausible substitute ([substitute-quality-metrics:F7]), and the speed that picks a library default was measured on whole-test-set batches ([new-models-substitution:F5]).

## Threads

- **Model ranking**: which models substitute entities most plausibly, and which differences between them are real — [fixed-scoring-significance:H1], [fixed-scoring-significance:Q1], [new-models-substitution:C1], [new-models-substitution:C2], [new-models-substitution:C3], [new-models-substitution:C4], [new-models-substitution:C5], [new-models-substitution:C6], [new-models-substitution:C7], [new-models-substitution:Q2], [substitute-quality-metrics:C1], [substitute-quality-metrics:C2], [substitute-quality-metrics:C3], [substitute-quality-metrics:C4], [substitute-quality-metrics:C5], [substitute-quality-metrics:C6], [paper-table-copy-charge:H1], [paper-table-copy-charge:Q1]
  - **Standing**: in part, [fixed-scoring-significance:F1], [fixed-scoring-significance:F2], [substitute-quality-metrics:F1], [substitute-quality-metrics:F3], [paper-table-copy-charge:F1], [paper-table-copy-charge:F2]
- **Evaluation validity**: how much the scoring and the language of the text move the scores — [fixed-scoring-significance:Q2], [fixed-scoring-significance:Q3], [fixed-scoring-significance:Q4], [new-models-substitution:Q1], [substitute-quality-metrics:H1], [substitute-quality-metrics:Q1], [substitute-quality-metrics:Q2], [paper-table-copy-charge:Q2], [paper-table-copy-charge:Q3]
  - **Standing**: in part, [fixed-scoring-significance:F4], [fixed-scoring-significance:F5], [fixed-scoring-significance:F6], [new-models-substitution:F3], [substitute-quality-metrics:F2], [substitute-quality-metrics:F7], [paper-table-copy-charge:F3], [paper-table-copy-charge:F4]
- **Prompt language**: whether a prompt in the language of the text gives better substitutes than an English prompt — [prompt-language-effect:Q1], [prompt-language-effect:Q2], [prompt-language-effect:Q3], [prompt-language-effect:Q4], [prompt-language-paper-models:Q1], [prompt-language-paper-models:Q2], [prompt-language-paper-models:Q3], [prompt-language-paper-models:Q4]
  - **Standing**: in part, [prompt-language-effect:F1], [prompt-language-effect:F2]

## Open

- Do the passing newer models and Gemma3-4B keep their speed order at the batch sizes the library runs? — not yet planned
- Why does the regenerated Gemma3-12B score below the paper's set on CoNLL-2003? — not yet planned
- Does resampling by source entity keep the 0.02 F1 leads separated? — not yet planned
- Does Gemma3-12B's lead hold when names the rebuild left in place count as misses? — not yet planned
- Which neighbouring rank swaps in the copy-charged Table 1 are larger than their paired intervals? — not yet planned
- Do the four models with Slovene gaps near -0.15 widen the gap beyond the original's? — not yet planned
- Does the sentence alignment recover the weakest models' substitutes as well as the newer models'? — not yet planned
- Does a rebuild that matches tokens to the raw text change any model's score or rank? — not yet planned
- Does a second detector, or a human or model judgment of how natural a substitute reads, keep Gemma3-12B ahead? — not yet planned
- Does a Slovene reader agree with Claude Opus on which substitutes fit, case endings above all? — not yet planned
- Does the translated prompt keep its lead on SSJ500k when the English type words stay? — not yet planned
- Why does naming the language lower the fit of both Gemma3 models in Greek? — not yet planned
