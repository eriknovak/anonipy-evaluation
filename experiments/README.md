# Findings

The experiments ask how well locally run large language models substitute named entities for anonymization, and whether the paper's evaluation of those substitutes holds up. Terms and metrics are in
[GLOSSARY.md](GLOSSARY.md).

## Main results

- **Only the large model differences in the paper survive the fixed scoring and the test-set noise.** Gemma3-12B scores highest on Synthetic PII, but its lead over the closest tested model is about 0.02 F1, not significant after the Holm correction, and three close rivals stay untested [fixed-scoring-significance:F1]. — bears on: the paper's Gemma3 headline becomes a group of top models.
- **Gaps of 0.02 F1 or less between the paper's models are mostly noise.** The two Gemma3 models are not separated, nor, when every test set is scored, the four CoNLL-2003 models the paper ties [fixed-scoring-significance:F2]. — bears on: which differences the paper may state.

## Does the evaluation of LLM entity substitution support the paper's claims?

- **[F1](programmes/substitution-evaluation/fixed-scoring-significance/#f1--the-gemma3-12b-set-leads-every-tested-model-but-the-reproduction-check-leaves-the-lead-untested-against-three-close-rivals--key) — The Gemma3-12B set leads every tested model, but the reproduction check leaves the lead untested against three close rivals.** Gemma3-12B's set beats 8 of the 9 tested non-Gemma sets on Synthetic PII; seven untested sets include three of its four closest rivals. It re-scores the paper's own substituted test sets; no earlier experiment covers them.
- **[F2](programmes/substitution-evaluation/fixed-scoring-significance/#f2--gaps-of-002-f1-or-less-are-mostly-noise-and-the-four-conll-2003-models-the-paper-ties-are-not-separated--key) — Gaps of 0.02 F1 or less are mostly noise, and the four CoNLL-2003 models the paper ties are not separated.** Gemma3-4B and Gemma3-12B differ by 0.002 F1; over every set, 11 of 14 gaps at or below 0.02 F1 are not separated. It re-scores the paper's own substituted test sets; no earlier experiment covers them.
- **[F1](programmes/substitution-evaluation/new-models-substitution/#f1--four-newer-models-substitute-entities-as-plausibly-as-gemma3-12b-and-none-more-so--key) — Four newer models substitute entities as plausibly as Gemma3-12B, and none more so.** Qwen3-8B, Qwen3-14B, Gemma 3n E4B and Mistral Small 24B stay within the 0.02 margin of the regenerated Gemma3-12B on Synthetic PII. It extends the paper's comparison, re-scored in [fixed-scoring-significance](programmes/substitution-evaluation/fixed-scoring-significance/), to newer models generating their substitutes again.
- **[F2](programmes/substitution-evaluation/new-models-substitution/#f2--thinking-mode-makes-qwen3-8bs-substitutes-harder-to-find--key) — Thinking mode makes Qwen3-8B's substitutes harder to find.** With thinking on, Qwen3-8B scores 0.053 exact F1 below itself with thinking off on Synthetic PII, at 36 times the seconds per substitute. It matches the low score of the paper's reasoning model in [fixed-scoring-significance](programmes/substitution-evaluation/fixed-scoring-significance/).
- **[F3](programmes/substitution-evaluation/new-models-substitution/#f3--three-generations-of-one-model-move-exact-f1-by-about-0004-as-independent-draws-predict--key) — Three generations of one model move exact F1 by about 0.004, as independent draws predict.** Pooled over the eight variants, exact F1 varies between seeds with a standard deviation of 0.0037 on Synthetic PII, below the predicted 0.0041. It supports the sentence intervals of [fixed-scoring-significance](programmes/substitution-evaluation/fixed-scoring-significance/), which rested on one generation per model.
- **[F4](programmes/substitution-evaluation/new-models-substitution/#f4--on-conll-2003-the-newer-models-pull-ahead-of-a-reference-that-fell--key) — On CoNLL-2003 the newer models pull ahead of a reference that fell.** On CoNLL-2003 four newer models score above the regenerated Gemma3-12B and Gemma 3n E4B below it, every interval clear of zero. The regenerated Gemma3-12B scores below the paper's own set re-scored in [fixed-scoring-significance](programmes/substitution-evaluation/fixed-scoring-significance/).

## Unassigned

## Notes for maintainers
