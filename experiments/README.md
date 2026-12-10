# Findings

The experiments ask how well locally run large language models substitute named entities for anonymization, and whether the paper's evaluation of those substitutes holds up. Terms and metrics are in
[GLOSSARY.md](GLOSSARY.md).

## Main results

## Does the evaluation of LLM entity substitution support the paper's claims?

- **[F1](programmes/substitution-evaluation/fixed-scoring-significance/#f1--the-gemma3-12b-set-leads-every-tested-model-but-the-reproduction-check-leaves-the-lead-untested-against-three-close-rivals--key) — The Gemma3-12B set leads every tested model, but the reproduction check leaves the lead untested against three close rivals.** Gemma3-12B's set beats 8 of the 9 tested non-Gemma sets on Synthetic PII; seven untested sets include three of its four closest rivals. It re-scores the paper's own substituted test sets; no earlier experiment covers them.
- **[F2](programmes/substitution-evaluation/fixed-scoring-significance/#f2--gaps-of-002-f1-or-less-are-mostly-noise-and-the-four-conll-2003-models-the-paper-ties-are-a-tie--key) — Gaps of 0.02 F1 or less are mostly noise, and the four CoNLL-2003 models the paper ties are a tie.** Gemma3-4B and Gemma3-12B differ by 0.002 F1; over every set, 11 of 14 gaps at or below 0.02 F1 are not separated. It re-scores the paper's own substituted test sets; no earlier experiment covers them.

## Unassigned

## Notes for maintainers
