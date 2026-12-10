---
title: Does the evaluation of LLM entity substitution support the paper's claims?
slug: substitution-evaluation
short: Substitution evaluation
why: The paper's results section and abstract state model differences that rest on one run per model and a scoring bug.
status: open
planned:
  - slug: new-models-substitution
    short: Six newer models
    title: Do six newer open models substitute entities as plausibly as the best of the paper's 18?
    category: methods
    ticket: ""
    builds_on: [fixed-scoring-significance]
    threads: [Model ranking]
---
# Does the evaluation of LLM entity substitution support the paper's claims?

## Question

The paper scores how plausibly locally run language models replace named entities, by how well a fine-tuned GLiNER recognizer still finds the substitutes. This programme asks whether those scores support the comparisons the paper draws: whether the ranking holds once the scoring is fixed and the test-set noise is measured, and whether newer models change it. An answer is a ranking with intervals, and a list of differences the paper may state.

## What we now believe

## Threads

- **Model ranking**: which models substitute entities most plausibly, and which differences between them are real — [fixed-scoring-significance:H1], [fixed-scoring-significance:Q1]
- **Evaluation validity**: how much the scoring and the language of the text move the scores — [fixed-scoring-significance:Q2], [fixed-scoring-significance:Q3], [fixed-scoring-significance:Q4]

## Open
