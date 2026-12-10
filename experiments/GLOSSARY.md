# Glossary

Terms and abbreviations the records use that a reader arriving cold may not
know, and every metric they report. One line each, `- **Term** (alias, alias):
definition`; every list line under a heading is a term line, a definition
holds at most 40 words, and a name or alias belongs to one term only.
`## Metrics` comes first and lists every metric. Each heading after it is a
term group this project names by what its terms cover; `## Other`, last,
holds the terms no group takes. A new term goes to the group it fits, else to
Other; when Other gathers several related terms, give them a group of their
own. The report's Glossary page lists every term A–Z with a filter link per
group and a filter box, and the build names any abbreviation a record uses
that no name or alias covers. Extend the list whenever a finding introduces a
term; never remove one a record still uses.

## Metrics

- **Precision**: of the items the system returned, the share that are correct. 1 means nothing wrong was returned.
- **Recall**: of the correct items, the share the system returned. 1 means nothing was missed.
- **F1** (F1 score): harmonic mean of precision and recall; 1 is perfect, 0 means nothing right. Macro F1 averages F1 over classes or units with equal weight; micro F1 pools all decisions first.
- **Exact F1**: F1 where a predicted entity counts only if its text and label match a gold entity exactly.
- **Relaxed F1**: F1 where a gold entity counts as found if a predicted entity of the same label contains its text.
- **Precision@k** (P@k): precision over the top k ranked items only.
- **Recall@k** (R@k): the share of correct items found within the top k.
- **Accuracy**: the share of all decisions that are correct; misleading when classes are imbalanced.
- **Cohen's κ** (κ, kappa): agreement between two raters beyond what chance would give; 1 is full agreement, 0 chance level, below 0 worse than chance.

## Statistics

- **Bootstrap interval** (bootstrap CI): the range of a score over many test sets resampled with replacement; the 95% interval holds the middle 95% of them.
- **Permutation test**: a test that swaps two systems' outputs at random, sentence by sentence, to see how often a gap this large arises by chance.
- **Holm correction**: a step-down adjustment of p-values that keeps the chance of any false difference at the chosen level when many pairs are tested.
- **q05, q50, q95** (q05, q50, q95): the 5th, 50th (median) and 95th percentiles of a distribution.

## Entity substitution

- **GLiNER**: a named-entity recognition model that finds spans of whatever entity labels its prompt names; the records score fine-tuned GLiNER checkpoints on each test set.
- **Substituted test set**: a copy of a test set in which a language model replaced each named entity with a made-up one; its gold entities are rebuilt by searching each sentence for the substitutes.
- **Replacement file**: the map from each source entity text to the one substitute a language model gave it, saved per model and dataset.
- **Failed search**: a source entity whose substitute is not found in the substituted sentence, so it drops out of the rebuilt gold; often the source text was never replaced at all.
- **Merged entity**: two source entities that received the same substitute, so the rebuilt gold holds one entity where the source held two.

## Other

- **Variant** (arm): one version of the method an experiment compares, declared in `variants.yaml` before its runs, with a round and an optional parent it changes.

<one line per term no group takes; several related ones become a group>
