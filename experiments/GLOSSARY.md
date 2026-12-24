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
- **Fit rating**: the rating from 1 to 5 a blind judge model gives a substitute for how well it fits its sentence: right kind of entity, natural in that language, grammatical; higher is better.
- **Detection score**: the F1 of a named-entity detector on a substituted test set, the paper's measure of a good substitute; here protected exact F1 under the multilingual GLiNER.
- **Latin-script share**: the share of entities written in Greek letters whose substitute is in Latin letters only; higher means more substitutes in the wrong script.
- **English-name share**: the share of person substitutes in non-English text found among the names the same model gives for English text under the English prompt; higher means more English names in other languages.
- **Seconds per substitute**: the wall-clock time a model takes to generate all substitutes of one test set in one batch, divided by their number, with model loading left out.

## Statistics

- **Bootstrap interval** (bootstrap CI, bootstrap): the range of a score over many test sets resampled with replacement; the 95% interval holds the middle 95% of them.
- **Permutation test**: a test that swaps two systems' outputs at random, sentence by sentence, to see how often a gap this large arises by chance.
- **Holm correction**: a step-down adjustment of p-values that keeps the chance of any false difference at the chosen level when many pairs are tested.
- **Percentile**: the value below which a given share of a distribution falls; the 95th percentile is exceeded by 5% of values.
- **q05, q50, q95** (q05, q50, q95): the 5th, 50th (median) and 95th percentiles of a distribution.
- **Non-inferiority margin** (margin): the largest loss of score still read as no worse; a model is equivalent when the lower end of its interval for the difference lies above minus the margin.
- **Cluster bootstrap** (document interval): a bootstrap that resamples whole groups of units, here a court document's sentences or chunks, so units that share names are drawn together and the interval is not too narrow.
- **Paired sentence bootstrap** (sentence interval): a bootstrap that resamples whole test sentences, the same draw for both models, so the interval of their difference keeps the sentences they share.
- **Two-level bootstrap** (two-level interval): a bootstrap that first resamples each model's generations, then the test sentences, so the interval also carries the variation between generations.
- **Chi-square test**: a test of whether observed variances exceed the variances a model predicts, summing each squared ratio weighted by its degrees of freedom.

## Entity substitution

- **Source entity**: an entity of the original test set, before a language model replaced it; one source text maps to one substitute in a replacement file.
- **Silver labels**: labels produced by a model or a script rather than checked by people; gold labels are the ones a test set treats as correct.
- **PII** (personally identifiable information): data that identifies a person, such as a name, address or date of birth; Synthetic PII is a test set of made-up sentences holding such data.
- **GLiNER**: a named-entity recognition model that finds spans of whatever entity labels its prompt names; the records score fine-tuned GLiNER checkpoints on each test set.
- **Substituted test set**: a copy of a test set in which a language model replaced each named entity with a made-up one; its gold entities are rebuilt by searching each sentence for the substitutes.
- **Replacement file**: the map from each source entity text to the one substitute a language model gave it, saved per model and dataset.
- **Failed search** (unfound entity): a source entity whose substitute is not found in the substituted sentence, so it drops out of the rebuilt gold; often the source text was never replaced at all.
- **Single-sentence entity**: a source entity whose text occurs in one sentence of the test set only, so the replacement file, which keeps one substitute per text, holds its own substitute.
- **Rebuild** (the paper's rebuild): the step that made each substituted test set: it replaced each source entity's tokens, joined by spaces, at their first occurrence with the model's substitute, then searched the new sentence for each substitute to write the new gold.
- **Merged entity**: two source entities that received the same substitute, so the rebuilt gold holds one entity where the source held two.
- **Fixed scoring**: fixed-scoring-significance's corrected exact matching, which counts nothing for a sentence with no gold and no predicted entity, where the paper's code counted a full hit.
- **Seeded run** (generation): one complete pass of a model over a test set, giving every entity a substitute, started from one run seed.
- **The paper**: the anonipy paper these records evaluate, which compares 18 locally run language models for entity substitution and scores them with fine-tuned GLiNER checkpoints; anonipy is its open-source anonymization library, whose default model the records inform.
- **Newer models** (compared models): the six models compared with Gemma3-12B, the paper's best local model: Qwen3-8B, Qwen3-14B, Gemma 3n E4B, Mistral Small 24B and OLMo 2 13B, released after the paper, and its cheaper Gemma3-4B.
- **The paper's checkpoint** (fine-tuned GLiNER): one of the paper's two GLiNER checkpoints, fine-tuned on Synthetic PII or on CoNLL-2003 and used only on its own dataset.
- **Single score** (the paper's Synthetic PII score): exact F1 of the paper's checkpoint on Synthetic PII alone, with copies counted as found; the five-dataset score is protected exact F1 averaged over five datasets.
- **The paper's set**: the substituted test set the paper under evaluation built with one model, re-scored by the earlier experiment; the paper compared 18 locally run models.
- **Read beside**: a variant reported next to the tested comparisons but tested by none, so it cannot change the verdict.
- **Run seed**: the number one generation of a model starts from; each request's sampling seed is derived from it, the sentence and the entity, so a rerun repeats every substitute.
- **Cut-off reply**: a reply stopped at the token limit before it finished, so it holds no complete substitute.
- **Schema-breaking reply**: a reply that does not hold the requested one-field JSON object; its whole text is kept as the substitute and flagged.
- **Plausibility** (plausible): in these records, how often the fine-tuned GLiNER still finds a substitute as the right kind of entity, measured by exact F1 on the rebuilt test set; not a human judgement.
- **Generation path**: everything that turns a source entity into a substitute: the prompt, the engine that serves the model, the reply schema and the seeding.
- **Ollama**: a tool that runs language models on a local machine; the paper generated its substitutes through it.
- **Copied substitute** (copied share): a substitute equal to its source text, so the entity is left in place; the copied share is their part of all substitutes.
- **Distinct substitute share**: the part of substitutes that only one distinct source text received; a low share means a model reuses the same few substitutes.
- **Near-copied substitute** (near-copy, near-copied share): a substitute that is not a copy but whose edit similarity with its source, ignoring case, is 0.85 or more, such as "Ivan Horvath" for "Ivan Horvat".
- **Contained substitute** (contained share): a substitute that holds its source text or sits inside it, ignoring case, the shorter text four characters or more, such as "Dr. Ivan Horvat"; counted only when neither copied nor near-copied.
- **Charged share** (charged): the part of substitutes that are copied, near-copied or contained, three classes that never overlap; protected exact F1 counts each such gold entity as a miss.
- **Edit similarity**: one minus the Levenshtein distance between two strings over the longer one's length, so 1 means equal; the distance is the fewest single-character insertions, deletions and substitutions turning one into the other.
- **Protected exact F1**: exact F1 in which a gold entity whose substitute is copied, near-copied or contained counts as a miss, even when GLiNER finds it; higher means more substitutes are found as the right entity and fewer leak.
- **Multilingual GLiNER**: the public GLiNER urchade/gliner_multi-v2.1, used without fine-tuning to score every dataset with one detector.
- **Distinct substitutes per source entity**: the number of distinct substitutes a model gave, divided by the number of distinct source texts, per dataset; below 1 means it gave the same substitute to different sources.
- **Varied source share**: of the distinct source texts, the share a model gave more than one distinct substitute; high means it renames the same entity differently.
- **Shared substitute share**: of the distinct substitutes, the share a model gave to more than one distinct source; high means it reuses one name for different entities.
- **Top-five substitute share**: the part of all substitutes taken by the five most frequent ones; a high share means a model falls back on a few fillers.
- **Source-text share**: the part of source entities of four characters or more whose text, ignoring case and whitespace, still occurs in their rebuilt unit, whether left by the model or by a failed search.
- **One-change reading**: the earlier experiment's comparison on Synthetic PII with its fine-tuned detector, changing only the copy charge, so a changed word is due to the charge alone.
- **Plain exact F1**: exact F1 with no copy charge, the score the paper reports; set beside protected exact F1, it separates the effect of the charge from everything else.
- **Slovene gap**: exact F1 on Slovene sentences minus the unweighted mean over the other six Synthetic PII languages; below zero means Slovene scores lower.
- **Judged gap** (gap to rate): a sentence with one entity left out, shown to the judge with every candidate substitute for that place.
- **Top group**: the sets whose protected exact F1 interval of difference to the dataset's highest set still includes zero.
- **Pass line**: the line between a passing word, better or equivalent, and worse; a model crosses it when one score passes it and another reads it worse.
- **Leave-one-dataset-out** (left-out dataset, cut): the comparison repeated five times, each time averaging over four datasets, to see whether one dataset decides a word.
- **Left in place**: a source entity whose text, whitespace ignored, still stands in its substituted sentence, whether the model copied it or the rebuild never replaced it.
- **Spacing mismatch**: a source entity whose tokens joined by spaces, such as "October 1 , 2023", do not occur in the sentence's text, so the rebuild never finds and replaces it.
- **Traced substitute** (traced share): a substitute read from its own sentence by aligning the substituted sentence with the original, or from the replacement file where alignment cannot place it; the traced share is the part of gold entities so explained.
- **Lost entity** (lost as misses): a source entity missing from the rebuilt gold of its sentence; counted as a miss, it charges the model for substitutes the rebuild could not place.
- **Regenerated reference**: Gemma3-12B generating its substitutes again on this experiment's generation path, three times, as the model every newer model is compared with.
- **Tokenizer**: the part of a language model that splits text into the tokens it reads and writes; token counts here use each model's own tokenizer.
- **vLLM**: an open-source engine that serves a language model on a GPU and answers many requests in one batch.
- **Thinking mode** (reasoning, thinking on): a setting of reasoning models such as Qwen3 that lets the model write out its reasoning before the answer; only the answer is kept as the substitute.

## Datasets and sources

- **Direct identifier**: an entity that identifies a person on its own, such as a full name; TAB marks it for masking.
- **Quasi identifier**: an entity that identifies a person only together with others, such as a date, place or job; TAB marks it for masking too.
- **MAPA**: EU legal texts annotated with personal entities for anonymization in the EU's official languages; the test split used here holds 21 languages, as language versions of two court judgments.
- **TAB** (Text Anonymization Benchmark): English ECHR judgments in which every personal identifier is annotated as a direct identifier, a quasi identifier or one needing no mask.
- **ECHR** (European Court of Human Rights): the court whose published judgments make up TAB.
- **EU** (European Union): the union of member states whose legal texts, in its official languages, make up MAPA.

## Other

- **Outcome word** (word): the label a rule gives a clause or record: better, equivalent, worse or undecided for a comparison; confirmed, refuted or inconclusive for a bar; answered or unanswered for a measurement; adopted, rejected or partial for a record.
- **Reading** (single-score, broader-score, undecided reading): the named branch of a Verdict rule an outcome takes, saying what follows from it, such as which score the paper reports.
- **Adoption candidate**: a change to the evaluation code a verdict suggests, written as a proposal; a later development task adopts it.
- **Design critique**: a review of an experiment's design by a separate reviewer before its runs; it proposes changes, and the user accepts or declines each.
- **Tier** (tracked, scratch): the class of a run and the folder its outputs go to; tracked runs feed findings, scratch runs only test code.
- **Clause**: one prediction a record states before its runs, such as a hypothesis H1, a comparison C1 or a question Q1; a finding reads a clause when it reports the quantity the clause names.
- **Reproduction check** (Table 1 check, reproduction gate): the test that the paper's scoring, recomputed from the saved predictions, matches the paper's Table 1 within 0.005; a test set that fails it is left out of the fixed-score tables.
- **Separated**: a difference whose Holm-adjusted permutation p is below 0.05; a pair not tested has no p and is neither.
- **Label filter**: the set of entity labels kept when scoring; the two-label filter keeps person and organization only.
- **Tracked run**: an MLflow run on a pushed commit that a finding may cite, as opposed to a scratch run made while building the code.
- **Diagnostic clause** (diagnostic): a clause whose reading explains the result but never moves the verdict; a decisive clause decides it.
- **Measured clause** (measured): a clause read by reporting a quantity and its spread, with no test against a bar or margin.
- **Finding weight** (key, supporting, minor): a key finding decides a clause; a supporting one qualifies a named key finding; a minor one is worth noting only.
- **Pivot**: closing a round because a finding calls for a different design under the same question.
- **Reference check**: the test, set before the runs, that the regenerated Gemma3-12B scores no more than 0.03 exact F1 below the paper's Gemma3-12B set on Synthetic PII.
- **Run map**: the config listing every generated test set to predict, with its variant, dataset and seed.
- **Bonferroni split**: dividing the error rate over the comparisons made, so 5% over six comparisons gives a 98.3% interval per comparison.
- **Variant** (arm): one version of the method an experiment compares, declared in `variants.yaml` before its runs, with a round and an optional parent it changes.
- **LLM** (large language model): a neural network trained on large text corpora that writes text from a prompt; here the models that write the substitutes.
- **Zero-shot**: used on a task's data without training on it; the multilingual GLiNER predicts entities in test sets it was never fine-tuned on.
- **BIO** (BIO tags): a token labelling scheme marking each token as the beginning of an entity, inside one, or outside any, so multi-word entities can be labelled.
- **MIT** (MIT License): a permissive open-source licence that allows reuse and changes with attribution.
