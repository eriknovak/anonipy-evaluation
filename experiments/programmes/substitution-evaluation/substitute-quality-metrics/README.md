---
title: Do the newer models still match Gemma3-12B once copied substitutes count as misses on five datasets?
slug: substitute-quality-metrics
short: Broader substitute scoring
category: validation
branch: exp/substitute-quality-metrics
base_commit: faec1d3
status: draft
kind:
ticket:
pr:
mlflow:
builds_on: [new-models-substitution]
varies: []
uses: []
tests: []
evidence: {}
types: [evaluation]
concluded:
---
# Do the newer models still match Gemma3-12B once copied substitutes count as misses on five datasets?

## Hypothesis

- **Question**: When a substitute that copies or nearly copies its source entity counts as a miss, and the substitutes are scored on three more datasets with one multilingual GLiNER, do the newer models still match Gemma3-12B, and does the paper's single score on Synthetic PII reach the same verdicts?
- **Decision it informs**: Which local model the paper names as best and the anonipy library may recommend, and whether the paper's evaluation reports a copy-charged score over five datasets, with repetition counts, in place of GLiNER F1 on Synthetic PII alone.
- **Builds on**:
  - `new-models-substitution`: it found four newer models equivalent to Gemma3-12B on Synthetic PII, but counted a copied entity as found and read one test set only; this experiment charges copies and adds three datasets.
- **Disclosure**: numbers seen: before these clauses were written, the copied and near-copied shares and the repetition counts of every model's seed-0 substitutes from the earlier experiment were computed on Synthetic PII and CoNLL-2003 ([scoping table](tables/scoping-substitute-metrics.csv)); Qwen3-8B copied 8.2% of Synthetic PII entities and Gemma3-12B 0.1%. No model has been scored on the three new datasets.
- **Statement**: At least one newer model still matches Gemma3-12B within 0.02 copy-charged F1 averaged over the datasets, and the paper's single score gives a different verdict for at least one model.
- **Rationale**:
  - **The earlier score rewards copying.** GLiNER finds a copied entity as readily as a real substitute, so a model that leaves names in place loses no F1; Qwen3-8B copied about one Synthetic PII entity in twelve and still read equivalent.
  - **One test set decided the earlier verdicts.** The ranking already moved between Synthetic PII and CoNLL-2003, so three more datasets in other domains and languages test whether any verdict depends on the test set.
  - **Related work charges leaked entities.** Pissarra et al. 2024 count an entity as protected only when no window of the output reaches an edit similarity of 0.85 with it, and Yermilov et al. 2023 report the share of original entities left after pseudonymization.
  - **The data can carry the comparisons, by the counts on disk.** MAPA's test split holds 5,978 entities in 21 languages, TAB's 7,371 mentions in 127 court documents and SSJ500k's 620 entities in 893 Slovene sentences ([scoping table](tables/scoping-datasets.csv)); seven models at three seeds need about 290,000 calls on the new datasets, and the earlier experiment's tracked speeds put one seed of all seven models at about 7 minutes of generation.
- **Predictions**: The population is the substitutes of six models and Gemma3-12B, three seeds each, on the test sets that pass the detector gate of [D3] among Synthetic PII, CoNLL-2003, MAPA, TAB and SSJ500k; the target is protected exact F1 scored by one multilingual GLiNER, averaged over the seeds and then over the datasets with equal weight; every interval is a paired bootstrap that resamples documents in TAB and MAPA and sentences elsewhere, within each dataset, 10,000 resamples ([D1], [D2], [D3]).
  - **C1–C6 — A model against `gemma3-12b-vllm` on protected exact F1 averaged over the datasets**: better if the 98.3% interval of the difference (95% split over the six comparisons) lies above +0.02; worse if it lies below −0.02, or if the model would otherwise read better or equivalent but the 98.3% interval of one dataset's difference lies wholly below −0.05 — equivalent, read as at least as good a substitute generator, when its lower end lies above −0.02, it does not lie above +0.02 and no dataset fails the floor; undecided otherwise ([D1], [D7]; measured by [M6]).
    - C1 — qwen3-8b
    - C2 — qwen3-14b
    - C3 — gemma3n-e4b
    - C4 — mistral-small-24b
    - C5 — olmo2-13b
    - C6 — gemma3-4b-vllm
  - **H1 — GLiNER F1 on Synthetic PII alone gives the same verdicts as the broader score**: confirmed if no model crosses the pass line, and at most three of the six read undecided on either score; refuted if at least one model crosses it, reading better or equivalent on one score and worse on the other, where the single score's word is the one it read against Gemma3-12B in the earlier experiment — an undecided word on either side is no disagreement; inconclusive when no model crosses but four or more read undecided on either score. A refutation means the paper's single score can change which models it reports as matching Gemma3-12B ([D4]; measured by [M6]).
  - **Q1 · diagnostic · measured — How often does each model copy or nearly copy its source entities?**: read on `tables/leakage-by-variant.csv`; reported as the copied, near-copied and contained shares and the share of source text still in the rebuilt sentence, per model, dataset and label, with a bootstrap 95% interval over the same units as C1–C6 — it says which models leak names into the anonymized text, beside the averaged score ([D2]; measured by [M7]).
  - **Q2 · diagnostic · measured — How often does each model reuse the same substitutes?**: read on `tables/repetition-by-variant.csv`; reported as distinct substitutes per distinct source entity and the share of the five most frequent substitutes, per model and dataset, with a bootstrap 95% interval, compared across models within a dataset only — it shows the collapse onto fillers such as "John Doe" that F1 cannot see, and is read before any model is named a library candidate ([D8]; measured by [M7]).
  - **Verdict rule**: At least one of C1–C6 better or equivalent with H1 confirmed is adopted, the single-score reading: the paper keeps GLiNER F1 on Synthetic PII as its main score and reports the five-dataset score as a robustness check. At least one better or equivalent with H1 refuted is adopted, the broader-score reading: the paper reports the copy-charged score over five datasets as its main score, with the leakage and repetition tables. In both readings the library candidates are the passing models, picked by speed as in the earlier experiment. All of C1–C6 worse is rejected: Gemma3-12B stays the paper's best local model, and H1 says which score the paper reports. None better or equivalent with at least one undecided is partial, the undecided reading, with H1 deciding the score as above. H1 inconclusive leaves the score as the paper has it and the record says so. The gate of [D3] is read before these clauses are pre-registered; when fewer than three datasets pass it, the round closes with pivot before any generation.
  - **Read beside the clauses, not as clauses**: the detector gate of [D3], exact F1 of the multilingual GLiNER on each original test set and on each MAPA language; the one-change reading, protected exact F1 under the paper's checkpoint on Synthetic PII at three seeds by the earlier rule, which changes only the copy charge; plain exact F1 under the multilingual GLiNER, without the copy charge; C1–C6 read per dataset, with each dataset's interval half-width; C1–C6 with each dataset left out in turn; substituted minus original F1 per dataset; exact F1 of the paper's checkpoints on Synthetic PII and CoNLL-2003; the lost-entity share and protected F1 with lost entities counted as misses; TAB read on its direct and quasi identifiers only; repeated source entities in one sentence or document that got more than one substitute, and distinct source entities that got the same one, both set by the generation path rather than the model; the length of each substitute over its source's; empty, schema-breaking and cut-off replies per model and dataset.
- **Outcome**: open

## Rounds

### R1 — seven models on five datasets, copies charged

- **Opened**: 2026-12-11
- **Tests**: Whether the earlier equivalences survive a score that charges copied substitutes and averages over five datasets, before the paper's model list and main score are final.
- **Clauses**: C1, C2, C3, C4, C5, C6, H1, Q1, Q2
- **Budget**: 6 GPU hours on one GPU of the lab server; the round closes before any generation if fewer than three datasets pass the gate of [D3].
- **Pre-registered at**:
- **Closed**:

## Design

- **What counts**: a true positive is a predicted (text, label) pair that equals a gold pair of the rebuilt sentence, as in the earlier experiment, whose substitute is not a near-copy of its source entity ([D2]). For example, "Ana Novak" replacing "Ivan Horvat" and found as a person counts; "Ivan Horvat" left in place, "Ivan Horvath" or "Dr. Ivan Horvat" does not, even when GLiNER finds it; "15 March 2019" replacing "12 March 2019" counts, since nearby dates and numbers are fair substitutes.
- **Inputs**: The original Synthetic PII and CoNLL-2003 test sets and the earlier experiment's three seeds of substitutes for them; the test splits of MAPA, TAB and SSJ500k from Hugging Face; one public multilingual GLiNER and the paper's two fine-tuned checkpoints, described in `## Datasets`.
- **Method / factors**:
  - Convert the three new test sets to the paper's sentence format, with mapped labels ([M1])
  - Predict the original test sets with the multilingual GLiNER and read its gate, before the clauses are pre-registered ([M4])
  - Generate one seeded substitute per entity of the new test sets with each model, three seeds ([M2])
  - Rebuild each test set from the substitutes ([M3])
  - Predict every rebuilt test set with the multilingual GLiNER ([M4])
  - Score protected exact F1 per dataset, charging near-copies as misses ([M5])
  - Compare each model with Gemma3-12B on the average over datasets ([M6])
  - Count copies, near-copies and repeated substitutes per model and dataset ([M7])
  - Factors: the generating model is the scientific factor; the dataset is a fixed factor averaged over with equal weight; the seed is a nuisance factor, three per model ([D5]); the prompt, reply schema and temperature are the earlier experiment's, so its substitutes on the two old datasets are reused unchanged.
- **Metrics**: primary protected exact F1 averaged over the datasets; secondary plain exact F1, copied share, near-copied share, distinct substitutes per source entity, top-five substitute share — each defined in `experiments/GLOSSARY.md`
- **Protocol**: three seeds (0, 1, 2) per model; one tracked generation run per model and new dataset, covering its three seeds, and one tracked prediction run per dataset covering every rebuilt set; GLiNER inference is deterministic. The label words are frozen in the config before the gate, and the gate is read once on the original test sets, before any model generates ([D3], [D6]). Smoke runs use sentences outside every test set, and one model regenerates Synthetic PII at seed 0 with the extended script to check it repeats the stored substitutes. Every table is recomputed by `analysis.py` from the saved substitutes and predictions.
- **Compute**: 6 GPU hours — one 96 GB GPU of the lab server, every run one after another in one background window.
- **People**: none — no annotation.
- **Data access**: public data — MAPA (CC-BY-4.0), TAB (MIT) and SSJ500k (CC-BY-SA-4.0) from Hugging Face; seven model weights already cached on the lab server.
- **External dependency**: none — every model runs locally on the lab server.

## Datasets

- **Synthetic PII** (benchmark; silver labels): one item is a short synthetic message in one of seven languages with its personal-data entities, labelled by an LLM. It is the paper's test set as the earlier experiment copied it, read with every label [size](tables/dataset-synthetic-pii-summary.csv) [fields](tables/dataset-synthetic-pii-fields.csv) [sentences and entities per language](tables/dataset-synthetic-pii-statistics.csv)
- **CoNLL-2003** (benchmark; gold labels): one item is an English news sentence with its named entities. It is the paper's copied test set, scored on person, organization and location only, so the miscellaneous label leaves the gold [D6] [size](tables/dataset-conll2003-summary.csv) [fields](tables/dataset-conll2003-fields.csv) [sentences and entities per label](tables/dataset-conll2003-statistics.csv)
- **MAPA** (benchmark; gold labels): one item is a sentence of an EU court judgment with its coarse entities. The test split holds two judgments, each translated into about twenty languages, so the same names recur in every language; joelniklaus/mapa, fetched 2026-12-11, sentences without a kept entity left out [D9] [size](tables/dataset-mapa-summary.csv) [fields](tables/dataset-mapa-fields.csv) [sentences and entities per language](tables/dataset-mapa-statistics.csv)
- **TAB** (benchmark; gold labels): one item is a chunk of at most 200 words of an English ECHR judgment, cut between sentences, with one annotator's mentions and each one's identifier type. ildpil/text-anonymization-benchmark, fetched 2026-12-11; every chunk keeps its document, the unit the bootstrap resamples [D9] [size](tables/dataset-tab-summary.csv) [fields](tables/dataset-tab-fields.csv) [chunks and entities per label](tables/dataset-tab-statistics.csv)
- **SSJ500k** (benchmark; gold labels): one item is a Slovene sentence from mixed sources with its named entities. classla/ssj500k, fetched 2026-12-11, sentences without a kept entity left out [D9] [size](tables/dataset-ssj500k-summary.csv) [fields](tables/dataset-ssj500k-fields.csv) [sentences and entities per label](tables/dataset-ssj500k-statistics.csv)

## Methods

### M1 — Convert the new test splits to sentence format

- **Input**: The raw test and validation splits of MAPA (one row per sentence, its tokens and coarse BIO tags), TAB (one row per document and annotator, its text and character-offset mentions) and SSJ500k (CoNLL-U sentences, the entity tag in the last column), pinned by revision in `raw/SOURCE.txt`.
- **Output**: One JSON list per dataset and split in `final/<dataset>-<split>/original.json`, each item the paper's `text`, `language`, `tokenized_text` and inclusive token spans in `ner`, plus its document, annotator or sentence id; `conversion.json` beside it counts dropped labels, widened spans and changed entity texts. The test splits feed [M4], the validation splits the smoke runs only.
- **How**:
  1. Read each unit as text plus character spans: MAPA joins its tokens with spaces, SSJ500k places its tokens in the sentence's text line, TAB keeps the first quality-checked annotator's mentions with each one's identifier type: direct, quasi, or no masking needed.
  2. Split each TAB document into chunks of at most `tab.max_words` words by GLiNER's word pattern, cutting at the last sentence start that fits outside every mention, else at the last such word.
  3. Map each kept label to its English word and drop the rest; drop a unit with no kept entity left.
  4. Collapse every whitespace run to one space, tokenize with the spaCy tokenizer of the unit's language (the multi-language one for Maltese), and widen each span to the tokens it touches. A TAB entity merging several mentions takes the most protective of their identifier types, direct before quasi before no masking.
- **Settings**: `datasets.<name>.labels` (each kept source label and its word), `datasets.mapa.languages` (the language name each MAPA code records), `tab.max_words` (200, the most words in one TAB chunk)
- **Code**: `experiments/programmes/substitution-evaluation/substitute-quality-metrics/prepare_test_sets.py::prepare_test_set`

### M2 — Generate one seeded substitute per entity

- **Input**: The original test split of MAPA, TAB or SSJ500k from [M1], one model of `variants.yaml` and one run seed.
- **Output**: One substitutes file per model, dataset and seed in `generations/<tier>/<dataset>/<model>/seed<n>-substitutes.jsonl`, one record per entity span with its source text, label, request seed and substitute, and whether the reply kept the schema or was cut off; speed and failed-reply counts in MLflow. Synthetic PII and CoNLL-2003 reuse the earlier experiment's tracked files [D5].
- **How**: the earlier experiment's generation, unchanged ([new-models-substitution:M1]).
  1. Each distinct gold span of a unit makes one request, seeded by a hash of the run seed and the span's place, so a rerun repeats it.
  2. The model answers the paper's prompt, "What is a random {label} replacement for {text}? Respond only with the replacement.", with the source text and its English label word, constrained to a JSON object with one replacement field.
  3. A tracked run reads only the listed original and checks its SHA-256 against the `SHA256SUMS` beside it. Gemma3-12B regenerating Synthetic PII at seed 0 with this experiment's config repeated all 3,432 stored substitutes.
- **Settings**: `configs/generation.yaml`: `originals` (each dataset's original test split), `paths` (the output files), `generation` (temperature 0.7, top-p 0.95, seeds 0, 1 and 2, shared by every model), `variants` (each model's vLLM settings, equal to the earlier experiment's, which a test asserts). The longest prompt, 819 tokens on MAPA, fits every model's 2,048-token context with the 128-token reply.
- **Code**: `experiments/programmes/substitution-evaluation/new-models-substitution/generate_substituted_test_sets.py::main`, `src/utils/vllm_label_generator.py::generate_substitutes`

### M3 — Rebuild each test set from substitutes

- **Input**: The original test split and the substitutes of one model and seed from [M2].
- **Output**: One rebuilt test set per model, dataset and seed in `generations/<tier>/<dataset>/<model>/seed<n>-test-set.json`, in the original's order and shape.
- **How**: the earlier experiment's rebuild, unchanged ([new-models-substitution:M2]).
  1. Replace each gold span's source text, its tokens joined by spaces, by its substitute at its first occurrence in the unit's text.
  2. Tokenize the new text with the spaCy tokenizer of the unit's language, and make every place a substitute's tokens occur a gold span under its source's label.
  3. A source whose joined tokens do not occur in the text, as for the 1% to 5% of entities whose text spaCy re-splits ([M1]), stays in the text; its substitute then adds no gold span.
- **Code**: `src/utils/helpers.py::rebuild_test_set`, `::substitute_example`

### M4 — Predict each test set with multilingual GLiNER

- **Input**: The original test split of each of the five datasets, from [M1] or the copied paper sets, and each model's rebuilt test set per seed from [M3], the earlier experiment's for Synthetic PII and CoNLL-2003; each unit with its text and gold token spans.
- **Output**: One JSON line per unit in `predictions/<tier>/<dataset>/<test set>.jsonl`, the test set being `original` or `<model>-seed<n>`, with its language, prompted labels, gold and predicted (text, label) pairs; exact scores in MLflow; `tables/detector-gate-f1-by-dataset.csv` and `tables/detector-gate-f1-by-language.csv`, written by `analysis.py` from the originals.
- **How**:
  1. Keep the unit's gold entities of the dataset's kept labels and prompt GLiNER with exactly those labels.
  2. Predict at threshold `threshold`; a gold entity is its tokens joined by spaces, a prediction is its span of the text.
  3. Score exact precision, recall and F1 over the (text, label) pairs of each unit, summed over units, per dataset and per language.
  4. A dataset whose exact F1 on its original test set reaches `gate_f1` enters the average of C1–C6 [D3].
- **Settings**: `model` and `revision` (the pinned multilingual GLiNER), `threshold` (0.5, the prediction threshold), `gate_f1` (0.5, the gate on each original test set), in `configs/detector.yaml`
- **Code**: `experiments/programmes/substitution-evaluation/substitute-quality-metrics/predict_test_sets.py::main`, `experiments/programmes/substitution-evaluation/substitute-quality-metrics/analysis.py::gate_rows`

### M5 — Score protected exact F1 per dataset

- **Input**: One rebuilt test set from [M3], its predictions from [M4] and the substitutes it was rebuilt from [M2].
- **Output**: True positives, false positives, false negatives, precision, recall and F1 of one rebuilt set, and the count of charged gold entities; read by [M6] and [M7].
- **How**:
  1. Each gold entity of a rebuilt unit finds its source spans: the substitutes of that unit whose text, without whitespace, equals the gold text.
  2. Lower-case both texts and collapse whitespace runs. A substitute is copied if it equals its source, near-copied if its edit similarity $s = 1 - d(a, b) / \max(|a|, |b|)$ reaches 0.85, where $d$ is the Levenshtein distance, the fewest single-character insertions, deletions and substitutions turning one text into the other, and contained if one text holds the other and the shorter has four characters or more. A source whose digits make up half or more of its non-space characters, such as "12 March 2019", skips the similarity test [D2].
  3. A gold entity with any copied, near-copied or contained source is charged: it leaves the unit's gold, and a prediction with the same text and label leaves the predictions, so it counts as a miss and not as a false positive.
  4. Score the remaining gold and predictions by exact (text, label) match, summed over units; with nothing charged this is plain exact F1.
- **Settings**: `NEAR_COPY_SIMILARITY` (0.85, the similarity at which a substitute is a near-copy) and `MIN_CONTAINED_CHARS` (4, the shortest text that counts as contained), constants in the module
- **Code**: `experiments/programmes/substitution-evaluation/substitute-quality-metrics/substitute_metrics.py::protected_scores`, `::copy_class`, `::edit_similarity`

### M6 — Compare each model with Gemma3-12B on the dataset average

- **Input**: The per-unit protected exact counts of [M5] for each model and for Gemma3-12B at seeds 0, 1 and 2, on each dataset that passed the gate of [D3]; each unit's document in MAPA and TAB, the unit itself elsewhere.
- **Output**: Per model, the averaged F1 difference from Gemma3-12B with its 98.3% interval, each dataset's difference and interval, and the outcome word of C1–C6; the one-change reading per model; H1's word.
- **How**:
  1. On dataset $d$, a model's F1 at seed $k$ is $F_{dk} = 2\,TP / (2\,TP + FP + FN)$ from its counts summed over units, and $\bar F_d$ its mean over seeds. The averaged difference is $\Delta = \frac{1}{D} \sum_{d} (\bar F_d - \bar F^{\mathrm{ref}}_d)$ over the $D$ passing datasets.
  2. Each of 10,000 resamples draws, within each dataset, its documents or sentences with replacement and keeps every unit of a drawn one; both models are scored on the same draw, and $\Delta$ is recomputed. The interval is the 0.85th to 99.15th percentile, 95% split over the six comparisons.
  3. A model reads better if the interval's lower end lies above +0.02, worse if its upper end lies below −0.02, equivalent if its lower end lies above −0.02, and undecided otherwise. A model that would read better or equivalent reads worse if the same bootstrap on one dataset alone gives an interval wholly below −0.05 [D7].
  4. The one-change reading scores Synthetic PII's protected counts from the earlier experiment's predictions under the paper's checkpoint, with the earlier sentence bootstrap at 98.3% and the rule of step 3 without the floor [D4].
  5. H1 reads refuted if one model reads better or equivalent on one score and worse on the other, the single score's word being its word in the earlier experiment; otherwise confirmed if at most three of the six read undecided on either score, and inconclusive if more do.
- **Settings**: `MARGIN` (0.02), `FLOOR` (−0.05, the per-dataset bound of [D7]), `DECISIVE_LEVEL` (0.983), `RESAMPLES` (10,000), `RESAMPLING_SEED` (0), constants in `analysis.py`
- **Code**: `experiments/programmes/substitution-evaluation/substitute-quality-metrics/analysis.py::broad_comparison`, `::comparison_outcome`, `::one_change_comparison`, `::h1_reading`, `src/utils/ner_evaluation.py::averaged_bootstrap`

### M7 — Count copies, near-copies and repeated substitutes

- **Input**: The substitutes of one model, dataset and seed from [M2], and the rebuilt test set from [M3].
- **Output**: Per model, dataset and seed, and per label: the copied, near-copied and contained shares, distinct substitutes per source, the top-five share, the mean length ratio and the failed-reply counts; the share of source text still in the rebuilt units. The analysis writes them to `tables/leakage-by-variant.csv` and `tables/repetition-by-variant.csv` [Q1, Q2].
- **How**:
  1. Lower-case and trim every source and substitute [D8]. Class each substitute by [M5] step 2, in the order copied, near-copied, contained, so the three classes do not overlap; their sum is the charged share, the near-copies of [D2].
  2. Distinct substitutes per source is the number of distinct substitutes over the number of distinct sources. The top-five share is the count of the five most frequent substitutes over all substitutes.
  3. The length ratio is a substitute's characters over its source's, averaged over substitutes. Empty, schema-breaking and cut-off replies are counted as the generation flagged them.
  4. The source-text share is the part of sources of four characters or more whose text, case and whitespace ignored, still occurs in their rebuilt unit's text, so a source the rebuild could not replace ([M3] step 3) counts as still there.
- **Code**: `experiments/programmes/substitution-evaluation/substitute-quality-metrics/substitute_metrics.py::substitute_rows`, `::aggregate_rows`, `::source_text_share`

## Decisions

### D1 — Read equivalence at 0.02 on the dataset average

- **Decision**: Each model is compared with Gemma3-12B on protected exact F1 averaged over the datasets that pass the gate, with equal weight, at the earlier experiment's 0.02 margin. The 98.3% paired bootstrap interval resamples within each dataset: documents in TAB and MAPA, whose mentions of one name are not independent, and sentences in the other three.
- **Why**: Equal weights stop TAB's 7,371 mentions from deciding alone, and keeping the margin of [new-models-substitution D1] lets H1 compare verdicts reached under the same rule.
- **Alternatives**:
  - Pool all entities: TAB and MAPA would hold most of the weight and Slovene almost none.
  - Read each dataset separately: 30 comparisons, and a verdict rule for every split between datasets.
- **History**:
  - 2026-12-11 (before runs) first version.
  - 2026-12-11 (before runs; user) MAPA's 41 documents are language versions of two judgments, so its interval is narrower than its independence warrants; kept in the average, with leave-one-dataset-out read beside.

### D2 — Count a near-copy substitute as a miss

- **Decision**: Ignoring case, a substitute is a near-copy if it equals, contains or sits inside its source (four characters or more), or has an edit similarity of 0.85 or more; mostly-digit sources such as dates skip the similarity test. A near-copied gold entity is a miss, and its matching prediction is dropped, not a false positive. Gold with two sources is charged if either is near-copied.
- **Why**: A copied name is a privacy failure that the earlier score counted as a success; 0.85 is the protection threshold of Pissarra et al. 2024, whose window over the output the containment test stands in for. A date moved by three days hides the original, so similarity alone would charge fair substitutes.
- **Alternatives**:
  - Charge exact copies only: "Ivan Horvath" for "Ivan Horvat" would still count as protected.
  - Count the matching prediction as a false positive too: charges one copy twice.
  - Report leakage only beside F1: H1 would then compare two scores that both reward copying.
- **History**:
  - 2026-12-11 (before runs) first version.

### D3 — Score every dataset with one multilingual GLiNER

- **Decision**: One public multilingual GLiNER, urchade/gliner_multi-v2.1 at threshold 0.5, scores every dataset with each sentence's gold labels. A dataset below 0.5 exact F1 on its original test set leaves the average. The gate is read once, after the label words are frozen and before pre-registration; if Synthetic PII fails, H1 reads the one-change reading alone.
- **Why**: The new datasets have no fine-tuned checkpoint, and one detector keeps the five scores comparable; its model card names one training set, web text labelled by an LLM (urchade/pile-mistral-v0.1), and none of the five test sets. A detector that misses most original entities cannot tell a good substitute from a bad one.
- **Alternatives**:
  - Fine-tune a GLiNER per dataset: one training run each, and TAB's long documents need a split first.
  - Keep the paper's checkpoints and score the new datasets without a detector: the averaged score would mix two kinds of measure.
- **History**:
  - 2026-12-11 (before runs; user) first version.

### D4 — Take the paper-protocol verdicts from the earlier experiment

- **Decision**: H1 compares each model's outcome word under C1–C6 with its word in the earlier experiment: C1, C2, C3, C5 and C6 there for five models, and the read-beside comparison for Gemma3-4B.
- **Why**: Those words are the verdicts the paper would state from its single score. Two of them sit near the bound, so only a crossing of the pass line counts as a disagreement; the one-change reading on the paper's checkpoint shows whether a crossing comes from the copy charge or from the detector and datasets.
- **History**:
  - 2026-12-11 (before runs) first version.
  - 2026-12-11 (before runs; user) only pass-line crossings disagree, and the one-change reading is added, from the design critique.

### D5 — Generate three seeds and reuse the earlier substitutes

- **Decision**: Each model generates with run seeds 0, 1 and 2 on the three new datasets; on Synthetic PII and CoNLL-2003 the earlier experiment's three seeds of substitutes are reused unchanged.
- **Why**: Three seeds match the earlier experiment, so H1 compares verdicts reached on the same number of generations, and they cost about 7 minutes of generation each ([new-models-substitution:F3]).
- **Alternatives**:
  - One seed: the earlier seed spread was measured on another score and detector, and the words would rest on fewer generations than the earlier ones.
- **History**:
  - 2026-12-11 (before runs) first version.

### D6 — Keep the privacy labels each dataset shares

- **Decision**: Labels are mapped to fixed English words, set before the gate and never changed after it: person, organization, location, address, date and code. MAPA keeps person, organization, address and date; TAB keeps person, organization, location, date and code; SSJ500k and CoNLL-2003 keep person, organization and location; Synthetic PII keeps its own labels. Miscellaneous, amount, quantity and demographic labels are dropped.
- **Why**: Dropped labels are rare, such as MAPA's 24 amounts, or name no identifier that a substitute should replace. Words fixed in advance cannot be tuned on the test originals through the gate. The earlier records scored CoNLL-2003's miscellaneous label; the one-change reading keeps the paper's labels.
- **History**:
  - 2026-12-11 (before runs) first version.
  - 2026-12-11 (before runs; user) words frozen before a single gate reading, from the design critique.

### D7 — Fail a model with a clear loss on one dataset

- **Decision**: A model that would read better or equivalent on the average reads worse if the 98.3% interval of its difference from Gemma3-12B on any one dataset lies wholly below −0.05.
- **Why**: Averaging over datasets divides a loss on one of them, so a model that copies one Synthetic PII entity in nine could pass on the average; −0.05 is two and a half times the margin, wide enough that the smaller datasets' noise does not trip it alone.
- **Alternatives**:
  - Cap the near-copied share against the reference's: a second metric in the pass rule, and the copy charge already sits in the score.
- **History**:
  - 2026-12-11 (before runs; user) first version, from the design critique.

### D8 — Count repetition within each dataset

- **Decision**: Substitutes are compared after lower-casing and trimming; distinct substitutes per distinct source and the top-five share are computed per model, dataset and seed, averaged over seeds, and compared across models within a dataset only.
- **Why**: Both counts shift with the size and label mix of a dataset, so a ratio from CoNLL-2003 cannot be set against one from SSJ500k.
- **History**:
  - 2026-12-11 (before runs) first version.

### D9 — Keep only units holding a kept entity

- **Decision**: The three new test sets keep only the units with at least one entity of a kept label. TAB keeps one annotator per document, the first quality-checked one, and is cut into chunks of at most 200 GLiNER words, between sentences and never inside a mention.
- **Why**: An entity-free sentence is the same in every rebuilt set. CoNLL-2003 stays whole as the paper scores it; its 215 sentences with only miscellaneous entities count nothing. One annotator gives one gold per document, and the multilingual GLiNER reads at most 384 words, which the labels share.
- **Alternatives**:
  - Keep every sentence: MAPA would grow from 3,227 to 10,590 sentences, mostly unchanged text.
  - Pool TAB's annotators: overlapping, conflicting gold spans in one document.
- **History**:
  - 2026-12-11 (before runs) first version.
  - 2026-12-11 (before runs; user) TAB keeps each mention's identifier type, so TAB can be read on its direct and quasi identifiers; texts and spans are unchanged.

## Findings

## Verdict

## Reproduce
