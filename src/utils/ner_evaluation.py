from functools import partial

from typing_extensions import List, Literal, Tuple, TypedDict, Union
import numpy as np
from scipy import stats


# ======================================
# Constants
# ======================================


# resamples evaluated at once; bounds memory to batch x sentences x 3 counts
RESAMPLE_BATCH = 1000


# ======================================
# Typings
# ======================================


Scoring = Literal["paper-scoring", "fixed-scoring"]


class Entity(TypedDict):
    text: str
    label: str


# ======================================
# Helper functions
# ======================================


def compute_metrics(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    """Compute precision, recall, and F1 score.

    Args:
        tp: Number of true positives.
        fp: Number of false positives.
        fn: Number of false negatives.

    Returns:
        The precision, recall, and F1 score.
    """
    p = tp / (tp + fp) if tp + fp > 0 else 0.0
    r = tp / (tp + fn) if tp + fn > 0 else 0.0
    f1 = 2 * p * r / (p + r) if p + r > 0 else 0.0

    return p, r, f1


def longest_common_substring(text1: str, text2: str) -> float:
    """Find the longest common substring between two strings.

    Args:
        text1: The first string.
        text2: The second string.

    Returns:
        The length of the longest common substring.
    """

    m = len(text1)
    n = len(text2)
    lcsuff = np.zeros((m + 1, n + 1))
    result = 0  # To store length of the longest common substring

    # Building the lcsuff table in bottom-up fashion
    for i in range(m + 1):
        for j in range(n + 1):
            if i == 0 or j == 0:
                lcsuff[i][j] = 0
            elif text1[i - 1] == text2[j - 1]:
                lcsuff[i][j] = lcsuff[i - 1][j - 1] + 1
                result = max(result, lcsuff[i][j])
            else:
                lcsuff[i][j] = 0

    return result


# ======================================
# NER evaluation functions
# ======================================


def _exact_ner_evaluation(
    true_ents: List[Entity], pred_ents: List[Entity], scoring: Scoring = "paper-scoring"
) -> Tuple[float, float, float]:
    """Evaluate named entity recognition performance using exact matching.

    Args:
        true_ents: List of true entities.
        pred_ents: List of predicted entities.
        scoring: "paper-scoring" counts an example with no true and no predicted
            entity as one true positive; "fixed-scoring" counts nothing for it.

    Returns:
        The true positives, false positives, and false negatives.
    """
    if len(true_ents) == 0 and len(pred_ents) == 0:
        return (1, 0, 0) if scoring == "paper-scoring" else (0, 0, 0)

    true_ents_set = set((ent["text"], ent["label"]) for ent in true_ents)
    pred_ents_set = set((ent["text"], ent["label"]) for ent in pred_ents)

    tp = len(true_ents_set & pred_ents_set)
    fp = len(pred_ents_set - true_ents_set)
    fn = len(true_ents_set - pred_ents_set)

    return tp, fp, fn


def _relaxed_ner_evaluation(true_ents: List[Entity], pred_ents: List[Entity]) -> Tuple[float, float, float]:
    """Evaluate named entity recognition performance using relaxed matching.

    When using relaxed matching, the algorithm considers an entity as correct if the
    predicted entity contains the true entity. The labels of both entities must also match.

    Args:
        true_ents: List of true entities.
        pred_ents: List of predicted entities.

    Returns:
        The true positives, false positives, and false negatives.
    """
    true_ents_set = set((ent["text"], ent["label"]) for ent in true_ents)
    pred_ents_set = set((ent["text"], ent["label"]) for ent in pred_ents)

    tp = 0
    for true_ent in true_ents_set:
        for pred_ent in pred_ents_set:
            if true_ent[1] == pred_ent[1] and true_ent[0] in pred_ent[0]:
                tp += 1
                break

    fp = max(len(pred_ents_set) - tp, 0)
    fn = max(len(true_ents_set) - tp, 0)
    return tp, fp, fn


def _overlap_ner_evaluation(
    true_ents: List[Entity], pred_ents: List[Entity]
) -> Tuple[float, float, float]:
    """Evaluate named entity recognition performance using overlap matching.

    It is based on the longest common substring between the true and predicted entities.
    Furthermore, the label of the entity is also considered during the evaluation. The
    inspiration for this algorithm comes from the following paper:

    @inproceedings{bert-score,
        title={BERTScore: Evaluating Text Generation with BERT},
        author={Tianyi Zhang* and Varsha Kishore* and Felix Wu* and Kilian Q. Weinberger and Yoav Artzi},
        booktitle={International Conference on Learning Representations},
        year={2020},
        url={https://openreview.net/forum?id=SkeHuCVFDr}
    }

    Args:
        true_ents: List of true entities.
        pred_ents: List of predicted entities.

    Returns:
        The precision, recall, and F1 score.
    """

    if len(true_ents) == 0 and len(pred_ents) == 0:
        return 1.0, 1.0, 1.0
    if len(true_ents) == 0 or len(pred_ents) == 0:
        return 0.0, 0.0, 0.0

    text_matrix = np.zeros((len(true_ents), len(pred_ents)))
    label_matrix = np.zeros((len(true_ents), len(pred_ents)))

    for i, true_ent in enumerate(true_ents):
        for j, pred_ent in enumerate(pred_ents):
            label_matrix[i, j] = true_ent["label"] == pred_ent["label"]
            text_matrix[i, j] = longest_common_substring(
                true_ent["text"], pred_ent["text"]
            ) / len(true_ent["text"])

    matrix = text_matrix * label_matrix
    p = np.mean(np.max(matrix, axis=0))
    r = np.mean(np.max(matrix, axis=1))
    f1 = 2 * p * r / (p + r) if p + r > 0 else 0.0

    return p, r, f1


def count_ner_matches(
    true_ents: List[List[Entity]],
    pred_ents: List[List[Entity]],
    match_type: Union[Literal["exact"], Literal["relaxed"]] = "exact",
    scoring: Scoring = "paper-scoring",
) -> np.ndarray:
    """Count true positives, false positives and false negatives per example.

    Args:
        true_ents: List of true entities for each example.
        pred_ents: List of predicted entities for each example.
        match_type: The matching to use, either "exact" or "relaxed".
        scoring: How an example without entities counts, see `_exact_ner_evaluation`.

    Returns:
        An integer array of shape (examples, 3) holding tp, fp and fn per example.

    Raises:
        ValueError: If the lists differ in length or the match type is unknown.
    """
    if len(true_ents) != len(pred_ents):
        raise ValueError(
            f"true and predicted entity lists differ in length: {len(true_ents)} != {len(pred_ents)}"
        )
    # relaxed matching never counts an example without entities, so scoring is exact-only
    eval_funcs = {"exact": partial(_exact_ner_evaluation, scoring=scoring), "relaxed": _relaxed_ner_evaluation}
    if match_type not in eval_funcs:
        raise ValueError(f"Unknown match_type method: {match_type}")

    counts = [eval_funcs[match_type](t, p) for t, p in zip(true_ents, pred_ents)]
    return np.array(counts, dtype=int).reshape(-1, 3)


def count_lost_entities(source_ents: List[List[Entity]], substituted_ents: List[List[Entity]]) -> np.ndarray:
    """Count, per sentence, the source entities missing from the substituted gold.

    A net count: two source entities given one shared substitute also count, and an extra substituted pair offsets one.

    Args:
        source_ents: The original test set's gold entities for each sentence.
        substituted_ents: The substituted test set's gold entities for the same sentences.

    Returns:
        An integer array with, per sentence, the distinct source (text, label) pairs
        minus the distinct substituted ones, floored at zero.

    Raises:
        ValueError: If the lists differ in length.
    """
    if len(source_ents) != len(substituted_ents):
        raise ValueError(
            f"source and substituted entity lists differ in length: {len(source_ents)} != {len(substituted_ents)}"
        )

    lost = [
        len({(e["text"], e["label"]) for e in source}) - len({(e["text"], e["label"]) for e in substituted})
        for source, substituted in zip(source_ents, substituted_ents)
    ]
    return np.maximum(np.array(lost, dtype=int), 0)


def evaluate_ner_performance(
    true_ents: List[List[Entity]],
    pred_ents: List[List[Entity]],
    match_type: Union[
        Literal["exact"], Literal["relaxed"], Literal["overlap"]
    ] = "exact",
    scoring: Scoring = "paper-scoring",
) -> Tuple[float, float, float]:
    """Evaluate named entity recognition performance.

    Args:
        true_ents: List of true entities for each example.
        pred_ents: List of predicted entities for each example.
        match_type: The evaluation method to use, either "exact", "relaxed" or "overlap".
        scoring: How an example without entities counts in exact matching.

    Returns:
        The precision, recall, and F1 score.
    """
    if len(true_ents) != len(pred_ents):
        raise ValueError("The number of true and predicted entities must be the same.")

    if match_type not in ["exact", "relaxed", "overlap"]:
        raise ValueError(f"Unknown match_type method: {match_type}")

    if match_type == "overlap":
        p, r, f1 = 0.0, 0.0, 0.0
        for true_ent, pred_ent in zip(true_ents, pred_ents):
            _p, _r, _f1 = _overlap_ner_evaluation(true_ent, pred_ent)
            p, r, f1 = p + _p, r + _r, f1 + _f1
        p, r, f1 = p / len(true_ents), r / len(true_ents), f1 / len(true_ents)
        return p, r, f1

    tp, fp, fn = count_ner_matches(true_ents, pred_ents, match_type, scoring).sum(axis=0)
    return compute_metrics(int(tp), int(fp), int(fn))


# ======================================
# Significance tests
# ======================================


def _f1_from_counts(counts: np.ndarray) -> np.ndarray:
    """F1 from per-sentence (tp, fp, fn) counts summed over the sentence axis, the second to last."""
    tp, fp, fn = np.moveaxis(counts.sum(axis=-2), -1, 0)
    denominator = 2 * tp + fp + fn
    return np.divide(2 * tp, denominator, out=np.zeros(denominator.shape), where=denominator > 0)


def bootstrap_f1(counts: np.ndarray, n: int = 1000, seed: int = 0) -> Tuple[float, float, float]:
    """F1 with its percentile bootstrap 95% interval over resampled sentences.

    Args:
        counts: Per-sentence (tp, fp, fn), shape (sentences, 3), as `count_ner_matches` returns.
        n: The number of resamples.
        seed: The resampling seed; one seed draws the same sentences for every model.

    Returns:
        The F1 on all sentences and the interval's low and high ends.
    """
    def statistic(index, axis=-1):
        return _f1_from_counts(counts[index])

    result = stats.bootstrap(
        (np.arange(len(counts)),), statistic, n_resamples=n, method="percentile", batch=RESAMPLE_BATCH, rng=seed
    )
    interval = result.confidence_interval
    return float(_f1_from_counts(counts)), float(interval.low), float(interval.high)


def _counts_by_seed(counts_a: np.ndarray, counts_b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Both models' counts as (seeds, sentences, 3), a single set taken as one seed."""
    counts_a = counts_a if counts_a.ndim == 3 else counts_a[None]
    counts_b = counts_b if counts_b.ndim == 3 else counts_b[None]
    if counts_a.shape[1:] != counts_b.shape[1:]:
        raise ValueError(f"count arrays differ in sentences: {counts_a.shape[1:]} != {counts_b.shape[1:]}")
    return counts_a, counts_b


def _seed_averaged_f1(counts_by_seed: np.ndarray) -> float:
    """F1 of each seed on all sentences, averaged over seeds."""
    return float(_f1_from_counts(counts_by_seed).mean())


def paired_bootstrap(
    counts_a: np.ndarray, counts_b: np.ndarray, n: int = 1000, seed: int = 0, level: float = 0.95
) -> Tuple[float, float, float]:
    """The seed-averaged F1 difference of two models with its paired percentile sentence interval.

    Both models are scored on the same resampled sentences, so the interval is paired.
    A resampled sentence keeps every seed's counts, and each resample's F1 is averaged
    over seeds; with one seed this is the plain paired sentence bootstrap.

    Args:
        counts_a: Model a's per-sentence (tp, fp, fn), shape (sentences, 3) or (seeds, sentences, 3).
        counts_b: Model b's counts on the same sentences, in the same order; its seeds may differ in number.
        n: The number of resamples.
        seed: The resampling seed.
        level: The interval's confidence level.

    Returns:
        Seed-averaged F1 of a minus that of b on all sentences, and the interval's low and high ends.

    Raises:
        ValueError: If the two count arrays cover different numbers of sentences.
    """
    counts_a, counts_b = _counts_by_seed(counts_a, counts_b)

    def statistic(index, axis=-1):
        return _f1_from_counts(counts_a[:, index]).mean(axis=0) - _f1_from_counts(counts_b[:, index]).mean(axis=0)

    result = stats.bootstrap(
        (np.arange(counts_a.shape[1]),),
        statistic,
        n_resamples=n,
        confidence_level=level,
        method="percentile",
        batch=RESAMPLE_BATCH,
        rng=seed,
    )
    interval = result.confidence_interval
    difference = _seed_averaged_f1(counts_a) - _seed_averaged_f1(counts_b)
    return difference, float(interval.low), float(interval.high)


def two_level_bootstrap(
    counts_by_seed_a: np.ndarray, counts_by_seed_b: np.ndarray, n: int = 1000, seed: int = 0, level: float = 0.95
) -> Tuple[float, float, float]:
    """The seed-averaged F1 difference of two models with a percentile interval over seeds, then sentences.

    Each resample draws each model's seeds with replacement, independently, since a
    seed pairs no generation across models; then one draw of sentences with
    replacement, shared by both models. Its statistic is the F1 difference averaged
    over the drawn seeds.

    Args:
        counts_by_seed_a: Model a's per-sentence (tp, fp, fn) per seed, shape (seeds, sentences, 3).
        counts_by_seed_b: Model b's counts on the same sentences; its seeds may differ in number.
        n: The number of resamples.
        seed: The resampling seed.
        level: The interval's confidence level.

    Returns:
        Seed-averaged F1 of a minus that of b on all sentences, and the interval's low and high ends.

    Raises:
        ValueError: If the two count arrays cover different numbers of sentences.
    """
    counts_by_seed_a, counts_by_seed_b = _counts_by_seed(counts_by_seed_a, counts_by_seed_b)
    sentences = counts_by_seed_a.shape[1]
    rng = np.random.default_rng(seed)

    # draw both levels for every resample, in batches to bound memory
    differences = []
    for start in range(0, n, RESAMPLE_BATCH):
        size = min(RESAMPLE_BATCH, n - start)
        # times each sentence is drawn, shape (size, sentences)
        weights = rng.multinomial(sentences, np.full(sentences, 1 / sentences), size=size)
        f1_by_model = []
        for counts in (counts_by_seed_a, counts_by_seed_b):
            # summed counts per resample and seed, shape (size, seeds, 3)
            summed = np.einsum("bs,ksc->bkc", weights, counts)
            f1 = _f1_from_counts(summed[:, :, None, :])
            drawn = rng.integers(len(counts), size=(size, len(counts)))
            f1_by_model.append(np.take_along_axis(f1, drawn, axis=1).mean(axis=1))
        differences.append(f1_by_model[0] - f1_by_model[1])

    # percentile interval at the given level
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(np.concatenate(differences), [tail, 100 - tail])
    difference = _seed_averaged_f1(counts_by_seed_a) - _seed_averaged_f1(counts_by_seed_b)
    return difference, float(low), float(high)


def averaged_bootstrap(
    units_a: List[np.ndarray],
    units_b: List[np.ndarray],
    clusters: List[np.ndarray],
    n: int = 1000,
    seed: int = 0,
    level: float = 0.95,
    resample_seeds: bool = False,
) -> Tuple[float, float, float]:
    """The dataset-averaged, seed-averaged F1 difference of two models with its paired cluster interval.

    Each resample draws, within each dataset, its clusters with replacement, a
    document or a sentence, and keeps every unit of a drawn cluster; both models
    are scored on the same draw, so the interval is paired. Its statistic is
    the seed-averaged F1 difference of each dataset, averaged over the datasets
    with equal weight. With one dataset whose units are their own clusters it
    is the paired sentence bootstrap of `paired_bootstrap`.

    Args:
        units_a: Model a's per-unit (tp, fp, fn) per seed, one (seeds, units, 3) array per dataset.
        units_b: Model b's counts on the same units of the same datasets; its seeds may differ in number.
        clusters: The cluster of each unit, one array of length units per dataset.
        n: The number of resamples.
        seed: The resampling seed.
        level: The interval's confidence level.
        resample_seeds: Also draw each model's seeds with replacement in every resample,
            independently, as `two_level_bootstrap` does, so the interval carries the seed spread.

    Returns:
        The averaged difference on all units, and the interval's low and high ends.

    Raises:
        ValueError: If the lists differ in length, or a dataset's arrays differ in units.
    """
    if not len(units_a) == len(units_b) == len(clusters):
        raise ValueError(f"datasets differ in number: {len(units_a)}, {len(units_b)}, {len(clusters)} clusters")
    datasets = []
    for counts_a, counts_b, labels in zip(units_a, units_b, clusters):
        counts_a, counts_b = _counts_by_seed(counts_a, counts_b)
        if len(labels) != counts_a.shape[1]:
            raise ValueError(f"{len(labels)} cluster labels for {counts_a.shape[1]} units")
        # each unit's cluster as an index into the drawn cluster weights
        _, codes = np.unique(np.asarray(labels), return_inverse=True)
        datasets.append((counts_a, counts_b, codes))
    rng = np.random.default_rng(seed)

    # draw every dataset's clusters for each resample, in batches to bound memory
    differences = []
    for start in range(0, n, RESAMPLE_BATCH):
        size = min(RESAMPLE_BATCH, n - start)
        averaged = np.zeros(size)
        for counts_a, counts_b, codes in datasets:
            count = codes.max() + 1
            # times each unit is drawn, through its cluster, shape (size, units)
            weights = rng.multinomial(count, np.full(count, 1 / count), size=size)[:, codes]
            f1_by_model = []
            for counts in (counts_a, counts_b):
                f1 = _f1_from_counts(np.einsum("bu,kuc->bkc", weights, counts)[:, :, None, :])
                if resample_seeds:
                    f1 = np.take_along_axis(f1, rng.integers(len(counts), size=(size, len(counts))), axis=1)
                f1_by_model.append(f1.mean(axis=1))
            averaged += (f1_by_model[0] - f1_by_model[1]) / len(datasets)
        differences.append(averaged)

    # percentile interval at the given level
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(np.concatenate(differences), [tail, 100 - tail])
    difference = np.mean([_seed_averaged_f1(a) - _seed_averaged_f1(b) for a, b, _ in datasets])
    return float(difference), float(low), float(high)


def permutation_test(counts_a: np.ndarray, counts_b: np.ndarray, n: int = 10000, seed: int = 0) -> float:
    """Two-sided paired permutation p-value for the F1 difference of two models.

    Each permutation swaps, sentence by sentence and with probability one half,
    which model's counts the sentence contributes.

    Args:
        counts_a: Model a's per-sentence (tp, fp, fn), shape (sentences, 3).
        counts_b: Model b's counts on the same sentences, in the same order.
        n: The number of permutations.
        seed: The permutation seed.

    Returns:
        The p-value, with SciPy's add-one correction for a randomized test.

    Raises:
        ValueError: If the two count arrays cover different numbers of sentences.
    """
    if counts_a.shape != counts_b.shape:
        raise ValueError(f"count arrays differ in shape: {counts_a.shape} != {counts_b.shape}")

    # index both models' sentences, so swapping a pair of indices swaps a sentence
    stacked = np.concatenate([counts_a, counts_b])
    index_a = np.arange(len(counts_a))
    index_b = index_a + len(counts_a)

    def statistic(index_x, index_y, axis=-1):
        return _f1_from_counts(stacked[index_x]) - _f1_from_counts(stacked[index_y])

    result = stats.permutation_test(
        (index_a, index_b), statistic, permutation_type="samples", n_resamples=n, batch=RESAMPLE_BATCH, rng=seed
    )
    return float(result.pvalue)


def holm(pvalues: List[float]) -> List[float]:
    """Holm-adjusted p-values, in the input order.

    The k-th smallest of m p-values is multiplied by m - k + 1, then made
    non-decreasing in that order and capped at 1.

    Args:
        pvalues: The raw p-values of one family of tests.

    Returns:
        The adjusted p-values, one per input, in the input order.
    """
    m = len(pvalues)
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, index in enumerate(sorted(range(m), key=lambda i: pvalues[i])):
        running_max = max(running_max, min(1.0, (m - rank) * pvalues[index]))
        adjusted[index] = running_max

    return adjusted
