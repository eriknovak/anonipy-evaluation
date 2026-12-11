import numpy as np

from src.utils.ner_evaluation import averaged_bootstrap, holm, paired_bootstrap, permutation_test, two_level_bootstrap

# per-sentence (tp, fp, fn) for 200 sentences of one entity each
HIT = [1, 0, 0]
MISS = [0, 1, 1]
RNG = np.random.default_rng(0)


def hit_counts(share: float, sentences: int = 200) -> np.ndarray:
    return np.array([HIT if RNG.random() < share else MISS for _ in range(sentences)])


MOSTLY_RIGHT = hit_counts(0.9)
MOSTLY_WRONG = hit_counts(0.5)
# three seeds per model, shape (seeds, sentences, 3)
SEEDS_RIGHT = np.stack([hit_counts(0.9) for _ in range(3)])
SEEDS_WRONG = np.stack([hit_counts(0.5) for _ in range(3)])
# seeds far apart: the spread between them dwarfs the sentence noise
SEEDS_SCATTERED = np.stack([hit_counts(share) for share in (0.5, 0.7, 0.9)])
SEEDS_TIGHT = np.stack([hit_counts(0.7) for _ in range(3)])


def test_paired_bootstrap_interval_lies_above_zero_for_a_clearly_better_model():
    difference, low, high = paired_bootstrap(MOSTLY_RIGHT, MOSTLY_WRONG, n=500, seed=1)

    assert 0 < low <= difference <= high


def test_paired_bootstrap_of_a_model_against_itself_is_zero_width():
    assert paired_bootstrap(MOSTLY_RIGHT, MOSTLY_RIGHT, n=200, seed=1) == (0.0, 0.0, 0.0)


def test_paired_bootstrap_with_one_seed_matches_the_single_set_interval():
    single = paired_bootstrap(MOSTLY_RIGHT, MOSTLY_WRONG, n=500, seed=1)

    assert paired_bootstrap(MOSTLY_RIGHT[None], MOSTLY_WRONG[None], n=500, seed=1) == single


def test_paired_bootstrap_over_seeds_reports_the_seed_averaged_f1_difference():
    f1_by_seed = lambda counts: [2 * c[:, 0].sum() / (2 * c[:, 0].sum() + c[:, 1].sum() + c[:, 2].sum()) for c in counts]
    expected = np.mean(f1_by_seed(SEEDS_RIGHT)) - np.mean(f1_by_seed(SEEDS_WRONG))

    difference, low, high = paired_bootstrap(SEEDS_RIGHT, SEEDS_WRONG, n=500, seed=1)

    assert np.isclose(difference, expected) and 0 < low <= difference <= high


def test_paired_bootstrap_interval_narrows_at_a_lower_level():
    _, low_95, high_95 = paired_bootstrap(SEEDS_RIGHT, SEEDS_WRONG, n=500, seed=1)
    _, low_80, high_80 = paired_bootstrap(SEEDS_RIGHT, SEEDS_WRONG, n=500, seed=1, level=0.8)

    assert low_95 < low_80 and high_80 < high_95


def test_two_level_bootstrap_of_a_model_against_itself_is_centred_on_zero():
    difference, low, high = two_level_bootstrap(SEEDS_RIGHT, SEEDS_RIGHT, n=500, seed=1)

    assert difference == 0.0 and low < 0 < high


def test_two_level_bootstrap_interval_lies_above_zero_for_a_clearly_better_model():
    difference, low, high = two_level_bootstrap(SEEDS_RIGHT, SEEDS_WRONG, n=500, seed=1)

    assert 0 < low <= difference <= high


def test_two_level_bootstrap_widens_beyond_the_sentence_interval_when_seeds_scatter():
    _, sentence_low, sentence_high = paired_bootstrap(SEEDS_SCATTERED, SEEDS_TIGHT, n=2000, seed=1)
    _, two_level_low, two_level_high = two_level_bootstrap(SEEDS_SCATTERED, SEEDS_TIGHT, n=2000, seed=1)

    assert two_level_high - two_level_low > 1.5 * (sentence_high - sentence_low)


def test_permutation_test_separates_a_clearly_better_model():
    assert permutation_test(MOSTLY_RIGHT, MOSTLY_WRONG, n=999, seed=1) < 0.01


def test_permutation_test_of_a_model_against_itself_gives_p_one():
    assert permutation_test(MOSTLY_RIGHT, MOSTLY_RIGHT, n=999, seed=1) == 1.0


def test_holm_adjusts_in_input_order_and_keeps_the_order_of_ranks():
    adjusted = holm([0.01, 0.04, 0.03])

    assert np.allclose(adjusted, [0.03, 0.06, 0.06])


def own_clusters(counts: np.ndarray) -> np.ndarray:
    return np.arange(counts.shape[-2])


def test_averaged_bootstrap_of_equal_sets_is_zero_width():
    difference, low, high = averaged_bootstrap(
        [SEEDS_RIGHT, SEEDS_WRONG], [SEEDS_RIGHT, SEEDS_WRONG], [own_clusters(SEEDS_RIGHT)] * 2, n=200, seed=1
    )

    assert difference == low == high == 0


def test_averaged_bootstrap_weighs_each_dataset_equally_whatever_its_size():
    # a 0.4 gain on 200 sentences and none on 2,000 average to a 0.2 gain
    large = np.stack([hit_counts(0.7, sentences=2000) for _ in range(3)])
    difference, low, high = averaged_bootstrap(
        [SEEDS_RIGHT, large], [SEEDS_WRONG, large], [own_clusters(SEEDS_RIGHT), own_clusters(large)], n=500, seed=1
    )

    single, _, _ = paired_bootstrap(SEEDS_RIGHT, SEEDS_WRONG, n=10)
    assert np.isclose(difference, single / 2)
    assert low < difference < high


def test_averaged_bootstrap_widens_when_sentences_of_one_document_share_their_outcome():
    # 20 documents of 10 sentences each, every sentence of a document hit or missed alike
    documents = np.repeat(np.arange(20), 10)
    shares = RNG.random(20) < 0.7
    shared = np.stack([np.array([HIT if shares[d] else MISS for d in documents])] * 3)

    _, sentence_low, sentence_high = averaged_bootstrap([shared], [SEEDS_TIGHT], [own_clusters(shared)], n=500, seed=1)
    _, document_low, document_high = averaged_bootstrap([shared], [SEEDS_TIGHT], [documents], n=500, seed=1)

    assert document_high - document_low > sentence_high - sentence_low


def test_averaged_bootstrap_widens_when_seeds_are_resampled_and_scatter():
    _, sentence_low, sentence_high = averaged_bootstrap(
        [SEEDS_SCATTERED], [SEEDS_TIGHT], [own_clusters(SEEDS_SCATTERED)], n=500, seed=1
    )
    _, seed_low, seed_high = averaged_bootstrap(
        [SEEDS_SCATTERED], [SEEDS_TIGHT], [own_clusters(SEEDS_SCATTERED)], n=500, seed=1, resample_seeds=True
    )

    assert seed_high - seed_low > sentence_high - sentence_low
