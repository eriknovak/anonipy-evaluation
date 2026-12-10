import numpy as np

from src.utils.ner_evaluation import holm, paired_bootstrap, permutation_test

# per-sentence (tp, fp, fn) for 200 sentences of one entity each
HIT = [1, 0, 0]
MISS = [0, 1, 1]
RNG = np.random.default_rng(0)
MOSTLY_RIGHT = np.array([HIT if RNG.random() < 0.9 else MISS for _ in range(200)])
MOSTLY_WRONG = np.array([HIT if RNG.random() < 0.5 else MISS for _ in range(200)])


def test_paired_bootstrap_interval_lies_above_zero_for_a_clearly_better_model():
    difference, low, high = paired_bootstrap(MOSTLY_RIGHT, MOSTLY_WRONG, n=500, seed=1)

    assert 0 < low <= difference <= high


def test_paired_bootstrap_of_a_model_against_itself_is_zero_width():
    assert paired_bootstrap(MOSTLY_RIGHT, MOSTLY_RIGHT, n=200, seed=1) == (0.0, 0.0, 0.0)


def test_permutation_test_separates_a_clearly_better_model():
    assert permutation_test(MOSTLY_RIGHT, MOSTLY_WRONG, n=999, seed=1) < 0.01


def test_permutation_test_of_a_model_against_itself_gives_p_one():
    assert permutation_test(MOSTLY_RIGHT, MOSTLY_RIGHT, n=999, seed=1) == 1.0


def test_holm_adjusts_in_input_order_and_keeps_the_order_of_ranks():
    adjusted = holm([0.01, 0.04, 0.03])

    assert np.allclose(adjusted, [0.03, 0.06, 0.06])
