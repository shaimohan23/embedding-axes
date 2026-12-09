"""Synthetic tests for the random-direction control and axis matching."""

import numpy as np
import pytest

from embaxes.validate import (
    build_intrusion_item,
    compare_to_baseline,
    guess_intruder_by_cohesion,
    intrusion_accuracy,
    match_components,
    random_direction_baseline,
    score_held_out,
    shuffled_target_baseline,
    train_test_split_indices,
)


def test_true_direction_beats_random_and_shuffled_baselines():
    rng = np.random.default_rng(1)
    n_words, dim = 800, 12
    matrix = rng.normal(size=(n_words, dim))
    direction = np.zeros(dim)
    direction[0] = 1.0
    target = matrix[:, 0] + rng.normal(scale=0.15, size=n_words)
    _train, test = train_test_split_indices(n_words, test_fraction=0.5, rng=rng)

    score = score_held_out(matrix, direction, target, test)
    held_out = matrix[test]
    held_target = target[test]
    random_base = random_direction_baseline(held_out, held_target, n_random=150, rng=rng)
    projection = held_out @ direction
    shuffled = shuffled_target_baseline(projection, held_target, n_random=150, rng=rng)

    assert score > 0.8
    assert score > random_base.mean
    assert score > shuffled.mean
    assert random_base.fraction_at_most(score) > 0.95
    assert shuffled.fraction_at_most(score) > 0.95
    comparison = compare_to_baseline(score, random_base)
    assert comparison["z"] > 2


def test_match_components_recovers_permutation_and_sign():
    rng = np.random.default_rng(2)
    n_components, dim = 6, 15
    left = rng.normal(size=(n_components, dim))
    left /= np.linalg.norm(left, axis=1, keepdims=True)
    permutation = rng.permutation(n_components)
    signs = rng.choice(np.array([-1.0, 1.0]), size=n_components)
    right = left[permutation] * signs[:, None]

    match = match_components(left, right)
    assert np.array_equal(match.row_ind, np.arange(n_components))
    assert match.mean_abs_cosine > 0.999
    aligned = right[match.col_ind] * match.signs[:, None]
    assert np.allclose(aligned, left, atol=1e-6)
    assert len(set(match.col_ind.tolist())) == n_components


def test_match_components_rejects_a_zero_row():
    left = np.eye(3)
    right = np.eye(3)
    right[1] = 0.0
    with pytest.raises(ValueError):
        match_components(left, right)


def test_intrusion_item_uses_high_words_and_a_low_intruder():
    words = [f"w{i}" for i in range(30)]
    scores = np.arange(30, dtype=float)
    item = build_intrusion_item(words, scores, n_top=5, intruder_pool=5, rng=np.random.default_rng(0))
    assert len(item.words) == 5
    assert item.words[item.intruder_index] == item.intruder
    assert item.intruder in {f"w{i}" for i in range(5)}
    assert set(item.words) - {item.intruder} == {"w29", "w28", "w27", "w26"}
    assert intrusion_accuracy([item], [item.intruder_index]) == 1.0
    assert intrusion_accuracy([item], [(item.intruder_index + 1) % 5]) == 0.0


def test_cohesion_heuristic_finds_geometric_outlier():
    rng = np.random.default_rng(0)
    cluster = rng.normal(scale=0.01, size=(4, 8))
    cluster[:, 0] += 1.0
    outlier = np.zeros(8)
    outlier[1] = 1.0
    vectors = np.vstack([cluster, outlier])
    assert guess_intruder_by_cohesion(vectors) == 4
