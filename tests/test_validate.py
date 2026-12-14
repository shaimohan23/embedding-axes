"""Synthetic tests for the random-direction control and axis matching."""

import numpy as np
import pytest

from embaxes.validate import (
    benjamini_hochberg,
    binary_auc,
    choose_component_count,
    bonferroni_reject,
    build_intrusion_item,
    compare_to_baseline,
    correlations_with_masks,
    guess_intruder_by_cohesion,
    intrusion_accuracy,
    label_intrusion_accuracy,
    match_components,
    match_score_axes,
    max_abs_pearson_of_rotation,
    median_stability,
    nameable_by_fdr,
    triangle_universal,
    pairwise_auc,
    projection_ranks,
    random_direction_baseline,
    random_direction_p_values,
    score_held_out,
    shuffle_name_p_values,
    shuffled_target_baseline,
    topk_hit_rate,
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


def test_match_score_axes_recovers_a_signed_swap():
    rng = np.random.default_rng(4)
    words = 40
    base = rng.normal(size=(words, 3))
    swapped = np.column_stack([base[:, 1], -base[:, 2], base[:, 0]])
    match = match_score_axes(base, swapped)
    assert match.mean_abs_cosine > 0.999
    assert list(match.col_ind[np.argsort(match.row_ind)]) == [2, 0, 1]


def test_triangle_universal_requires_every_pair():
    rng = np.random.default_rng(5)
    base = rng.normal(size=(30, 3))
    same = match_score_axes(base, base)
    broken = base.copy()
    broken[:, 2] = rng.normal(size=30)
    ab = match_score_axes(base, base)
    ac = match_score_axes(base, broken)
    bc = match_score_axes(base, broken)
    mask = triangle_universal(ab, ac, bc, threshold=0.7)
    assert mask.tolist() == [True, True, False]
    assert triangle_universal(same, same, same, threshold=0.7).all()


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


def test_benjamini_hochberg_keeps_the_prefix_that_passes():
    rejected = benjamini_hochberg([0.01, 0.02, 0.03, 0.9], alpha=0.05)
    assert rejected.tolist() == [True, True, True, False]
    # 0.05/4 = 0.0125, so only the first p-value is inside the Bonferroni cutoff.
    assert bonferroni_reject([0.01, 0.02, 0.03, 0.9], alpha=0.05).tolist() == [True, False, False, False]


def test_choose_component_count_prefers_the_largest_stable_k():
    records = [
        {"k": 25, "n_stable": 25, "fraction_stable": 1.0},
        {"k": 50, "n_stable": 45, "fraction_stable": 0.9},
        {"k": 100, "n_stable": 40, "fraction_stable": 0.4},
    ]
    assert choose_component_count(records) == (50, "largest_k_with_fraction_at_least_0.8")
    low = [
        {"k": 25, "n_stable": 10, "fraction_stable": 0.4},
        {"k": 50, "n_stable": 40, "fraction_stable": 0.7},
        {"k": 100, "n_stable": 40, "fraction_stable": 0.4},
    ]
    assert choose_component_count(low) == (100, "max_stable_count")


def test_binary_auc_and_stability_threshold():
    assert binary_auc([3, 4], [0, 1]) == 1.0
    assert binary_auc([0, 1], [3, 4]) == 0.0
    assert binary_auc([1, 1], [1, 1]) == 0.5
    many = pairwise_auc(np.array([[3.0], [4.0]]), np.array([[0.0], [1.0]]))
    assert many.shape == (1,)
    assert many[0] == 1.0
    matched = np.array([[0.95, 0.91, 0.99, 0.2], [0.5, 0.4, 0.6, 0.55]])
    median, stable = median_stability(matched, threshold=0.9)
    assert stable.tolist() == [True, False]
    assert median[0] == np.median([0.95, 0.91, 0.99, 0.2])


def test_rotation_max_correlation_matches_the_rotated_columns():
    rng = np.random.default_rng(0)
    scores = rng.normal(size=(50, 6))
    target = rng.normal(size=50)
    rotation, _ = np.linalg.qr(rng.normal(size=(6, 6)))
    rotated = scores @ rotation
    brute = max(abs(np.corrcoef(rotated[:, j], target)[0, 1]) for j in range(6))
    fast = max_abs_pearson_of_rotation(scores, target, rotation)
    assert fast == pytest.approx(brute, abs=1e-8)


def test_fdr_nameable_requires_both_nulls():
    strong = np.array([0.001] * 30 + [0.5] * 270)
    weak = np.full(300, 0.2)
    assert int(nameable_by_fdr(strong, strong).sum()) == 30
    assert int(nameable_by_fdr(strong, weak).sum()) == 0


def test_label_correlation_ranks_its_own_axis_and_beats_a_shuffle():
    rng = np.random.default_rng(0)
    n_words, dim, n_axes = 80, 6, 4
    words = rng.normal(size=(n_words, dim))
    labels = np.eye(dim)[:n_axes]
    word_norms = np.linalg.norm(words, axis=1, keepdims=True)
    label_cosine = labels @ (words / word_norms).T
    axis_scores = words[:, :n_axes].T
    keep = np.ones_like(label_cosine, dtype=bool)
    # The first held-out row is a label word and must not count.
    keep[:, 0] = False
    correlation = correlations_with_masks(label_cosine, axis_scores, keep)
    assert np.all(np.argmax(correlation, axis=1) == np.arange(n_axes))
    assert np.all(np.diag(correlation) > 0.95)
    # A perfect match still ties the null when the permutation lands on the true axis,
    # so the exact p-value is 1/n_axes.
    shuffled = shuffle_name_p_values(correlation)
    assert np.allclose(shuffled, 1 / n_axes)
    ranks = projection_ranks(labels @ np.eye(dim)[:n_axes].T)
    assert np.all(ranks == 1)
    assert topk_hit_rate(ranks, 1) == 1.0
    p_random = random_direction_p_values(
        words,
        label_cosine,
        keep,
        np.diag(correlation),
        n_random=200,
        rng=rng,
    )
    assert np.all(p_random < 0.05)


def test_label_intrusion_finds_an_orthogonal_intruder():
    rng = np.random.default_rng(0)
    n_words, dim = 40, 4
    vectors = rng.normal(scale=0.01, size=(n_words, dim))
    vectors[:, 0] += 1.0
    intruders = np.arange(30, 40)
    vectors[intruders, 0] = 0.0
    vectors[intruders, 1] = 1.0
    scores = np.zeros((n_words, 1))
    scores[:, 0] = vectors[:, 0]
    label = np.zeros((1, dim))
    label[0, 0] = 1.0
    cosine = label @ (vectors / np.linalg.norm(vectors, axis=1, keepdims=True)).T
    eligible = np.ones_like(cosine, dtype=bool)
    result = label_intrusion_accuracy(
        scores, cosine, eligible, rng=rng, n_true=4, intruder_pool=10, n_repeats=8
    )
    assert result["accuracy"] > 0.8


def test_cohesion_heuristic_finds_geometric_outlier():
    rng = np.random.default_rng(0)
    cluster = rng.normal(scale=0.01, size=(4, 8))
    cluster[:, 0] += 1.0
    outlier = np.zeros(8)
    outlier[1] = 1.0
    vectors = np.vstack([cluster, outlier])
    assert guess_intruder_by_cohesion(vectors) == 4
