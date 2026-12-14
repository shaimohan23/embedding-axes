"""Score a direction, and match directions across seeds.

Two controls are implemented, and experiment writeups should use both:

- ``random_direction_baseline``: same words and target, random directions.
- ``shuffled_target_baseline``: same direction, target values permuted so the
  word alignment is destroyed. Herasimchyk et al. (2025) show that a mapping
  onto human norms can look successful for targets that are not real semantic
  features. The permutation baseline is a cheap control in that spirit. It is
  not a reimplementation of their procedure.

Word intrusion items are built here. Scoring them requires a judge (a person
or a model). Picking the intruder with the same projection that defined the
set is circular, so this module does not do that. ``guess_intruder_by_cohesion``
is a separate heuristic that uses cosine in the original embedding space.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass(frozen=True)
class ScoreBaseline:
    """Absolute Pearson correlations under a null."""

    scores: np.ndarray
    mean: float
    std: float

    def fraction_at_most(self, score: float) -> float:
        """Share of null scores that are less than or equal to ``score``."""

        return float(np.mean(np.asarray(self.scores) <= score))


@dataclass(frozen=True)
class AxisMatch:
    """Hungarian match of two bases on absolute cosine.

    ``col_ind[i]`` is the row of B matched to row ``row_ind[i]`` of A.
    ``signs[i]`` flips that row of B so the cosine with A is non-negative.
    """

    row_ind: np.ndarray
    col_ind: np.ndarray
    signs: np.ndarray
    abs_cosines: np.ndarray
    mean_abs_cosine: float


@dataclass(frozen=True)
class IntrusionItem:
    words: tuple[str, ...]
    intruder_index: int
    intruder: str
    axis: int | None = None


def train_test_split_indices(
    n: int,
    test_fraction: float = 0.5,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Random partition into ``(train_idx, test_idx)``. Both sides are non-empty."""

    if n < 2:
        raise ValueError("need at least 2 rows to split")
    if not 0.0 < test_fraction < 1.0:
        raise ValueError("test_fraction must be between 0 and 1")
    rng = np.random.default_rng() if rng is None else rng
    permutation = rng.permutation(n)
    n_test = int(round(n * test_fraction))
    n_test = min(max(n_test, 1), n - 1)
    return permutation[n_test:], permutation[:n_test]


def score_direction(X: np.ndarray, direction: np.ndarray, target: np.ndarray) -> float:
    """Absolute Pearson correlation of ``X @ unit(direction)`` with ``target``."""

    matrix = np.asarray(X, dtype=np.float64)
    direction = np.asarray(direction, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError("X must have shape (n_words, dim)")
    if direction.shape != (matrix.shape[1],):
        raise ValueError("direction must have shape (dim,)")
    if target.shape != (matrix.shape[0],):
        raise ValueError("target must have one value per word")
    if matrix.shape[0] < 3:
        raise ValueError("need at least 3 words to correlate")
    projection = matrix @ _unit(direction)
    return float(_abs_pearson_rows(projection.reshape(1, -1), target)[0])


def score_held_out(
    X: np.ndarray,
    direction: np.ndarray,
    target: np.ndarray,
    test_idx: np.ndarray,
) -> float:
    """``score_direction`` on the held-out rows. The direction is not refit."""

    test_idx = np.asarray(test_idx)
    return score_direction(np.asarray(X)[test_idx], direction, np.asarray(target)[test_idx])


def random_direction_baseline(
    X: np.ndarray,
    target: np.ndarray,
    n_random: int = 200,
    rng: np.random.Generator | None = None,
) -> ScoreBaseline:
    """Absolute correlations of Gaussian random unit directions with ``target``."""

    if n_random < 1:
        raise ValueError("n_random must be positive")
    matrix = np.asarray(X, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError("X must have shape (n_words, dim)")
    if target.shape != (matrix.shape[0],):
        raise ValueError("target must have one value per word")
    rng = np.random.default_rng() if rng is None else rng
    directions = rng.normal(size=(n_random, matrix.shape[1]))
    norms = np.linalg.norm(directions, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise RuntimeError("drew a zero direction")
    projections = (directions / norms) @ matrix.T
    scores = _abs_pearson_rows(projections, target)
    return _baseline(scores)


def shuffled_target_baseline(
    projection: np.ndarray,
    target: np.ndarray,
    n_random: int = 200,
    rng: np.random.Generator | None = None,
) -> ScoreBaseline:
    """Absolute correlations of ``projection`` with permutations of ``target``.

    The target's values stay the same. The pairing with words does not.
    """

    if n_random < 1:
        raise ValueError("n_random must be positive")
    projection = np.asarray(projection, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if projection.shape != target.shape or projection.ndim != 1:
        raise ValueError("projection and target must be 1d and the same length")
    if projection.shape[0] < 3:
        raise ValueError("need at least 3 words to correlate")
    rng = np.random.default_rng() if rng is None else rng
    scores = np.empty(n_random, dtype=np.float64)
    for index in range(n_random):
        scores[index] = float(
            _abs_pearson_rows(projection.reshape(1, -1), rng.permutation(target))[0]
        )
    return _baseline(scores)


def compare_to_baseline(score: float, baseline: ScoreBaseline) -> dict[str, float]:
    """Place one score on a null distribution."""

    std = baseline.std
    z = (score - baseline.mean) / std if std > 0 else float("inf")
    return {
        "score": float(score),
        "null_mean": baseline.mean,
        "null_std": std,
        "fraction_null_at_most": baseline.fraction_at_most(score),
        "z": float(z),
    }


def build_intrusion_item(
    words: Sequence[str],
    scores: np.ndarray,
    n_top: int = 5,
    intruder_pool: int = 50,
    rng: np.random.Generator | None = None,
    axis: int | None = None,
) -> IntrusionItem:
    """Build one word-intrusion item (Chang et al. 2009).

    The set has ``n_top - 1`` words from the high end of ``scores`` and one
    intruder drawn from the ``intruder_pool`` lowest-scoring words. The set is
    shuffled. A judge should return the intruder's index; chance is ``1 / n_top``.
    """

    if rng is None:
        raise ValueError("pass an rng so the item is reproducible")
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 1 or values.shape[0] != len(words):
        raise ValueError("scores must be one value per word")
    if n_top < 3:
        raise ValueError("intrusion sets need at least 3 words")
    if intruder_pool < 1:
        raise ValueError("intruder_pool must be positive")
    if len(words) < n_top + intruder_pool:
        raise ValueError("vocabulary is too small for this intrusion set")
    order = np.argsort(values, kind="mergesort")
    # Ascending order: the last n_top-1 rows are the high end, highest first.
    kept = order[-(n_top - 1) :][::-1]
    bottom = order[:intruder_pool]
    choice = int(rng.choice(bottom))
    members = [words[int(i)] for i in kept] + [words[choice]]
    permutation = rng.permutation(n_top)
    shuffled = tuple(members[int(i)] for i in permutation)
    intruder_index = int(np.flatnonzero(permutation == (n_top - 1))[0])
    return IntrusionItem(
        words=shuffled,
        intruder_index=intruder_index,
        intruder=words[choice],
        axis=axis,
    )


def intrusion_accuracy(items: Sequence[IntrusionItem], predicted_indices: Sequence[int]) -> float:
    """Fraction of items whose predicted index is the intruder."""

    if len(items) == 0:
        raise ValueError("no intrusion items")
    if len(items) != len(predicted_indices):
        raise ValueError("predictions and items have different lengths")
    hits = sum(int(predicted) == item.intruder_index for item, predicted in zip(items, predicted_indices))
    return hits / len(items)


def guess_intruder_by_cohesion(vectors: np.ndarray) -> int:
    """Index of the row with the lowest mean cosine to the other rows.

    ``vectors`` is ``(n_items, dim)``, one row per word in an intrusion set,
    in the original embedding space. This is a cohesion heuristic. It is not
    the human intrusion test, and it does not look at the axis that built the set.
    """

    matrix = np.asarray(vectors, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] < 3:
        raise ValueError("need at least 3 item vectors")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("zero vector in the intrusion set")
    unit_rows = matrix / norms
    similarity = unit_rows @ unit_rows.T
    n_items = similarity.shape[0]
    mean_to_others = (similarity.sum(axis=1) - 1.0) / (n_items - 1)
    return int(np.argmin(mean_to_others))


def match_components(A: np.ndarray, B: np.ndarray) -> AxisMatch:
    """Match rows of ``A`` to rows of ``B`` by absolute cosine (Hungarian).

    Both arrays are ``(n_components, dim)`` direction matrices, or rectangular
    with the same ``dim``. A sign flip is the same axis. Zero rows are rejected.
    ``mean_abs_cosine`` averages the matched pairs only.
    """

    left = np.asarray(A, dtype=np.float64)
    right = np.asarray(B, dtype=np.float64)
    if left.ndim != 2 or right.ndim != 2:
        raise ValueError("A and B must be 2d")
    if left.shape[1] != right.shape[1]:
        raise ValueError("A and B must have the same dimensionality")
    if min(left.shape[0], right.shape[0]) == 0:
        raise ValueError("A and B must have at least one component")
    cosine = _row_normalize(left) @ _row_normalize(right).T
    return _match_from_similarity(cosine)


def match_score_axes(A: np.ndarray, B: np.ndarray) -> AxisMatch:
    """Match columns of two word-score matrices by absolute Pearson correlation.

    ``A`` and ``B`` are ``(n_words, n_axes)`` and share the same word order.
    A sign flip is the same axis. ``AxisMatch.abs_cosines`` holds the matched
    absolute correlations. A constant column is rejected.
    """

    left = np.asarray(A, dtype=np.float64)
    right = np.asarray(B, dtype=np.float64)
    if left.ndim != 2 or right.ndim != 2:
        raise ValueError("A and B must be 2d")
    if left.shape[0] != right.shape[0]:
        raise ValueError("A and B must have one row per shared word")
    if left.shape[0] < 3:
        raise ValueError("need at least 3 words to correlate")
    if min(left.shape[1], right.shape[1]) == 0:
        raise ValueError("A and B must have at least one axis")
    correlation = _column_normalize(left).T @ _column_normalize(right)
    return _match_from_similarity(correlation)


def triangle_universal(
    match_ab: AxisMatch,
    match_ac: AxisMatch,
    match_bc: AxisMatch,
    threshold: float = 0.7,
) -> np.ndarray:
    """Axes of A that clear ``threshold`` on every side of the A-B-C triangle.

    ``match_ab`` and ``match_ac`` are Hungarian matches from A. ``match_bc``
    matches B to C. Axis ``a`` is universal when its matched |similarity| with
    B and with C are both at least ``threshold``, those two partners are the
    Hungarian pair in ``match_bc``, and that pair also clears ``threshold``.
    """

    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1")
    ab = _match_lookup(match_ab)
    ac = _match_lookup(match_ac)
    bc = _match_lookup(match_bc)
    if set(ab) != set(ac):
        raise ValueError("matches from A must cover the same axes")
    mask = np.zeros(max(ab) + 1 if ab else 0, dtype=bool)
    for axis, (partner_b, similarity_b) in ab.items():
        partner_c, similarity_c = ac[axis]
        if partner_b not in bc:
            continue
        partner_from_b, similarity_bc = bc[partner_b]
        mask[axis] = (
            similarity_b >= threshold
            and similarity_c >= threshold
            and similarity_bc >= threshold
            and partner_from_b == partner_c
        )
    return mask


def _match_from_similarity(similarity: np.ndarray) -> AxisMatch:
    signed = np.asarray(similarity, dtype=np.float64)
    if signed.ndim != 2 or min(signed.shape) == 0:
        raise ValueError("similarity must be a non-empty 2d matrix")
    absolute = np.abs(signed)
    np.clip(absolute, 0.0, 1.0, out=absolute)
    row_ind, col_ind = linear_sum_assignment(1.0 - absolute)
    matched = signed[row_ind, col_ind]
    signs = np.where(matched >= 0.0, 1.0, -1.0)
    abs_values = np.abs(matched)
    return AxisMatch(
        row_ind=row_ind,
        col_ind=col_ind,
        signs=signs,
        abs_cosines=abs_values,
        mean_abs_cosine=float(abs_values.mean()),
    )


def _match_lookup(match: AxisMatch) -> dict[int, tuple[int, float]]:
    return {
        int(row): (int(col), float(value))
        for row, col, value in zip(match.row_ind, match.col_ind, match.abs_cosines)
    }


def _column_normalize(matrix: np.ndarray) -> np.ndarray:
    centered = matrix - matrix.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(centered, axis=0, keepdims=True)
    if np.any(norms == 0.0):
        raise ValueError("a score column has zero variance")
    return centered / norms


def _unit(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm == 0.0:
        raise ValueError("direction has zero length")
    return vector / norm


def _row_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if np.any(norms == 0.0):
        raise ValueError("a component has zero length")
    return matrix / norms


def _abs_pearson_rows(projections: np.ndarray, target: np.ndarray) -> np.ndarray:
    """``projections`` is ``(m, n)``, ``target`` is ``(n,)``. Returns ``(m,)``."""

    centered_target = target - target.mean()
    target_norm = float(np.linalg.norm(centered_target))
    if target_norm == 0.0:
        return np.zeros(projections.shape[0], dtype=np.float64)
    centered = projections - projections.mean(axis=1, keepdims=True)
    row_norms = np.linalg.norm(centered, axis=1)
    dots = centered @ centered_target
    scores = np.zeros(projections.shape[0], dtype=np.float64)
    ok = row_norms > 0
    scores[ok] = np.abs(dots[ok] / (row_norms[ok] * target_norm))
    return scores


def _baseline(scores: np.ndarray) -> ScoreBaseline:
    std = float(scores.std(ddof=1)) if scores.shape[0] > 1 else 0.0
    return ScoreBaseline(scores=scores, mean=float(scores.mean()), std=std)


def benjamini_hochberg(p_values, alpha: float = 0.05) -> np.ndarray:
    """Boolean mask of p-values rejected by Benjamini-Hochberg at level ``alpha``."""

    p = np.asarray(p_values, dtype=np.float64)
    if p.ndim != 1 or p.shape[0] == 0:
        raise ValueError("p_values must be a non-empty 1d array")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    order = np.argsort(p)
    ranked = p[order]
    thresholds = alpha * (np.arange(1, p.shape[0] + 1) / p.shape[0])
    below = ranked <= thresholds
    rejected = np.zeros(p.shape[0], dtype=bool)
    if np.any(below):
        cutoff = ranked[np.max(np.flatnonzero(below))]
        rejected = p <= cutoff
    return rejected


def bonferroni_reject(p_values, alpha: float = 0.05) -> np.ndarray:
    """Boolean mask of p-values at or below ``alpha / n``."""

    p = np.asarray(p_values, dtype=np.float64)
    if p.ndim != 1 or p.shape[0] == 0:
        raise ValueError("p_values must be a non-empty 1d array")
    return p <= (alpha / p.shape[0])


def binary_auc(positive: np.ndarray, negative: np.ndarray) -> float:
    """AUC for one score per item. Higher scores are treated as the positive class.

    Ties count as half. Returns NaN when either class is empty.
    """

    pos = np.asarray(positive, dtype=np.float64).ravel()
    neg = np.asarray(negative, dtype=np.float64).ravel()
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    greater = np.sum(pos[:, None] > neg[None, :])
    equal = np.sum(pos[:, None] == neg[None, :])
    return float((greater + 0.5 * equal) / (pos.size * neg.size))


def pairwise_auc(positive: np.ndarray, negative: np.ndarray) -> np.ndarray:
    """AUC for many contrasts at once.

    ``positive`` and ``negative`` are ``(n_items, n_contrasts)``. Returns ``(n_contrasts,)``.
    """

    pos = np.asarray(positive, dtype=np.float64)
    neg = np.asarray(negative, dtype=np.float64)
    if pos.ndim != 2 or neg.ndim != 2 or pos.shape[1] != neg.shape[1]:
        raise ValueError("positive and negative must be (n_items, n_contrasts)")
    greater = np.sum(pos[:, None, :] > neg[None, :, :], axis=(0, 1))
    equal = np.sum(pos[:, None, :] == neg[None, :, :], axis=(0, 1))
    return (greater + 0.5 * equal) / (pos.shape[0] * neg.shape[0])


def median_stability(matched_abs_cosine: np.ndarray, threshold: float = 0.9) -> tuple[np.ndarray, np.ndarray]:
    """Stability of each axis from its matched absolute cosines against other seeds.

    ``matched_abs_cosine`` is ``(n_axes, n_other_seeds)``. An axis is stable when
    the median of those values is at least ``threshold``.
    """

    values = np.asarray(matched_abs_cosine, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] < 1:
        raise ValueError("matched_abs_cosine must be (n_axes, n_other_seeds)")
    median = np.median(values, axis=1)
    return median, median >= threshold


def max_abs_pearson_of_rotation(scores: np.ndarray, target: np.ndarray, rotation: np.ndarray) -> float:
    """Largest absolute Pearson correlation of ``target`` with any column of ``scores @ rotation``.

    ``rotation`` is ``(n_axes, n_axes)``. Columns are the rotated directions in score space.
    Pearson centering is included. This does not rebuild the rotated score matrix.
    """

    matrix = np.asarray(scores, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64)
    ortho = np.asarray(rotation, dtype=np.float64)
    if matrix.ndim != 2 or y.shape != (matrix.shape[0],) or ortho.shape != (matrix.shape[1], matrix.shape[1]):
        raise ValueError("scores (n, k), target (n,), rotation (k, k)")
    centered_scores = matrix - matrix.mean(axis=0)
    centered_y = y - y.mean()
    y_norm = float(np.linalg.norm(centered_y))
    if y_norm == 0.0:
        return float("nan")
    cross = centered_scores.T @ centered_y
    gram = centered_scores.T @ centered_scores
    numerator = np.abs(ortho.T @ cross)
    quad = np.einsum("aj,ab,bj->j", ortho, gram, ortho)
    denom = np.sqrt(np.maximum(quad, 0.0)) * y_norm
    return float(np.max(numerator / np.maximum(denom, 1e-12)))


def choose_component_count(records, min_stable_fraction: float = 0.8) -> tuple[int, str]:
    """Pick K* from a component-count sweep.

    ``records`` are dicts with ``k``, ``n_stable``, and ``fraction_stable``.
    The preferred rule is the largest ``k`` whose stable fraction is at least
    ``min_stable_fraction``. If none qualify, use the ``k`` with the most stable
    axes, and the largest such ``k`` when the counts tie.
    """

    rows = list(records)
    if not rows:
        raise ValueError("no component-count records")
    for row in rows:
        if row["k"] < 1 or row["n_stable"] < 0 or not 0.0 <= row["fraction_stable"] <= 1.0:
            raise ValueError(f"bad sweep record: {row}")
    eligible = [row for row in rows if row["fraction_stable"] + 1e-12 >= min_stable_fraction]
    if eligible:
        chosen = max(eligible, key=lambda row: row["k"])
        return int(chosen["k"]), "largest_k_with_fraction_at_least_0.8"
    chosen = max(rows, key=lambda row: (row["n_stable"], row["k"]))
    return int(chosen["k"]), "max_stable_count"


def nameable_by_fdr(p_random, p_shuffled, alpha: float = 0.05) -> np.ndarray:
    """Axes whose random-direction and shuffled-name p-values both pass BH-FDR.

    Each family of 300 tests is corrected on its own. An axis is nameable only
    when it survives both corrections.
    """

    return benjamini_hochberg(p_random, alpha) & benjamini_hochberg(p_shuffled, alpha)


def pearson_vector_vs_rows(vector: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Signed Pearson r of one vector against each row of ``rows``.

    ``vector`` is ``(n,)`` and ``rows`` is ``(m, n)``. Fewer than 3 columns,
    or a zero-variance row, yields NaN.
    """

    values = np.asarray(vector, dtype=np.float64)
    matrix = np.asarray(rows, dtype=np.float64)
    if values.ndim != 1 or matrix.ndim != 2 or matrix.shape[1] != values.shape[0]:
        raise ValueError("vector must be (n,) and rows (m, n)")
    if values.shape[0] < 3:
        return np.full(matrix.shape[0], np.nan)
    centered_values = values - values.mean()
    value_norm = float(np.linalg.norm(centered_values))
    centered_rows = matrix - matrix.mean(axis=1, keepdims=True)
    row_norms = np.linalg.norm(centered_rows, axis=1)
    dots = centered_rows @ centered_values
    out = np.full(matrix.shape[0], np.nan)
    ok = (value_norm > 0) & (row_norms > 0)
    out[ok] = dots[ok] / (row_norms[ok] * value_norm)
    return out


def correlations_with_masks(
    label_features: np.ndarray,
    axis_scores: np.ndarray,
    keep: np.ndarray,
) -> np.ndarray:
    """Pearson r of each label row with each axis row, on that label's kept columns.

    ``label_features`` and ``axis_scores`` are ``(n_labels, n_words)`` and
    ``(n_axes, n_words)``. ``keep`` is boolean ``(n_labels, n_words)``: False
    marks label words that must not count as held-out evidence.
    """

    labels = np.asarray(label_features, dtype=np.float64)
    axes = np.asarray(axis_scores, dtype=np.float64)
    mask = np.asarray(keep, dtype=bool)
    if labels.ndim != 2 or axes.ndim != 2 or mask.shape != labels.shape:
        raise ValueError("labels, axes, and keep must be 2d and keep must match labels")
    if labels.shape[1] != axes.shape[1]:
        raise ValueError("labels and axes must have the same number of words")
    out = np.empty((labels.shape[0], axes.shape[0]), dtype=np.float64)
    for index in range(labels.shape[0]):
        columns = mask[index]
        out[index] = pearson_vector_vs_rows(labels[index, columns], axes[:, columns])
    return out


def shuffle_name_p_values(corr: np.ndarray) -> np.ndarray:
    """Exact p-values for matching each name to its own axis.

    For name ``i``, the null values are its correlations with the other axes
    (name ``i`` scored on axis ``j``). ``p = (1 + count of those nulls that
    are at least the matched correlation) / n_axes``. A name that beats every
    other axis has p = 1/n_axes. That floor is 1/300 for this pilot, which is
    above a Bonferroni threshold of 0.05/300, so the shuffled-name control is
    reported with Benjamini-Hochberg FDR. A NaN match gets p = 1.
    """

    matrix = np.asarray(corr, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("corr must be square")
    n_axes = matrix.shape[0]
    observed = np.diag(matrix)
    p_values = np.ones(n_axes, dtype=np.float64)
    for index in range(n_axes):
        if not np.isfinite(observed[index]):
            continue
        others = np.concatenate([matrix[index, :index], matrix[index, index + 1 :]])
        p_values[index] = (1 + np.count_nonzero(others >= observed[index])) / n_axes
    return p_values


def random_direction_p_values(
    X: np.ndarray,
    label_cosine: np.ndarray,
    keep: np.ndarray,
    observed: np.ndarray,
    n_random: int,
    rng: np.random.Generator,
    batch: int = 500,
) -> np.ndarray:
    """Compare each observed correlation to projections on random unit directions.

    ``X`` is ``(n_words, dim)`` in the same centered space as the axes.
    ``label_cosine`` is ``(n_labels, n_words)``. ``keep`` drops label words.
    ``observed`` is the matched-axis correlation for each label.
    """

    matrix = np.asarray(X, dtype=np.float64)
    cosine = np.asarray(label_cosine, dtype=np.float64)
    mask = np.asarray(keep, dtype=bool)
    matched = np.asarray(observed, dtype=np.float64)
    if matrix.ndim != 2 or cosine.ndim != 2 or mask.shape != cosine.shape:
        raise ValueError("X, label_cosine, and keep have inconsistent shapes")
    if cosine.shape[1] != matrix.shape[0] or matched.shape != (cosine.shape[0],):
        raise ValueError("observed must have one value per label")
    if n_random < 1 or batch < 1:
        raise ValueError("n_random and batch must be positive")
    n_labels = cosine.shape[0]
    counts = np.zeros(n_labels, dtype=np.int64)
    finite = np.isfinite(matched)
    drawn = 0
    while drawn < n_random:
        width = min(batch, n_random - drawn)
        directions = rng.normal(size=(width, matrix.shape[1]))
        norms = np.linalg.norm(directions, axis=1, keepdims=True)
        directions /= np.maximum(norms, 1e-12)
        projections = matrix @ directions.T
        for index in range(n_labels):
            if not finite[index]:
                continue
            columns = mask[index]
            null = pearson_vector_vs_rows(cosine[index, columns], projections[columns].T)
            counts[index] += np.count_nonzero(np.nan_to_num(null, nan=-np.inf) >= matched[index])
        drawn += width
    p_values = np.ones(n_labels, dtype=np.float64)
    p_values[finite] = (1 + counts[finite]) / (n_random + 1)
    return p_values


def projection_ranks(label_on_axes: np.ndarray) -> np.ndarray:
    """1-based rank of each label's own axis. Rank 1 is the highest signed projection.

    ``label_on_axes[i, j]`` is the signed projection of label i onto axis j.
    Ties are broken toward the smaller axis index.
    """

    scores = np.asarray(label_on_axes, dtype=np.float64)
    if scores.ndim != 2 or scores.shape[0] != scores.shape[1]:
        raise ValueError("label_on_axes must be square")
    n_axes = scores.shape[0]
    ranks = np.empty(n_axes, dtype=np.int64)
    for index in range(n_axes):
        order = np.lexsort((np.arange(n_axes), -scores[index]))
        ranks[index] = int(np.flatnonzero(order == index)[0]) + 1
    return ranks


def topk_hit_rate(ranks: np.ndarray, k: int) -> float:
    """Fraction of ranks that are ``k`` or better."""

    if k < 1:
        raise ValueError("k must be positive")
    values = np.asarray(ranks)
    if values.size == 0:
        raise ValueError("no ranks")
    return float(np.mean(values <= k))


def label_intrusion_accuracy(
    axis_scores: np.ndarray,
    label_cosine: np.ndarray,
    eligible: np.ndarray,
    rng: np.random.Generator,
    n_true: int = 4,
    intruder_pool: int = 50,
    n_repeats: int = 5,
) -> dict[str, float | int | np.ndarray]:
    """Guess the intruder as the set member least similar to the label.

    For each axis, the set is ``n_true`` highest-scoring eligible words plus
    one word from the lowest ``intruder_pool``. The guess uses cosine to the
    label, not the axis score. Chance is ``1 / (n_true + 1)``. Axes without
    enough eligible words are skipped.
    """

    scores = np.asarray(axis_scores, dtype=np.float64)
    cosine = np.asarray(label_cosine, dtype=np.float64)
    allowed = np.asarray(eligible, dtype=bool)
    if scores.ndim != 2 or cosine.shape != (scores.shape[1], scores.shape[0]):
        raise ValueError("axis_scores is (n_words, n_axes) and label_cosine is (n_axes, n_words)")
    if allowed.shape != cosine.shape:
        raise ValueError("eligible must match label_cosine")
    if n_true < 1 or intruder_pool < 1 or n_repeats < 1:
        raise ValueError("n_true, intruder_pool, and n_repeats must be positive")
    n_words, n_axes = scores.shape
    hits = []
    per_axis = np.full(n_axes, np.nan)
    for axis in range(n_axes):
        candidates = np.flatnonzero(allowed[axis])
        if candidates.shape[0] < n_true + intruder_pool:
            continue
        column = scores[candidates, axis]
        order = np.argsort(column, kind="mergesort")
        top = order[-n_true:]
        bottom = order[:intruder_pool]
        axis_hits = []
        for _ in range(n_repeats):
            intruder = int(rng.choice(bottom))
            members = np.concatenate([top, np.array([intruder])])
            member_cosine = cosine[axis, candidates[members]]
            guess = int(np.argmin(member_cosine))
            axis_hits.append(guess == n_true)
        per_axis[axis] = float(np.mean(axis_hits))
        hits.extend(axis_hits)
    if not hits:
        raise ValueError("no axis had enough eligible words for an intrusion item")
    return {
        "accuracy": float(np.mean(hits)),
        "n_items": len(hits),
        "n_axes": int(np.sum(np.isfinite(per_axis))),
        "chance": 1.0 / (n_true + 1),
        "per_axis": per_axis,
    }
