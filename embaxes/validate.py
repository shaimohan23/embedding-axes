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
    left_unit = _row_normalize(left)
    right_unit = _row_normalize(right)
    cosine = left_unit @ right_unit.T
    absolute = np.abs(cosine)
    np.clip(absolute, 0.0, 1.0, out=absolute)
    row_ind, col_ind = linear_sum_assignment(1.0 - absolute)
    matched_cosine = cosine[row_ind, col_ind]
    signs = np.where(matched_cosine >= 0.0, 1.0, -1.0)
    abs_cosines = np.abs(matched_cosine)
    return AxisMatch(
        row_ind=row_ind,
        col_ind=col_ind,
        signs=signs,
        abs_cosines=abs_cosines,
        mean_abs_cosine=float(abs_cosines.mean()),
    )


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
