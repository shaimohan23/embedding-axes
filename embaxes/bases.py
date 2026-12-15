"""Bases for a matrix of word vectors.

``X`` is always ``(n_words, dim)``: one row per word, in the original embedding
coordinates. Fitted directions are rows of a ``(n_components, dim)`` matrix,
also in those coordinates, unless a docstring says otherwise.

FastICA, inside scikit-learn, centers the rows and whitens them. These helpers
do not L2-normalize words first. That choice is deliberate and easy to change;
it is not a claim that raw vectors are the right preprocessing.

Component order and sign are arbitrary for ICA and for varimax. Compare two
fits with ``embaxes.validate.match_components``, which ignores both.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import orthogonal_procrustes
from scipy.stats import skew
from sklearn.decomposition import PCA, FastICA, MiniBatchDictionaryLearning


def fit_pca(X: np.ndarray, n_components: int, random_state: int = 0):
    """PCA of the word matrix.

    Returns ``(components, scores, model)``.

    - ``components`` has shape ``(n_components, dim)``. Row ``j`` is a principal
      axis in embedding space.
    - ``scores`` has shape ``(n_words, n_components)``.
    """

    matrix = np.asarray(X, dtype=np.float64)
    n_words, dim = matrix.shape
    if n_components < 1 or n_components > min(n_words, dim):
        raise ValueError(f"n_components must be in 1..{min(n_words, dim)}, got {n_components}")
    solver = "full" if n_components == min(n_words, dim) else "randomized"
    model = PCA(n_components=n_components, svd_solver=solver, random_state=random_state)
    scores = model.fit_transform(matrix)
    return model.components_.copy(), scores, model


def varimax(loadings: np.ndarray, gamma: float = 1.0, max_iter: int = 500, tol: float = 1e-6):
    """Orthogonal varimax rotation (Kaiser 1958).

    ``loadings`` has shape ``(n_variables, n_factors)``. Returns
    ``(rotated_loadings, rotation)`` with ``rotated = loadings @ rotation`` and
    ``rotation`` orthogonal. ``gamma=1`` is varimax; ``gamma=0`` is quartimax.

    The iteration is the usual orthogonal Procrustes update on the cubic term.
    Signs of the rotated factors are arbitrary.
    """

    loadings = np.asarray(loadings, dtype=np.float64)
    if loadings.ndim != 2:
        raise ValueError("loadings must have shape (n_variables, n_factors)")
    n_variables, n_factors = loadings.shape
    if n_variables < 1 or n_factors < 1:
        raise ValueError("loadings must be non-empty")
    if n_factors > n_variables:
        raise ValueError(
            "expected loadings shaped (n_variables, n_factors) with "
            f"n_factors <= n_variables; got {loadings.shape}"
        )
    if n_factors == 1:
        return loadings.copy(), np.ones((1, 1))

    rotation = np.eye(n_factors)
    previous = 0.0
    for _ in range(max_iter):
        rotated = loadings @ rotation
        column_mass = np.sum(rotated**2, axis=0)
        cubic = rotated**3 - (gamma / n_variables) * rotated * column_mass
        left, singular_values, right = np.linalg.svd(loadings.T @ cubic, full_matrices=False)
        rotation = left @ right
        current = float(np.sum(singular_values))
        if previous != 0.0 and current / previous < 1.0 + tol:
            break
        previous = current
    return loadings @ rotation, rotation


def varimax_criterion(loadings: np.ndarray, gamma: float = 1.0) -> float:
    """Kaiser varimax criterion of a ``(n_variables, n_factors)`` loading matrix."""

    loadings = np.asarray(loadings, dtype=np.float64)
    n_variables = loadings.shape[0]
    squared = loadings**2
    per_factor = np.sum(squared**2, axis=0) - (gamma / n_variables) * np.sum(squared, axis=0) ** 2
    return float(np.sum(per_factor) / n_variables)


def pca_varimax(
    X: np.ndarray,
    n_components: int,
    random_state: int = 0,
    gamma: float = 1.0,
    max_iter: int = 500,
    tol: float = 1e-6,
):
    """PCA followed by varimax, with both pieces returned in embedding space.

    Returns ``(components, scores, rotation, model)``.

    - ``components`` has shape ``(n_components, dim)``
    - ``scores`` has shape ``(n_words, n_components)`` and equals the centered
      word matrix times ``components.T``
    - ``rotation`` is the orthogonal matrix applied to the PCA loadings

    Varimax does not order axes by variance.
    """

    components, scores, model = fit_pca(X, n_components, random_state=random_state)
    rotated_loadings, rotation = varimax(
        components.T, gamma=gamma, max_iter=max_iter, tol=tol
    )
    rotated_components = rotated_loadings.T
    rotated_scores = scores @ rotation
    return rotated_components, rotated_scores, rotation, model


def fit_ica(
    X: np.ndarray,
    n_components: int,
    random_state: int = 0,
    max_iter: int = 200,
    tol: float = 1e-4,
):
    """FastICA (sklearn), logcosh, parallel updates, unit-variance whitening.

    Returns ``(sources, model)``. ``sources`` has shape ``(n_words, n_components)``
    and is the matrix to rank words on. High and low ends of a column are the two
    poles. The sign and the column order depend on ``random_state``.

    sklearn raises ``ConvergenceWarning`` and still returns a fit when it hits
    ``max_iter``. Callers that need a converged flag should catch that warning.
    ``model.n_iter_`` is the number of iterations that ran.
    """

    matrix = np.asarray(X, dtype=np.float64)
    n_words, dim = matrix.shape
    if n_components < 1 or n_components > min(n_words, dim):
        raise ValueError(f"n_components must be in 1..{min(n_words, dim)}, got {n_components}")
    model = FastICA(
        n_components=n_components,
        algorithm="parallel",
        whiten="unit-variance",
        fun="logcosh",
        max_iter=max_iter,
        tol=tol,
        random_state=random_state,
    )
    sources = model.fit_transform(matrix)
    return sources, model


def fit_sparse_dictionary(
    X: np.ndarray,
    n_components: int,
    alpha: float = 1.0,
    random_state: int = 0,
    max_iter: int = 100,
    batch_size: int = 256,
):
    """Sparse dictionary learning (sklearn ``MiniBatchDictionaryLearning``).

    Returns ``(components, codes, model)``.

    - ``components`` has shape ``(n_components, dim)`` (the dictionary atoms)
    - ``codes`` has shape ``(n_words, n_components)`` and is sparse
    - reconstruction is approximately ``codes @ components``

    ``alpha`` is the L1 penalty on the codes. ``max_iter`` is the number of
    passes over the data. For a matched comparison with ICA, start with
    ``n_components`` equal to the embedding dimension; an overcomplete dictionary
    is a separate setting.
    """

    matrix = np.asarray(X, dtype=np.float64)
    n_words, dim = matrix.shape
    if n_components < 1 or n_components > n_words:
        raise ValueError(f"n_components must be in 1..{n_words}, got {n_components}")
    model = MiniBatchDictionaryLearning(
        n_components=n_components,
        alpha=alpha,
        max_iter=max_iter,
        batch_size=min(batch_size, n_words),
        random_state=random_state,
        transform_algorithm="omp",
        fit_algorithm="lars",
    )
    codes = model.fit_transform(matrix)
    return model.components_.copy(), codes, model


def orient_by_positive_skew(scores: np.ndarray, sample_idx: np.ndarray | None = None):
    """Flip each column so its heavy tail is the positive one.

    Skew is estimated on ``sample_idx`` when that is given, and the sign is
    applied to every row. Negative skew means the long tail points down, so
    that column is multiplied by -1. A column whose skew is undefined is left
    alone. Returns ``(oriented_scores, signs, skewness)``.
    """

    matrix = np.asarray(scores, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError("scores must have shape (n_rows, n_axes)")
    sample = matrix if sample_idx is None else matrix[np.asarray(sample_idx)]
    if sample.shape[0] < 3:
        raise ValueError("need at least 3 rows to estimate skew")
    skewness = np.asarray(skew(sample, axis=0, bias=False), dtype=np.float64)
    signs = np.ones(matrix.shape[1], dtype=np.float64)
    signs[np.isfinite(skewness) & (skewness < 0)] = -1.0
    return matrix * signs, signs, skewness


def orthogonal_align(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Orthogonal matrix ``R`` with ``source @ R`` as close as possible to ``target``.

    Both arrays are ``(n_words, dim)``. Rows are corresponding words. ``R`` may
    have determinant -1; scipy's Procrustes solution allows a reflection.
    The two matrices must already be translated the way the caller wants.
    """

    left = np.asarray(source, dtype=np.float64)
    right = np.asarray(target, dtype=np.float64)
    if left.ndim != 2 or left.shape != right.shape:
        raise ValueError("source and target must have the same shape (n_words, dim)")
    if left.shape[0] < left.shape[1]:
        raise ValueError("need at least as many words as dimensions")
    rotation, _scale = orthogonal_procrustes(left, right)
    return np.asarray(rotation, dtype=np.float64)
