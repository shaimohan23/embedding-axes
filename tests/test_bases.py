"""Synthetic tests for rotations and basis wrappers."""

import py_compile
from pathlib import Path

import numpy as np

from embaxes.bases import (
    fit_ica,
    fit_sparse_dictionary,
    orient_by_positive_skew,
    orthogonal_align,
    pca_varimax,
    varimax,
    varimax_criterion,
)
from embaxes.validate import match_components


def test_scripts_parse():
    root = Path(__file__).resolve().parents[1] / "scripts"
    for name in (
        "01_glove_ica_topwords.py",
        "02_fit_filtered_bases.py",
        "03_score_names.py",
        "04_round2.py",
        "05_k_sweep.py",
        "06_kstar_score.py",
        "07_k50_naming_words.py",
        "08_k50_score.py",
        "09_cross_model.py",
        "10_alignment.py",
        "11_robustness.py",
        "llm_name_batch.py",
    ):
        py_compile.compile(str(root / name), doraise=True)


def test_orthogonal_align_recovers_a_rotation():
    rng = np.random.default_rng(0)
    source = rng.normal(size=(30, 6))
    rotation, _ = np.linalg.qr(rng.normal(size=(6, 6)))
    target = source @ rotation
    recovered = orthogonal_align(source, target)
    assert np.allclose(source @ recovered, target, atol=1e-8)
    assert np.allclose(recovered.T @ recovered, np.eye(6), atol=1e-8)


def test_positive_skew_flips_a_long_left_tail():
    scores = np.zeros((30, 2))
    scores[:, 0] = 1.0
    scores[-1, 0] = -20.0
    scores[:, 1] = 1.0
    scores[-1, 1] = 20.0
    oriented, signs, skewness = orient_by_positive_skew(scores)
    assert skewness[0] < 0
    assert skewness[1] > 0
    assert signs.tolist() == [-1.0, 1.0]
    assert oriented[-1, 0] == 20.0
    assert oriented[-1, 1] == 20.0


def test_varimax_recovers_rotated_sparse_loadings():
    rng = np.random.default_rng(0)
    n_variables, n_factors = 40, 4
    block = n_variables // n_factors
    sparse = np.zeros((n_variables, n_factors))
    for factor in range(n_factors):
        sparse[factor * block : (factor + 1) * block, factor] = rng.uniform(1.0, 2.0, size=block)
    orthogonal, _ = np.linalg.qr(rng.normal(size=(n_factors, n_factors)))
    scrambled = sparse @ orthogonal

    recovered, rotation = varimax(scrambled, max_iter=200)
    assert rotation.shape == (n_factors, n_factors)
    assert np.allclose(rotation.T @ rotation, np.eye(n_factors), atol=1e-6)
    assert varimax_criterion(recovered) >= varimax_criterion(scrambled) - 1e-6

    match = match_components(sparse.T, recovered.T)
    assert match.mean_abs_cosine > 0.99


def test_varimax_single_factor_is_unchanged():
    loadings = np.array([[1.0], [2.0], [0.0], [-1.0]])
    rotated, rotation = varimax(loadings)
    assert np.allclose(rotated, loadings)
    assert np.allclose(rotation, [[1.0]])


def test_pca_varimax_shapes_and_orthogonal_rotation():
    rng = np.random.default_rng(0)
    matrix = rng.normal(size=(40, 8))
    components, scores, rotation, _model = pca_varimax(matrix, n_components=3, random_state=0)
    assert components.shape == (3, 8)
    assert scores.shape == (40, 3)
    assert rotation.shape == (3, 3)
    assert np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)


def test_fit_ica_shapes():
    rng = np.random.default_rng(0)
    sources = rng.laplace(size=(300, 3))
    mixing = rng.normal(size=(3, 5))
    observed = sources @ mixing
    fitted, model = fit_ica(observed, n_components=3, random_state=0, max_iter=200)
    assert fitted.shape == (300, 3)
    assert model.components_.shape[0] == 3


def test_sparse_dictionary_shapes():
    rng = np.random.default_rng(0)
    matrix = rng.normal(size=(60, 5))
    components, codes, _model = fit_sparse_dictionary(
        matrix, n_components=3, random_state=0, max_iter=3
    )
    assert components.shape == (3, 5)
    assert codes.shape == (60, 3)
