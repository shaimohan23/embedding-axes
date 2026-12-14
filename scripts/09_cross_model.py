#!/usr/bin/env python3
"""K=50 stability on GloVe, word2vec, and fastText, and the cross-model match.

The universal threshold is 0.7 on every side of the model triangle. This script
does not name axes. If the K=50 score file exists, it compares universal and
non-universal axes on the committed nameable flags.
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from itertools import combinations
from pathlib import Path

import joblib
import numpy as np
from scipy.stats import fisher_exact
from sklearn.exceptions import ConvergenceWarning

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from embaxes.bases import fit_ica, orient_by_positive_skew
from embaxes.data import (
    ensure_fasttext_wiki_news,
    load_selected_text_embeddings,
    load_selected_word2vec_binary,
)
from embaxes.validate import match_components, match_score_axes, median_stability, triangle_universal

K = 50
SEEDS = (0, 1, 2, 3, 4)
UNIVERSAL_R = 0.7
N_ROTATIONS = 50


def main() -> int:
    bundle, words, naming_idx, scoring_idx, centered = _glove()
    shared, report = _shared_vocab(words, naming_idx, scoring_idx)
    print(
        f"shared {report['n_shared']} naming {report['n_shared_naming']} scoring {report['n_shared_scoring']}",
        flush=True,
    )
    glove_scores = _part_a_scores(centered, naming_idx, shared["naming_positions"])
    matrices = {
        "word2vec": _center_naming(shared["word2vec"], report["n_shared_naming"]),
        "fasttext": _center_naming(shared["fasttext"], report["n_shared_naming"]),
        "glove_refit": _center_naming(shared["glove"], report["n_shared_naming"]),
    }
    cache = ROOT / "results" / "round4"
    cache.mkdir(parents=True, exist_ok=True)
    stability = {}
    seed0_scores = {"glove_part_a": glove_scores}
    for model, naming in matrices.items():
        print(f"fit {model}", flush=True)
        components = [_fit_cached(naming, seed, cache, model) for seed in SEEDS]
        stability[model] = _stability(components)
        seed0 = joblib.load(cache / f"{model}_k50_seed0.joblib")
        scores, _signs, _skew = orient_by_positive_skew(seed0.transform(naming))
        seed0_scores[model] = scores
        print(
            f"  stable@0.9 {stability[model]['n_stable_0.9']}/{K} "
            f"median |cos| {stability[model]['median_matched_abs_cos']:.3f}",
            flush=True,
        )
    pairs = _match_pairs(seed0_scores)
    universal = triangle_universal(
        pairs["glove_word2vec"]["match"],
        pairs["glove_fasttext"]["match"],
        pairs["word2vec_fasttext"]["match"],
        UNIVERSAL_R,
    )
    refit_pairs = _match_refit(seed0_scores)
    refit_universal = triangle_universal(
        refit_pairs["glove_word2vec"]["match"],
        refit_pairs["glove_fasttext"]["match"],
        refit_pairs["word2vec_fasttext"]["match"],
        UNIVERSAL_R,
    )
    baseline = _rotation_baseline(seed0_scores, pairs["word2vec_fasttext"]["match"])
    names = _load_names()
    comparison = _comparison(universal, names)
    payload = {
        "k": K,
        "universal_abs_r": UNIVERSAL_R,
        "vocab": report,
        "stability": stability,
        "glove_part_a_stability_on_full_naming_half": _part_a_stability(),
        "pairs": {name: {key: value for key, value in pair.items() if key != "match"} for name, pair in pairs.items()},
        "n_universal": int(universal.sum()),
        "universal": universal.astype(bool).tolist(),
        "refit_pairs": {
            name: {key: value for key, value in pair.items() if key != "match"} for name, pair in refit_pairs.items()
        },
        "n_universal_on_glove_refit": int(refit_universal.sum()),
        "refit_universal_axes": [int(i) for i in np.flatnonzero(refit_universal)],
        "rotation_baseline": baseline,
        "nameable_comparison": comparison,
        "axes": _axis_rows(universal, pairs, names),
    }
    out = ROOT / "data" / "results" / "cross_model.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"universal {int(universal.sum())}/{K} wrote {out}", flush=True)
    return 0


def _glove():
    pilot = ROOT / "results" / "pilot"
    bundle = np.load(pilot / "fit.npz")
    words = json.loads((pilot / "words.json").read_text(encoding="utf-8"))
    centered = bundle["vectors"].astype(np.float64) - bundle["mean"].astype(np.float64)
    return (
        bundle,
        words,
        bundle["naming_idx"].astype(np.int64),
        bundle["scoring_idx"].astype(np.int64),
        centered,
    )


def _shared_vocab(words, naming_idx, scoring_idx):
    cache = ROOT / "results" / "round4"
    cache.mkdir(parents=True, exist_ok=True)
    matrix_path = cache / "shared.npz"
    meta_path = cache / "shared.json"
    if matrix_path.is_file() and meta_path.is_file():
        saved = np.load(matrix_path)
        print("load cached shared vocabulary", flush=True)
        return {
            "naming_positions": saved["naming_positions"],
            "word2vec": saved["word2vec"],
            "fasttext": saved["fasttext"],
            "glove": saved["glove"],
        }, json.loads(meta_path.read_text(encoding="utf-8"))
    wanted = set(words)
    gz_path = ROOT / "data" / "word2vec-google-news-300.gz"
    if not gz_path.is_file():
        raise SystemExit(f"missing {gz_path}")
    print("scan word2vec", flush=True)
    word2vec, word2vec_stats = load_selected_word2vec_binary(gz_path, wanted)
    vec_path = ensure_fasttext_wiki_news(ROOT / "data")
    print("scan fastText", flush=True)
    fasttext = load_selected_text_embeddings(vec_path, wanted, expected_dim=300)
    present = set(word2vec.words) & set(fasttext.words)
    naming_positions = [i for i, row in enumerate(naming_idx) if words[int(row)] in present]
    scoring_positions = [i for i, row in enumerate(scoring_idx) if words[int(row)] in present]
    shared_naming = [words[int(naming_idx[i])] for i in naming_positions]
    shared_scoring = [words[int(scoring_idx[i])] for i in scoring_positions]
    order = shared_naming + shared_scoring
    report = {
        "n_glove": len(words),
        "n_shared": len(order),
        "n_shared_naming": len(shared_naming),
        "n_shared_scoring": len(shared_scoring),
        "word2vec": word2vec_stats,
        "fasttext_n_exact": len(fasttext.words),
        "fasttext_n_missing_from_glove_vocab": len(wanted) - len(fasttext.words),
        "centering": "each model is centered on all shared words, then ICA is fit on the shared naming half",
        "match": "Pearson |r| of oriented naming-half scores, Hungarian, triangle |r| >= 0.7",
    }
    payload = {
        "naming_positions": np.asarray(naming_positions, dtype=np.int64),
        "word2vec": _align(word2vec.words, word2vec.vectors, order),
        "fasttext": _align(fasttext.words, fasttext.vectors, order),
        "glove": _align(words, None, order),
    }
    np.savez(matrix_path, **payload)
    meta_path.write_text(json.dumps(report) + "\n", encoding="utf-8")
    return payload, report


def _align(vocab, vectors, order):
    index = {word: i for i, word in enumerate(vocab)}
    rows = np.fromiter((index[word] for word in order), dtype=np.int64, count=len(order))
    if vectors is None:
        bundle = np.load(ROOT / "results" / "pilot" / "fit.npz")
        matrix = np.asarray(bundle["vectors"])
        return matrix[rows].astype(np.float64) - np.asarray(bundle["mean"], dtype=np.float64)
    return np.asarray(vectors)[rows].astype(np.float64)


def _center_naming(matrix, n_naming):
    centered = matrix - matrix.mean(axis=0)
    return centered[:n_naming]


def _part_a_scores(centered, naming_idx, naming_positions):
    model = joblib.load(ROOT / "results" / "round3" / "ica_k50_seed0.joblib")
    sources = model.transform(centered[naming_idx])
    oriented, _signs, _skew = orient_by_positive_skew(sources)
    return oriented[naming_positions]


def _fit_cached(naming, seed, cache, model_name):
    path = cache / f"{model_name}_k50_seed{seed}.npy"
    if path.is_file() and (seed != 0 or (cache / f"{model_name}_k50_seed0.joblib").is_file()):
        print(f"  load {model_name} seed {seed}", flush=True)
        return np.load(path)
    started = time.perf_counter()
    cap = 500
    while True:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            _scores, model = fit_ica(naming, n_components=K, random_state=seed, max_iter=cap, tol=1e-4)
        converged = not any(issubclass(item.category, ConvergenceWarning) for item in caught)
        if converged or cap >= 2000:
            break
        cap = min(cap * 2, 2000)
    components = np.asarray(model.components_, dtype=np.float64)
    np.save(path, components.astype(np.float32))
    if seed == 0:
        joblib.dump(model, cache / f"{model_name}_k50_seed0.joblib")
    meta = {
        "converged": converged,
        "n_iter": int(getattr(model, "n_iter_", -1)),
        "max_iter": cap,
        "seconds": round(time.perf_counter() - started, 3),
    }
    (cache / f"{model_name}_k50_seed{seed}.json").write_text(json.dumps(meta) + "\n", encoding="utf-8")
    print(f"  fit {model_name} seed {seed} {meta['seconds']:.1f}s converged={converged}", flush=True)
    return components


def _stability(components) -> dict:
    ref = components[0]
    against = []
    for other in components[1:]:
        match = match_components(ref, other)
        aligned = np.empty(ref.shape[0])
        aligned[match.row_ind] = match.abs_cosines
        against.append(aligned)
    matched = np.stack(against, axis=1)
    median, stable09 = median_stability(matched, 0.9)
    _, stable08 = median_stability(matched, 0.8)
    pair_values = [
        match_components(components[left], components[right]).abs_cosines
        for left, right in combinations(range(len(components)), 2)
    ]
    all_pairs = np.concatenate(pair_values)
    return {
        "median_matched_abs_cos": float(np.median(all_pairs)),
        "mean_matched_abs_cos": float(all_pairs.mean()),
        "n_stable_0.9": int(stable09.sum()),
        "fraction_stable_0.9": float(stable09.mean()),
        "n_stable_0.8": int(stable08.sum()),
        "fraction_stable_0.8": float(stable08.mean()),
        "median_vs_other_seeds": [float(value) for value in median],
    }


def _match_pairs(scores):
    return {
        "glove_word2vec": _pair(scores["glove_part_a"], scores["word2vec"]),
        "glove_fasttext": _pair(scores["glove_part_a"], scores["fasttext"]),
        "word2vec_fasttext": _pair(scores["word2vec"], scores["fasttext"]),
    }


def _match_refit(scores):
    return {
        "glove_word2vec": _pair(scores["glove_refit"], scores["word2vec"]),
        "glove_fasttext": _pair(scores["glove_refit"], scores["fasttext"]),
        "word2vec_fasttext": _pair(scores["word2vec"], scores["fasttext"]),
    }


def _pair(left, right):
    match = match_score_axes(left, right)
    return {
        "match": match,
        "median_abs_r": float(np.median(match.abs_cosines)),
        "mean_abs_r": float(match.abs_cosines.mean()),
        "n_abs_r_at_least_0.7": int(np.sum(match.abs_cosines >= UNIVERSAL_R)),
        "matched_abs_r": [float(value) for value in match.abs_cosines],
        "row_ind": [int(value) for value in match.row_ind],
        "col_ind": [int(value) for value in match.col_ind],
    }


def _rotation_baseline(scores, word2vec_fasttext) -> dict:
    glove = scores["glove_part_a"]
    false_counts = []
    glove_word2vec = []
    glove_fasttext = []
    rng = np.random.default_rng(9)
    for _ in range(N_ROTATIONS):
        rotation, _ = np.linalg.qr(rng.normal(size=(K, K)))
        rotated = glove @ rotation
        to_word2vec = match_score_axes(rotated, scores["word2vec"])
        to_fasttext = match_score_axes(rotated, scores["fasttext"])
        mask = triangle_universal(to_word2vec, to_fasttext, word2vec_fasttext, UNIVERSAL_R)
        false_counts.append(int(mask.sum()))
        glove_word2vec.append(float(np.median(to_word2vec.abs_cosines)))
        glove_fasttext.append(float(np.median(to_fasttext.abs_cosines)))
    word2vec_only = []
    rng = np.random.default_rng(10)
    for _ in range(N_ROTATIONS):
        rotation, _ = np.linalg.qr(rng.normal(size=(K, K)))
        match = match_score_axes(scores["word2vec"] @ rotation, scores["fasttext"])
        word2vec_only.append(float(np.median(match.abs_cosines)))
    return {
        "n_rotations": N_ROTATIONS,
        "glove_rotation_seed": 9,
        "word2vec_rotation_seed": 10,
        "mean_n_universal": float(np.mean(false_counts)),
        "max_n_universal": int(np.max(false_counts)),
        "mean_median_abs_r_glove_word2vec": float(np.mean(glove_word2vec)),
        "mean_median_abs_r_glove_fasttext": float(np.mean(glove_fasttext)),
        "mean_median_abs_r_rotated_word2vec_fasttext": float(np.mean(word2vec_only)),
    }


def _part_a_stability() -> dict:
    sweep = json.loads((ROOT / "data" / "results" / "k_sweep.json").read_text(encoding="utf-8"))
    row = next(item for item in sweep["rows"] if item["k"] == K)
    return {
        "note": "Round-3 fit on the full naming half, not the cross-model intersection",
        "median_matched_abs_cos": row["ica"]["median_matched_abs_cos"],
        "n_stable_0.9": row["ica"]["n_stable_0.9"],
        "fraction_stable_0.9": row["ica"]["fraction_stable_0.9"],
        "n_stable_0.8": row["ica"]["n_stable_0.8"],
        "fraction_stable_0.8": row["ica"]["fraction_stable_0.8"],
    }


def _load_names():
    path = ROOT / "docs" / "k50_names.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _comparison(universal, names):
    scores_path = ROOT / "data" / "results" / "k50_scores.json"
    if names is None or not scores_path.is_file():
        return {"status": "names or scores not committed yet"}
    scores = json.loads(scores_path.read_text(encoding="utf-8"))
    by_index = {int(row["index"]): row for row in scores["axes"]}
    named = np.array([by_index[i]["named"] for i in range(K)])
    passing = np.array([by_index[i]["description_fdr"] for i in range(K)])
    triple = np.array([by_index[i]["named_stable_description"] for i in range(K)])
    return {
        "status": "compared",
        "universal_vs_named": _rates(universal, named),
        "universal_vs_description_fdr": _rates(universal, passing),
        "triple_counts": _counts(universal, triple),
        "fisher_named": _fisher(universal, named),
        "fisher_description_fdr": _fisher(universal, passing),
    }


def _rates(universal, flag):
    return {"universal": _counts(universal, flag), "not_universal": _counts(~universal, flag)}


def _counts(group, flag):
    group = np.asarray(group, dtype=bool)
    flag = np.asarray(flag, dtype=bool)
    n = int(group.sum())
    hits = int(np.sum(group & flag))
    return {"n": n, "n_flag": hits, "fraction": None if n == 0 else hits / n}


def _fisher(universal, flag):
    universal = np.asarray(universal, dtype=bool)
    flag = np.asarray(flag, dtype=bool)
    table = [
        [int(np.sum(universal & flag)), int(np.sum(universal & ~flag))],
        [int(np.sum(~universal & flag)), int(np.sum(~universal & ~flag))],
    ]
    odds, p_value = fisher_exact(table, alternative="two-sided")
    return {"table_flag_then_not": table, "odds_ratio": float(odds), "p_value": float(p_value)}


def _axis_rows(universal, pairs, names):
    glove_word2vec = _aligned_partner(pairs["glove_word2vec"])
    glove_fasttext = _aligned_partner(pairs["glove_fasttext"])
    labels = [None] * K if names is None else [axis["label"] for axis in names["axes"]]
    rows = []
    for index in range(K):
        rows.append({
            "index": index,
            "label": labels[index],
            "universal": bool(universal[index]),
            "abs_r_word2vec": glove_word2vec[index][0],
            "word2vec_index": glove_word2vec[index][1],
            "abs_r_fasttext": glove_fasttext[index][0],
            "fasttext_index": glove_fasttext[index][1],
        })
    return rows


def _aligned_partner(pair):
    aligned = [None] * K
    for row, col, value in zip(pair["row_ind"], pair["col_ind"], pair["matched_abs_r"]):
        aligned[row] = (value, col)
    return aligned


if __name__ == "__main__":
    raise SystemExit(main())
