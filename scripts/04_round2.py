#!/usr/bin/env python3
"""Round 2 on the filtered GloVe pilot: stability, contrast AUC, norms, coverage.

The rules are registered in docs/experiments.md before this script is run.
Names stay the ones committed in b1000c4. This script does not rename axes.
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
from scipy.stats import spearmanr
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from embaxes.bases import fit_ica
from embaxes.naming import content_words
from embaxes.norms import load_brysbaert, load_lancaster, load_warriner
from embaxes.validate import (
    benjamini_hochberg,
    binary_auc,
    match_components,
    max_abs_pearson_of_rotation,
    median_stability,
    pairwise_auc,
)

STABILITY_THRESHOLD = 0.9
CONTRAST_K = 20
N_RANDOM = 10_000
N_ROTATIONS = 300
N_RANDOM_SUBSPACES = 50
N_QUERIES = 500
KNN_K = 10
RIDGE_ALPHA = 1.0


def main() -> int:
    out = ROOT / "data" / "results"
    out.mkdir(parents=True, exist_ok=True)
    bundle, words, centered, names, old = _load_pilot()
    print(f"vocab {len(words)} scoring {bundle['scoring_idx'].shape[0]}", flush=True)

    stability = run_stability(centered, bundle, names, old, out)
    contrast = run_contrast(centered, bundle, words, names, old, out)
    norms = run_norms(centered, bundle, words, names, out)
    coverage = run_coverage(centered, bundle, words, names, stability, contrast, out)
    summary = {
        "stability": _public(stability),
        "contrast": _public(contrast),
        "norms": _public(norms),
        "coverage": _public(coverage),
    }
    (out / "round2_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("wrote", out / "round2_summary.json", flush=True)
    return 0


def run_stability(centered, bundle, names, old, out) -> dict:
    print("A: seed stability", flush=True)
    components = [_seed0_components(centered, bundle)]
    cache = ROOT / "results" / "pilot" / "ica_seeds"
    cache.mkdir(parents=True, exist_ok=True)
    for seed in range(1, 5):
        path = cache / f"seed{seed}_components.npy"
        if path.is_file():
            components.append(np.load(path))
            print(f"  loaded seed {seed}", flush=True)
            continue
        started = time.perf_counter()
        _scores, model, n_iter, converged, cap = _fit_ica(centered, seed)
        comp = np.asarray(model.components_, dtype=np.float32)
        np.save(path, comp)
        components.append(comp.astype(np.float64))
        print(f"  seed {seed} {time.perf_counter()-started:.1f}s n_iter={n_iter} converged={converged} cap={cap}", flush=True)
    components = [np.asarray(c, dtype=np.float64) for c in components]
    against_ref = []
    for other in components[1:]:
        match = match_components(components[0], other)
        aligned = np.empty(components[0].shape[0])
        aligned[match.row_ind] = match.abs_cosines
        against_ref.append(aligned)
    matched = np.stack(against_ref, axis=1)
    median, stable = median_stability(matched, STABILITY_THRESHOLD)
    pair_values = []
    pair_means = []
    for left in range(5):
        for right in range(left + 1, 5):
            match = match_components(components[left], components[right])
            pair_values.append(match.abs_cosines)
            pair_means.append({"pair": [left, right], "mean_abs_cosine": match.mean_abs_cosine})
    all_matched = np.concatenate(pair_values)
    named = np.array([axis["label"] != "unclear" for axis in names["axes"]])
    passing = np.array([axis["nameable_fdr"] for axis in old["axes"]])
    payload = {
        "threshold": STABILITY_THRESHOLD,
        "rule": "median matched |cosine| of the seed-0 axis against seeds 1-4 is at least 0.9",
        "n_stable": int(stable.sum()),
        "n_named": int(named.sum()),
        "n_named_and_stable": int((named & stable).sum()),
        "n_pilot_fdr": int(passing.sum()),
        "n_pilot_fdr_and_stable": int((passing & stable).sum()),
        "pilot_fdr_stable": [int(i) for i in np.flatnonzero(passing & stable)],
        "pilot_fdr_unstable": [int(i) for i in np.flatnonzero(passing & ~stable)],
        "pair_mean_abs_cosine": pair_means,
        "matched_abs_cosine_percentiles": _percentiles(all_matched),
        "per_axis_median_percentiles": _percentiles(median),
        "fraction_pair_matches_at_least_0.9": float(np.mean(all_matched >= 0.9)),
        "fraction_pair_matches_at_least_0.8": float(np.mean(all_matched >= 0.8)),
    }
    details = {
        "median_abs_cosine": median.tolist(),
        "stable": stable.astype(bool).tolist(),
        "matched_against_seeds_1_to_4": matched.tolist(),
    }
    (out / "stability.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (out / "stability_axes.json").write_text(json.dumps(details) + "\n", encoding="utf-8")
    print(
        f"  stable {payload['n_stable']}/300  named&stable {payload['n_named_and_stable']}  "
        f"fdr&stable {payload['n_pilot_fdr_and_stable']}  "
        f"median matched |cos| {payload['matched_abs_cosine_percentiles']['p50']:.3f}",
        flush=True,
    )
    payload["stable_mask"] = stable
    payload["median"] = median
    return payload


def run_contrast(centered, bundle, words, names, old, out) -> dict:
    print("B: contrast AUC", flush=True)
    scoring_idx = bundle["scoring_idx"].astype(np.int64)
    held = centered[scoring_idx]
    held_scores = bundle["ica_scores"].astype(np.float64)[scoring_idx]
    index = {word: row for row, word in enumerate(words)}
    scoring_pos = {int(row): pos for pos, row in enumerate(scoring_idx)}
    label_vec, label_ban = _embeddings(names, "label", index, centered, scoring_pos)
    desc_vec, desc_ban = _embeddings(names, "description", index, centered, scoring_pos)
    rng = np.random.default_rng(5)
    axis_pos, axis_neg = _axis_contrasts(held_scores, CONTRAST_K, rng)
    print(f"  drawing {N_RANDOM} random-direction contrasts", flush=True)
    random_pos, random_neg = _random_contrasts(held, N_RANDOM, CONTRAST_K, np.random.default_rng(1))
    blocks = {}
    for key, vectors, bans in (
        ("label", label_vec, label_ban),
        ("description", desc_vec, desc_ban),
    ):
        cosine = _row_cosine(vectors, held)
        observed = np.array([
            _auc_excluding(cosine[i], axis_pos[:, i], axis_neg[:, i], bans[i])
            for i in range(len(names["axes"]))
        ])
        shuffle = np.vstack([
            np.array([
                _auc_excluding(cosine[i], axis_pos[:, j], axis_neg[:, j], bans[i])
                for j in range(held_scores.shape[1])
            ])
            for i in range(len(names["axes"]))
        ])
        p_shuffle = _exact_row_p(shuffle)
        print(f"  {key}: random-direction AUCs", flush=True)
        p_random = np.ones(len(observed))
        finite = np.isfinite(observed)
        for i in np.flatnonzero(finite):
            null = pairwise_auc(cosine[i][random_pos], cosine[i][random_neg])
            p_random[i] = (1 + np.count_nonzero(null >= observed[i])) / (N_RANDOM + 1)
        passed = benjamini_hochberg(p_random) & benjamini_hochberg(p_shuffle)
        passed &= finite
        blocks[key] = {
            "n_nameable_fdr": int(passed.sum()),
            "n_finite": int(finite.sum()),
            "median_auc": float(np.nanmedian(observed)),
            "observed_auc": observed.tolist(),
            "p_random": p_random.tolist(),
            "p_shuffled": p_shuffle.tolist(),
            "nameable_fdr": passed.astype(bool).tolist(),
        }
        print(f"  {key} nameable {int(passed.sum())} median AUC {np.nanmedian(observed):.3f}", flush=True)
    old_pass = int(sum(axis["nameable_fdr"] for axis in old["axes"]))
    payload = {
        "old_correlation_fdr_label_and_description": old_pass,
        "new_auc_label": blocks["label"]["n_nameable_fdr"],
        "new_auc_description": blocks["description"]["n_nameable_fdr"],
        "median_auc_label": blocks["label"]["median_auc"],
        "median_auc_description": blocks["description"]["median_auc"],
        "k": CONTRAST_K,
        "n_random": N_RANDOM,
        "rule": (
            "AUC of cosine to the embedding separating the top-20 scoring-half words "
            "from 20 random scoring-half words in the bottom half of the axis. "
            "Nameable if the random-direction and shuffled-axis p-values both survive BH-FDR at 0.05."
        ),
    }
    (out / "contrast_summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (out / "contrast_axes.json").write_text(json.dumps(blocks) + "\n", encoding="utf-8")
    payload["label_pass"] = np.array(blocks["label"]["nameable_fdr"])
    payload["description_pass"] = np.array(blocks["description"]["nameable_fdr"])
    payload["description_auc"] = np.array(blocks["description"]["observed_auc"], dtype=float)
    payload["label_auc"] = np.array(blocks["label"]["observed_auc"], dtype=float)
    return payload


def run_norms(centered, bundle, words, names, out) -> dict:
    print("C: human norms", flush=True)
    scores = bundle["ica_scores"].astype(np.float64)
    index = {word: row for row, word in enumerate(words)}
    labels = [axis["label"] for axis in names["axes"]]
    tables = _load_norm_tables()
    rng = np.random.default_rng(0)
    results = []
    for name, column in tables:
        if column is None:
            results.append({"norm": name, "status": "download_failed"})
            print(f"  {name}: skipped", flush=True)
            continue
        rows, values = _align(column, index)
        if len(rows) < 100:
            results.append({"norm": name, "status": "too_few_words", "n": len(rows)})
            continue
        sub_scores = scores[rows]
        signed = _pearson_columns(sub_scores, values)
        best = int(np.nanargmax(np.abs(signed)))
        observed = float(abs(signed[best]))
        null = np.empty(N_ROTATIONS)
        for i in range(N_ROTATIONS):
            rotation, _ = np.linalg.qr(rng.normal(size=(sub_scores.shape[1], sub_scores.shape[1])))
            null[i] = max_abs_pearson_of_rotation(sub_scores, values, rotation)
        p_rotation = (1 + np.count_nonzero(null >= observed)) / (N_ROTATIONS + 1)
        cv_r = _ridge_cv_pearson(sub_scores, values, seed=0)
        shuffled = values.copy()
        rng.shuffle(shuffled)
        cv_shuffled = _ridge_cv_pearson(sub_scores, shuffled, seed=0)
        item = {
            "norm": name,
            "status": "ok",
            "n": int(len(rows)),
            "best_axis": best,
            "best_axis_label": labels[best],
            "best_signed_r": float(signed[best]),
            "best_abs_r": observed,
            "rotation_null_median_best_abs_r": float(np.median(null)),
            "rotation_null_p": float(p_rotation),
            "beats_rotation_null_0.05": bool(p_rotation < 0.05),
            "ridge_cv_pearson": cv_r,
            "ridge_cv_pearson_shuffled_norm": cv_shuffled,
        }
        results.append(item)
        print(
            f"  {name}: n={item['n']} best {best} ({labels[best]}) r={signed[best]:+.3f} "
            f"null median {item['rotation_null_median_best_abs_r']:.3f} p={p_rotation:.3f} "
            f"cv {cv_r:.3f} vs shuffled {cv_shuffled:.3f}",
            flush=True,
        )
    (out / "norms.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return {"norms": results}


def run_coverage(centered, bundle, words, names, stability, contrast, out) -> dict:
    print("D: coverage", flush=True)
    named = np.array([axis["label"] != "unclear" for axis in names["axes"]])
    stable = stability["stable_mask"]
    sets = {
        "named_and_stable": named & stable,
        "label_auc_fdr": contrast["label_pass"],
        "description_auc_fdr": contrast["description_pass"],
    }
    scores = bundle["ica_scores"].astype(np.float32)
    queries = np.random.default_rng(0).choice(len(words), size=N_QUERIES, replace=False)
    full_neighbors = _cosine_neighbors(centered.astype(np.float32), queries, KNN_K)
    simlex = _load_pairs(ROOT / "data" / "norms" / "simlex999.txt", "simlex")
    wordsim = _load_pairs(ROOT / "data" / "norms" / "combined.csv", "wordsim")
    index = {word: i for i, word in enumerate(words)}
    simlex_idx = _pair_indices(simlex, index)
    wordsim_idx = _pair_indices(wordsim, index)
    full_simlex = _spearman_cosine(centered, simlex_idx)
    full_wordsim = _spearman_cosine(centered, wordsim_idx)
    payload = {
        "n_queries": N_QUERIES,
        "knn_k": KNN_K,
        "n_simlex_pairs": int(simlex_idx[0].shape[0]),
        "n_wordsim_pairs": int(wordsim_idx[0].shape[0]),
        "full_space_simlex_spearman": full_simlex,
        "full_space_wordsim_spearman": full_wordsim,
        "sets": {},
    }
    for name, mask in sets.items():
        chosen = np.flatnonzero(mask)
        payload["sets"][name] = _evaluate_set(
            name, chosen, scores, centered, queries, full_neighbors, simlex_idx, wordsim_idx, full_simlex, full_wordsim
        )
        item = payload["sets"][name]
        print(
            f"  {name}: k={item['k']} knn={item['knn_overlap']:.3f} "
            f"simlex={item['simlex_spearman']:.3f} wordsim={item['wordsim_spearman']:.3f}",
            flush=True,
        )
    (out / "coverage.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def _evaluate_set(name, chosen, scores, centered, queries, full_neighbors, simlex_idx, wordsim_idx, full_simlex, full_wordsim):
    k = int(chosen.shape[0])
    if k == 0:
        return {"k": 0, "status": "empty"}
    coords = scores[:, chosen]
    knn = _neighbor_overlap(coords, queries, full_neighbors, KNN_K)
    simlex = _spearman_cosine(coords, simlex_idx)
    wordsim = _spearman_cosine(coords, wordsim_idx)
    ica_knn, ica_simlex, ica_wordsim = _random_ica_subsets(scores, chosen.shape[0], queries, full_neighbors, simlex_idx, wordsim_idx)
    rand_knn, rand_simlex, rand_wordsim = _random_subspaces(centered, chosen.shape[0], queries, full_neighbors, simlex_idx, wordsim_idx)
    return {
        "k": k,
        "status": "ok",
        "knn_overlap": knn,
        "simlex_spearman": simlex,
        "wordsim_spearman": wordsim,
        "simlex_fraction_of_full": None if full_simlex == 0 else simlex / full_simlex,
        "wordsim_fraction_of_full": None if full_wordsim == 0 else wordsim / full_wordsim,
        "random_ica_subset_mean": {"knn": ica_knn[0], "simlex": ica_simlex[0], "wordsim": ica_wordsim[0]},
        "random_ica_subset_std": {"knn": ica_knn[1], "simlex": ica_simlex[1], "wordsim": ica_wordsim[1]},
        "random_subspace_mean": {"knn": rand_knn[0], "simlex": rand_simlex[0], "wordsim": rand_wordsim[0]},
        "random_subspace_std": {"knn": rand_knn[1], "simlex": rand_simlex[1], "wordsim": rand_wordsim[1]},
        "axes": chosen.astype(int).tolist(),
    }


def _random_ica_subsets(scores, k, queries, full_neighbors, simlex_idx, wordsim_idx):
    rng = np.random.default_rng(7)
    knn, simlex, wordsim = [], [], []
    n_axes = scores.shape[1]
    for _ in range(N_RANDOM_SUBSPACES):
        chosen = rng.choice(n_axes, size=k, replace=False)
        coords = scores[:, chosen]
        knn.append(_neighbor_overlap(coords, queries, full_neighbors, KNN_K))
        simlex.append(_spearman_cosine(coords, simlex_idx))
        wordsim.append(_spearman_cosine(coords, wordsim_idx))
    return _mean_std(knn), _mean_std(simlex), _mean_std(wordsim)


def _random_subspaces(centered, k, queries, full_neighbors, simlex_idx, wordsim_idx):
    rng = np.random.default_rng(8)
    knn, simlex, wordsim = [], [], []
    dim = centered.shape[1]
    for _ in range(N_RANDOM_SUBSPACES):
        draw = rng.normal(size=(dim, k)).astype(np.float32)
        q, _ = np.linalg.qr(draw)
        coords = centered @ q[:, :k]
        knn.append(_neighbor_overlap(coords, queries, full_neighbors, KNN_K))
        simlex.append(_spearman_cosine(coords, simlex_idx))
        wordsim.append(_spearman_cosine(coords, wordsim_idx))
    return _mean_std(knn), _mean_std(simlex), _mean_std(wordsim)


def _neighbor_overlap(coords, queries, full_neighbors, k) -> float:
    neighbors = _cosine_neighbors(coords, queries, k)
    overlap = [len(set(full_neighbors[i]) & set(neighbors[i])) / k for i in range(len(queries))]
    return float(np.mean(overlap))


def _cosine_neighbors(coords, queries, k) -> list[list[int]]:
    matrix = np.asarray(coords, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    unit = matrix / np.maximum(norms, 1e-12)
    query = unit[queries]
    sims = query @ unit.T
    for row, query_index in enumerate(queries):
        sims[row, query_index] = -np.inf
    chosen = np.argpartition(sims, -k, axis=1)[:, -k:]
    return chosen.tolist()


def _spearman_cosine(coords, pair_idx) -> float:
    left, right, ratings = pair_idx
    if left.size < 20:
        return float("nan")
    a = coords[left]
    b = coords[right]
    denom = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    cosine = np.sum(a * b, axis=1) / np.maximum(denom, 1e-12)
    coefficient = spearmanr(ratings, cosine).statistic
    return float(coefficient)


def _pair_indices(pairs, index):
    left, right, ratings = [], [], []
    for word1, word2, rating in pairs:
        i = index.get(word1.lower())
        j = index.get(word2.lower())
        if i is None or j is None:
            continue
        left.append(i)
        right.append(j)
        ratings.append(rating)
    return np.asarray(left), np.asarray(right), np.asarray(ratings, dtype=np.float64)


def _load_pairs(path: Path, kind: str):
    pairs = []
    if kind == "simlex":
        lines = path.read_text(encoding="utf-8").splitlines()
        for line in lines[1:]:
            parts = line.split("\t")
            if len(parts) < 4:
                continue
            pairs.append((parts[0], parts[1], float(parts[3])))
        return pairs
    import csv
    with path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            pairs.append((row["Word 1"], row["Word 2"], float(row["Human (mean)"])))
    return pairs


def _load_norm_tables():
    root = ROOT / "data" / "norms"
    tables = []
    bry_path = root / "brysbaert_concreteness.csv"
    if bry_path.is_file():
        tables.append(("brysbaert_concreteness", load_brysbaert(bry_path)))
    else:
        tables.append(("brysbaert_concreteness", None))
    war_path = root / "BRM-emot-submit.csv"
    if war_path.is_file():
        warriner = load_warriner(war_path)
        for column in ("valence", "arousal", "dominance"):
            tables.append((f"warriner_{column}", {word: values[column] for word, values in warriner.items()}))
    else:
        for column in ("valence", "arousal", "dominance"):
            tables.append((f"warriner_{column}", None))
    lan_path = root / "lancaster.csv"
    if lan_path.is_file():
        lancaster = load_lancaster(lan_path)
        sample = next(iter(lancaster.values()))
        for column in sample:
            tables.append((f"lancaster_{column}", {word: values[column] for word, values in lancaster.items()}))
    else:
        tables.append(("lancaster", None))
    return tables


def _align(table, index):
    rows, values = [], []
    for word, value in table.items():
        row = index.get(word.lower())
        if row is None:
            continue
        rows.append(row)
        values.append(float(value))
    return np.asarray(rows, dtype=np.int64), np.asarray(values, dtype=np.float64)


def _pearson_columns(scores, target) -> np.ndarray:
    y = target - target.mean()
    y_norm = np.linalg.norm(y)
    centered = scores - scores.mean(axis=0)
    norms = np.linalg.norm(centered, axis=0)
    return (centered.T @ y) / np.maximum(norms * y_norm, 1e-12)


def _ridge_cv_pearson(scores, target, seed: int) -> float:
    folds = KFold(n_splits=5, shuffle=True, random_state=seed)
    predicted = np.empty(target.shape[0], dtype=np.float64)
    for train, test in folds.split(scores):
        model = Ridge(alpha=RIDGE_ALPHA)
        model.fit(scores[train], target[train])
        predicted[test] = model.predict(scores[test])
    return float(np.corrcoef(predicted, target)[0, 1])


def _embeddings(names, field, index, centered, scoring_pos):
    vectors = []
    bans = []
    for axis in names["axes"]:
        tokens = content_words(axis[field])
        rows, used, seen = [], [], set()
        for token in tokens:
            row = index.get(token)
            if row is None or token in seen:
                continue
            seen.add(token)
            used.append(token)
            rows.append(centered[row])
        if rows:
            vectors.append(np.mean(np.stack(rows), axis=0))
        else:
            vectors.append(np.zeros(centered.shape[1]))
        bans.append({scoring_pos[index[token]] for token in used if index[token] in scoring_pos})
    return np.stack(vectors), bans


def _row_cosine(labels, words) -> np.ndarray:
    label_norm = np.linalg.norm(labels, axis=1, keepdims=True)
    word_norm = np.linalg.norm(words, axis=1, keepdims=True)
    return (labels / np.maximum(label_norm, 1e-12)) @ (words / np.maximum(word_norm, 1e-12)).T


def _axis_contrasts(scores, k, rng):
    n_words, n_axes = scores.shape
    pos = np.empty((k, n_axes), dtype=np.int32)
    neg = np.empty((k, n_axes), dtype=np.int32)
    for axis in range(n_axes):
        pos[:, axis], neg[:, axis] = _one_contrast(scores[:, axis], k, rng)
    return pos, neg


def _random_contrasts(held, n_random, k, rng):
    draw = rng.normal(size=(n_random, held.shape[1])).astype(np.float32)
    draw /= np.maximum(np.linalg.norm(draw, axis=1, keepdims=True), 1e-12)
    proj = held.astype(np.float32) @ draw.T
    pos = np.empty((k, n_random), dtype=np.int32)
    neg = np.empty((k, n_random), dtype=np.int32)
    for index in range(n_random):
        pos[:, index], neg[:, index] = _one_contrast(proj[:, index], k, rng)
        if index and index % 2000 == 0:
            print(f"    random contrasts {index}/{n_random}", flush=True)
    return pos, neg


def _one_contrast(column, k, rng):
    top = np.argpartition(column, -k)[-k:]
    median = np.median(column)
    pool = np.flatnonzero(column <= median)
    pool = np.setdiff1d(pool, top, assume_unique=False)
    if pool.size < k:
        pool = np.argpartition(column, k - 1)[:k]
    choice = rng.choice(pool, size=k, replace=False)
    return top.astype(np.int32), np.asarray(choice, dtype=np.int32)


def _auc_excluding(cosine, pos, neg, banned) -> float:
    pos = np.array([i for i in pos if i not in banned], dtype=int)
    neg = np.array([i for i in neg if i not in banned], dtype=int)
    if pos.size < 10 or neg.size < 10:
        return float("nan")
    return binary_auc(cosine[pos], cosine[neg])


def _exact_row_p(auc_matrix: np.ndarray) -> np.ndarray:
    n = auc_matrix.shape[0]
    observed = np.diag(auc_matrix)
    p_values = np.ones(n)
    for index in range(n):
        if not np.isfinite(observed[index]):
            continue
        others = np.concatenate([auc_matrix[index, :index], auc_matrix[index, index + 1 :]])
        p_values[index] = (1 + np.count_nonzero(others >= observed[index])) / n
    return p_values


def _seed0_components(centered, bundle) -> np.ndarray:
    model = joblib.load(ROOT / "results" / "pilot" / "ica_model.joblib")
    rebuilt = model.transform(centered)
    signs = bundle["ica_signs"].astype(np.float64)
    oriented = rebuilt * signs
    saved = bundle["ica_scores"].astype(np.float64)
    error = float(np.max(np.abs(oriented - saved)))
    print(f"  seed 0 model matches saved scores to {error:.3e}", flush=True)
    if error > 1e-4:
        raise SystemExit("saved ICA model does not match the pilot scores")
    return np.asarray(model.components_, dtype=np.float64)


def _fit_ica(centered, seed: int):
    cap = 500
    while True:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            scores, model = fit_ica(centered, n_components=300, random_state=seed, max_iter=cap, tol=1e-4)
        converged = not any(issubclass(item.category, ConvergenceWarning) for item in caught)
        n_iter = int(getattr(model, "n_iter_", -1))
        if converged or cap >= 2000:
            return scores, model, n_iter, converged, cap
        cap = min(cap * 2, 2000)


def _load_pilot():
    pilot = ROOT / "results" / "pilot"
    bundle = np.load(pilot / "fit.npz")
    words = json.loads((pilot / "words.json").read_text(encoding="utf-8"))
    vectors = bundle["vectors"].astype(np.float64)
    mean = bundle["mean"].astype(np.float64)
    centered = vectors - mean
    names = json.loads((ROOT / "docs" / "axis_names_ica_pilot.json").read_text(encoding="utf-8"))
    old = json.loads((ROOT / "docs" / "pilot_scores_ica.json").read_text(encoding="utf-8"))
    if names["naming_words_sha256"] != json.loads(
        (ROOT / "docs" / "naming_words_ica_pilot.json").read_text(encoding="utf-8")
    )["sha256"]:
        raise SystemExit("names file does not match the committed naming-split word list")
    return bundle, words, centered, names, old


def _percentiles(values) -> dict:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "p10": float(np.quantile(array, 0.10)),
        "p25": float(np.quantile(array, 0.25)),
        "p50": float(np.quantile(array, 0.50)),
        "p75": float(np.quantile(array, 0.75)),
        "p90": float(np.quantile(array, 0.90)),
    }


def _mean_std(values):
    array = np.asarray(values, dtype=np.float64)
    return float(array.mean()), float(array.std(ddof=1))


def _public(payload: dict) -> dict:
    return {key: value for key, value in payload.items() if not isinstance(value, np.ndarray)}


if __name__ == "__main__":
    raise SystemExit(main())
