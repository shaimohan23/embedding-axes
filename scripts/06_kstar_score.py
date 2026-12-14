#!/usr/bin/env python3
"""Score the committed K* names. Refuses to run if the name file hash does not match."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
from scipy.stats import spearmanr
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from embaxes.bases import orient_by_positive_skew
from embaxes.naming import content_words, naming_word_blob, sha256_text
from embaxes.norms import load_brysbaert, load_lancaster, load_warriner
from embaxes.validate import (
    benjamini_hochberg,
    binary_auc,
    max_abs_pearson_of_rotation,
    median_stability,
    pairwise_auc,
)

N_RANDOM = 10_000
N_ROTATIONS = 300
N_DRAWS = 50
N_QUERIES = 500
KNN_K = 10


def main() -> int:
    out = ROOT / "data" / "results"
    bundle, words, centered = _load_matrix()
    shown = json.loads((ROOT / "docs" / "kstar_naming_words.json").read_text(encoding="utf-8"))
    names = json.loads((ROOT / "docs" / "kstar_names.json").read_text(encoding="utf-8"))
    _check_hash(names, shown)
    k_star = int(shown["k"])
    model = joblib.load(ROOT / "results" / "round3" / f"ica_k{k_star}_seed0.joblib")
    naming_idx = bundle["naming_idx"].astype(np.int64)
    scoring_idx = bundle["scoring_idx"].astype(np.int64)
    naming_sources = model.transform(centered[naming_idx])
    _oriented, signs, _skew = orient_by_positive_skew(naming_sources)
    scoring_scores = model.transform(centered[scoring_idx]) * signs
    full_scores = model.transform(centered) * signs
    stable = _stable_mask(k_star)
    named = np.array([axis["label"] != "unclear" for axis in names["axes"]])
    contrast = _contrast(centered, scoring_idx, words, names, scoring_scores)
    passing = contrast["description_pass"] & named & stable
    coverage = _coverage(centered, full_scores, words, passing, np.ones(k_star, dtype=bool))
    norms = _norms(full_scores[scoring_idx], words, scoring_idx, names)
    correspondence = _correspond(model.components_, names)
    payload = {
        "k": k_star,
        "n_named": int(named.sum()),
        "n_stable": int(stable.sum()),
        "n_description_pass": int(contrast["description_pass"].sum()),
        "n_label_pass": int(contrast["label_pass"].sum()),
        "n_named_stable_description": int(passing.sum()),
        "contrast": contrast["summary"],
        "coverage": coverage,
        "norms": norms,
        "correspondence": correspondence,
        "axes": _axis_rows(names, named, stable, contrast, correspondence),
    }
    (out / "kstar_scores.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"K*={k_star} named {payload['n_named']} stable {payload['n_stable']} "
        f"desc {payload['n_description_pass']} named&stable&desc {payload['n_named_stable_description']}",
        flush=True,
    )
    return 0


def _contrast(centered, scoring_idx, words, names, scoring_scores) -> dict:
    held = centered[scoring_idx]
    index = {word: row for row, word in enumerate(words)}
    scoring_pos = {int(row): pos for pos, row in enumerate(scoring_idx)}
    rng_sets = np.random.default_rng(5)
    axis_pos, axis_neg = _axis_contrasts(scoring_scores, 20, rng_sets)
    print("  random-direction contrasts", flush=True)
    random_pos, random_neg = _random_contrasts(held, N_RANDOM, 20, np.random.default_rng(1))
    summary = {}
    passes = {}
    aucs = {}
    for field in ("label", "description"):
        vectors, bans = _embeddings(names, field, index, centered, scoring_pos)
        cosine = _row_cosine(vectors, held)
        observed = np.array([
            _auc_excluding(cosine[i], axis_pos[:, i], axis_neg[:, i], bans[i]) for i in range(len(names["axes"]))
        ])
        shuffle = np.vstack([
            [
                _auc_excluding(cosine[i], axis_pos[:, j], axis_neg[:, j], bans[i])
                for j in range(scoring_scores.shape[1])
            ]
            for i in range(len(names["axes"]))
        ])
        p_shuffle = _exact_row_p(shuffle)
        p_random = np.ones(len(observed))
        for i in np.flatnonzero(np.isfinite(observed)):
            null = pairwise_auc(cosine[i][random_pos], cosine[i][random_neg])
            p_random[i] = (1 + np.count_nonzero(null >= observed[i])) / (N_RANDOM + 1)
        passed = benjamini_hochberg(p_random) & benjamini_hochberg(p_shuffle) & np.isfinite(observed)
        summary[field] = {
            "n_nameable_fdr": int(passed.sum()),
            "median_auc": float(np.nanmedian(observed)),
        }
        passes[field] = passed
        aucs[field] = observed
        print(f"  {field} nameable {int(passed.sum())} median AUC {np.nanmedian(observed):.3f}", flush=True)
    return {
        "summary": summary,
        "label_pass": passes["label"],
        "description_pass": passes["description"],
        "label_auc": aucs["label"],
        "description_auc": aucs["description"],
    }


def _coverage(centered, full_scores, words, passing, all_axes) -> dict:
    queries = np.random.default_rng(0).choice(len(words), size=N_QUERIES, replace=False)
    full_neighbors = _cosine_neighbors(centered.astype(np.float32), queries, KNN_K)
    index = {word: i for i, word in enumerate(words)}
    simlex = _pair_indices(_load_pairs(ROOT / "data" / "norms" / "simlex999.txt", "simlex"), index)
    wordsim = _pair_indices(_load_pairs(ROOT / "data" / "norms" / "combined.csv", "wordsim"), index)
    full_simlex = _spearman_cosine(centered, simlex)
    full_wordsim = _spearman_cosine(centered, wordsim)
    sets = {
        "named_stable_description": np.flatnonzero(passing),
        "full_kstar": np.flatnonzero(all_axes),
    }
    payload = {
        "full_space_simlex_spearman": full_simlex,
        "full_space_wordsim_spearman": full_wordsim,
        "n_simlex_pairs": int(simlex[0].shape[0]),
        "n_wordsim_pairs": int(wordsim[0].shape[0]),
        "sets": {},
    }
    for name, chosen in sets.items():
        payload["sets"][name] = _evaluate_set(
            chosen, full_scores, centered, queries, full_neighbors, simlex, wordsim, full_simlex, full_wordsim
        )
    return payload


def _norms(scoring_scores, words, scoring_idx, names) -> list:
    index = {words[int(row)]: pos for pos, row in enumerate(scoring_idx)}
    labels = [axis["label"] for axis in names["axes"]]
    tables = [
        ("brysbaert_concreteness", load_brysbaert(ROOT / "data" / "norms" / "brysbaert_concreteness.csv")),
        ("warriner_valence", {w: v["valence"] for w, v in load_warriner(ROOT / "data" / "norms" / "BRM-emot-submit.csv").items()}),
        ("warriner_dominance", {w: v["dominance"] for w, v in load_warriner(ROOT / "data" / "norms" / "BRM-emot-submit.csv").items()}),
        ("lancaster_gustatory", {w: v["gustatory"] for w, v in load_lancaster(ROOT / "data" / "norms" / "lancaster.csv").items()}),
    ]
    rng = np.random.default_rng(0)
    results = []
    for name, table in tables:
        rows, values = [], []
        for word, value in table.items():
            pos = index.get(word.lower())
            if pos is None:
                continue
            rows.append(pos)
            values.append(float(value))
        rows = np.asarray(rows)
        values = np.asarray(values)
        sub = scoring_scores[rows]
        signed = _pearson_columns(sub, values)
        best = int(np.nanargmax(np.abs(signed)))
        observed = float(abs(signed[best]))
        null = np.empty(N_ROTATIONS)
        for i in range(N_ROTATIONS):
            rotation, _ = np.linalg.qr(rng.normal(size=(sub.shape[1], sub.shape[1])))
            null[i] = max_abs_pearson_of_rotation(sub, values, rotation)
        p_value = (1 + np.count_nonzero(null >= observed)) / (N_ROTATIONS + 1)
        results.append({
            "norm": name,
            "n": int(len(rows)),
            "best_axis": best,
            "best_axis_label": labels[best],
            "best_signed_r": float(signed[best]),
            "best_abs_r": observed,
            "rotation_null_p": float(p_value),
            "rotation_null_median_best_abs_r": float(np.median(null)),
        })
        print(f"  {name}: axis {best} ({labels[best]}) r={signed[best]:+.3f} p={p_value:.3f}", flush=True)
    return results


def _correspond(components, names) -> list:
    round2 = np.asarray(joblib.load(ROOT / "results" / "pilot" / "ica_model.joblib").components_, dtype=np.float64)
    old = json.loads((ROOT / "docs" / "axis_names_ica_pilot.json").read_text(encoding="utf-8"))
    left = components / np.maximum(np.linalg.norm(components, axis=1, keepdims=True), 1e-12)
    right = round2 / np.maximum(np.linalg.norm(round2, axis=1, keepdims=True), 1e-12)
    sims = np.abs(left @ right.T)
    best = np.argmax(sims, axis=1)
    best_cos = sims[np.arange(len(best)), best]
    rows = []
    for i, (j, cos) in enumerate(zip(best, best_cos)):
        label = old["axes"][int(j)]["label"]
        rows.append({
            "kstar_index": i,
            "kstar_label": names["axes"][i]["label"],
            "round2_index": int(j),
            "round2_label": label,
            "abs_cosine": float(cos),
            "matches_named_round2": bool(cos >= 0.8 and label != "unclear"),
        })
    return rows


def _stable_mask(k_star: int) -> np.ndarray:
    cache = ROOT / "results" / "round3"
    components = [np.load(cache / f"ica_k{k_star}_seed{seed}.npy") for seed in range(5)]
    ref = components[0]
    against = []
    from embaxes.validate import match_components as match
    for other in components[1:]:
        matched = match(ref, other)
        aligned = np.empty(ref.shape[0])
        aligned[matched.row_ind] = matched.abs_cosines
        against.append(aligned)
    _median, stable = median_stability(np.stack(against, axis=1), 0.9)
    return stable


def _evaluate_set(chosen, scores, centered, queries, full_neighbors, simlex, wordsim, full_simlex, full_wordsim):
    k = int(chosen.shape[0])
    if k == 0:
        return {"k": 0, "status": "empty"}
    coords = scores[:, chosen]
    knn = _neighbor_overlap(coords, queries, full_neighbors)
    simlex_r = _spearman_cosine(coords, simlex)
    wordsim_r = _spearman_cosine(coords, wordsim)
    ica = _random_axis_subsets(scores, k, queries, full_neighbors, simlex, wordsim)
    subspaces = _random_subspaces(centered, k, queries, full_neighbors, simlex, wordsim)
    return {
        "k": k,
        "knn_overlap": knn,
        "simlex_spearman": simlex_r,
        "wordsim_spearman": wordsim_r,
        "simlex_fraction_of_full": None if full_simlex == 0 else simlex_r / full_simlex,
        "wordsim_fraction_of_full": None if full_wordsim == 0 else wordsim_r / full_wordsim,
        "random_ica_subset_mean": ica[0],
        "random_subspace_mean": subspaces[0],
        "axes": chosen.astype(int).tolist(),
    }


def _random_axis_subsets(scores, k, queries, full_neighbors, simlex, wordsim):
    rng = np.random.default_rng(7)
    rows = []
    for _ in range(N_DRAWS):
        chosen = rng.choice(scores.shape[1], size=k, replace=False)
        coords = scores[:, chosen]
        rows.append((
            _neighbor_overlap(coords, queries, full_neighbors),
            _spearman_cosine(coords, simlex),
            _spearman_cosine(coords, wordsim),
        ))
    return _pack(rows)


def _random_subspaces(centered, k, queries, full_neighbors, simlex, wordsim):
    rng = np.random.default_rng(8)
    rows = []
    for _ in range(N_DRAWS):
        draw = rng.normal(size=(centered.shape[1], k)).astype(np.float32)
        q, _ = np.linalg.qr(draw)
        coords = centered @ q[:, :k]
        rows.append((
            _neighbor_overlap(coords, queries, full_neighbors),
            _spearman_cosine(coords, simlex),
            _spearman_cosine(coords, wordsim),
        ))
    return _pack(rows)


def _pack(rows):
    array = np.asarray(rows, dtype=np.float64)
    mean = array.mean(axis=0)
    return {"knn": float(mean[0]), "simlex": float(mean[1]), "wordsim": float(mean[2])}


def _neighbor_overlap(coords, queries, full_neighbors) -> float:
    neighbors = _cosine_neighbors(np.asarray(coords, dtype=np.float32), queries, KNN_K)
    return float(np.mean([
        len(set(full_neighbors[i]) & set(neighbors[i])) / KNN_K for i in range(len(queries))
    ]))


def _cosine_neighbors(coords, queries, k):
    norms = np.linalg.norm(coords, axis=1, keepdims=True)
    unit = coords / np.maximum(norms, 1e-12)
    sims = unit[queries] @ unit.T
    for row, query_index in enumerate(queries):
        sims[row, int(query_index)] = -np.inf
    return np.argpartition(sims, -k, axis=1)[:, -k:].tolist()


def _spearman_cosine(coords, pair_idx) -> float:
    left, right, ratings = pair_idx
    if left.size < 20:
        return float("nan")
    a = np.asarray(coords, dtype=np.float64)[left]
    b = np.asarray(coords, dtype=np.float64)[right]
    denom = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    cosine = np.sum(a * b, axis=1) / np.maximum(denom, 1e-12)
    return float(spearmanr(ratings, cosine).statistic)


def _pearson_columns(scores, target) -> np.ndarray:
    y = target - target.mean()
    centered = scores - scores.mean(axis=0)
    return (centered.T @ y) / np.maximum(np.linalg.norm(centered, axis=0) * np.linalg.norm(y), 1e-12)


def _axis_rows(names, named, stable, contrast, correspondence) -> list:
    rows = []
    for axis, match in zip(names["axes"], correspondence):
        i = axis["index"]
        rows.append({
            "index": i,
            "label": axis["label"],
            "description": axis["description"],
            "named": bool(named[i]),
            "stable": bool(stable[i]),
            "label_auc": None if not np.isfinite(contrast["label_auc"][i]) else float(contrast["label_auc"][i]),
            "description_auc": None if not np.isfinite(contrast["description_auc"][i]) else float(contrast["description_auc"][i]),
            "label_fdr": bool(contrast["label_pass"][i]),
            "description_fdr": bool(contrast["description_pass"][i]),
            "named_stable_description": bool(named[i] and stable[i] and contrast["description_pass"][i]),
            "round2_abs_cosine": match["abs_cosine"],
            "round2_index": match["round2_index"],
            "round2_label": match["round2_label"],
            "matches_named_round2": match["matches_named_round2"],
        })
    return rows


def _embeddings(names, field, index, centered, scoring_pos):
    vectors, bans = [], []
    for axis in names["axes"]:
        used, rows, seen = [], [], set()
        for token in content_words(axis[field]):
            row = index.get(token)
            if row is None or token in seen:
                continue
            seen.add(token)
            used.append(token)
            rows.append(centered[row])
        vectors.append(np.mean(np.stack(rows), axis=0) if rows else np.zeros(centered.shape[1]))
        bans.append({scoring_pos[index[token]] for token in used if index[token] in scoring_pos})
    return np.stack(vectors), bans


def _row_cosine(labels, words):
    return (labels / np.maximum(np.linalg.norm(labels, axis=1, keepdims=True), 1e-12)) @ (
        words / np.maximum(np.linalg.norm(words, axis=1, keepdims=True), 1e-12)
    ).T


def _axis_contrasts(scores, k, rng):
    pos = np.empty((k, scores.shape[1]), dtype=np.int32)
    neg = np.empty((k, scores.shape[1]), dtype=np.int32)
    for axis in range(scores.shape[1]):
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
    return pos, neg


def _one_contrast(column, k, rng):
    top = np.argpartition(column, -k)[-k:]
    pool = np.flatnonzero(column <= np.median(column))
    pool = np.setdiff1d(pool, top, assume_unique=False)
    if pool.size < k:
        pool = np.argpartition(column, k - 1)[:k]
    return top.astype(np.int32), np.asarray(rng.choice(pool, size=k, replace=False), dtype=np.int32)


def _auc_excluding(cosine, pos, neg, banned) -> float:
    pos = np.array([i for i in pos if i not in banned], dtype=int)
    neg = np.array([i for i in neg if i not in banned], dtype=int)
    if pos.size < 10 or neg.size < 10:
        return float("nan")
    return binary_auc(cosine[pos], cosine[neg])


def _exact_row_p(matrix) -> np.ndarray:
    observed = np.diag(matrix)
    p_values = np.ones(matrix.shape[0])
    for index in range(matrix.shape[0]):
        if not np.isfinite(observed[index]):
            continue
        others = np.concatenate([matrix[index, :index], matrix[index, index + 1 :]])
        p_values[index] = (1 + np.count_nonzero(others >= observed[index])) / matrix.shape[0]
    return p_values


def _load_pairs(path: Path, kind: str):
    if kind == "simlex":
        rows = []
        for line in path.read_text(encoding="utf-8").splitlines()[1:]:
            parts = line.split("\t")
            if len(parts) >= 4:
                rows.append((parts[0], parts[1], float(parts[3])))
        return rows
    import csv
    with path.open(encoding="utf-8") as handle:
        return [(row["Word 1"], row["Word 2"], float(row["Human (mean)"])) for row in csv.DictReader(handle)]


def _pair_indices(pairs, index):
    left, right, ratings = [], [], []
    for a, b, rating in pairs:
        i, j = index.get(a.lower()), index.get(b.lower())
        if i is None or j is None:
            continue
        left.append(i)
        right.append(j)
        ratings.append(rating)
    return np.asarray(left), np.asarray(right), np.asarray(ratings, dtype=np.float64)


def _check_hash(names, shown) -> None:
    digest = sha256_text(naming_word_blob([axis["words"] for axis in shown["axes"]]))
    if names.get("naming_words_sha256") != digest or shown.get("sha256") != digest:
        raise SystemExit("K* names do not match the naming-half word list")


def _load_matrix():
    pilot = ROOT / "results" / "pilot"
    bundle = np.load(pilot / "fit.npz")
    words = json.loads((pilot / "words.json").read_text(encoding="utf-8"))
    centered = bundle["vectors"].astype(np.float64) - bundle["mean"].astype(np.float64)
    return bundle, words, centered


if __name__ == "__main__":
    raise SystemExit(main())
