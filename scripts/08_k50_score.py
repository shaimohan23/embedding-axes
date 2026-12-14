#!/usr/bin/env python3
"""Score the committed K=50 names. Refuses to run if the name file hash does not match."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from embaxes.bases import orient_by_positive_skew
from embaxes.norms import load_brysbaert, load_lancaster, load_warriner
from embaxes.validate import max_abs_pearson_of_rotation

K = 50
CHILD_R = 0.5
N_ROTATIONS = 300
N_QUERIES = 500
KNN_K = 10


def _kstar():
    spec = importlib.util.spec_from_file_location("kstar_score", ROOT / "scripts" / "06_kstar_score.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> int:
    kstar = _kstar()
    bundle, words, centered = kstar._load_matrix()
    shown = json.loads((ROOT / "docs" / "k50_naming_words.json").read_text(encoding="utf-8"))
    names = json.loads((ROOT / "docs" / "k50_names.json").read_text(encoding="utf-8"))
    kstar._check_hash(names, shown)
    if int(shown["k"]) != K or int(names["k"]) != K:
        raise SystemExit(f"expected K={K}")
    model = joblib.load(ROOT / "results" / "round3" / "ica_k50_seed0.joblib")
    naming_idx = bundle["naming_idx"].astype(np.int64)
    scoring_idx = bundle["scoring_idx"].astype(np.int64)
    naming_scores, signs = _oriented(model, centered, naming_idx)
    scoring_scores = model.transform(centered[scoring_idx]) * signs
    full_scores = model.transform(centered) * signs
    stable = kstar._stable_mask(K)
    named = np.array([axis["label"] != "unclear" for axis in names["axes"]])
    contrast = kstar._contrast(centered, scoring_idx, words, names, scoring_scores)
    passing = contrast["description_pass"] & named & stable
    coverage = _coverage(kstar, centered, full_scores, words, passing)
    norms = _norms(scoring_scores, words, scoring_idx, names)
    mapping = _mapping(centered, naming_idx, naming_scores, names)
    payload = {
        "k": K,
        "n_named": int(named.sum()),
        "n_stable": int(stable.sum()),
        "n_description_pass": int(contrast["description_pass"].sum()),
        "n_label_pass": int(contrast["label_pass"].sum()),
        "n_named_stable_description": int(passing.sum()),
        "contrast": contrast["summary"],
        "coverage": coverage,
        "norms": norms,
        "mapping_to_k200": mapping["summary"],
        "axes": _axis_rows(names, named, stable, contrast, mapping["per_axis"]),
    }
    out = ROOT / "data" / "results" / "k50_scores.json"
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"K=50 named {payload['n_named']} stable {payload['n_stable']} "
        f"desc {payload['n_description_pass']} named&stable&desc {payload['n_named_stable_description']} "
        f"split {mapping['summary']['n_split']}/{K}",
        flush=True,
    )
    return 0


def _oriented(model, centered, naming_idx):
    sources = model.transform(centered[naming_idx])
    oriented, signs, _skew = orient_by_positive_skew(sources)
    return oriented, signs


def _coverage(kstar, centered, full_scores, words, passing) -> dict:
    queries = np.random.default_rng(0).choice(len(words), size=N_QUERIES, replace=False)
    full_neighbors = kstar._cosine_neighbors(centered.astype(np.float32), queries, KNN_K)
    index = {word: i for i, word in enumerate(words)}
    simlex = kstar._pair_indices(kstar._load_pairs(ROOT / "data" / "norms" / "simlex999.txt", "simlex"), index)
    wordsim = kstar._pair_indices(kstar._load_pairs(ROOT / "data" / "norms" / "combined.csv", "wordsim"), index)
    full_simlex = kstar._spearman_cosine(centered, simlex)
    full_wordsim = kstar._spearman_cosine(centered, wordsim)
    sets = {
        "named_stable_description": np.flatnonzero(passing),
        "full_k50": np.arange(full_scores.shape[1]),
    }
    payload = {
        "full_space_simlex_spearman": full_simlex,
        "full_space_wordsim_spearman": full_wordsim,
        "n_simlex_pairs": int(simlex[0].shape[0]),
        "n_wordsim_pairs": int(wordsim[0].shape[0]),
        "sets": {},
    }
    for name, chosen in sets.items():
        evaluated = kstar._evaluate_set(
            chosen, full_scores, centered, queries, full_neighbors, simlex, wordsim, full_simlex, full_wordsim
        )
        evaluated["random_ica_subset_degenerate"] = int(chosen.shape[0]) == full_scores.shape[1]
        payload["sets"][name] = evaluated
    return payload


def _norms(scoring_scores, words, scoring_idx, names) -> list:
    index = {words[int(row)]: pos for pos, row in enumerate(scoring_idx)}
    labels = [axis["label"] for axis in names["axes"]]
    lancaster = load_lancaster(ROOT / "data" / "norms" / "lancaster.csv")
    senses = list(next(iter(lancaster.values())).keys())
    tables = [
        ("brysbaert_concreteness", load_brysbaert(ROOT / "data" / "norms" / "brysbaert_concreteness.csv")),
        ("warriner_valence", {w: v["valence"] for w, v in load_warriner(ROOT / "data" / "norms" / "BRM-emot-submit.csv").items()}),
        ("warriner_dominance", {w: v["dominance"] for w, v in load_warriner(ROOT / "data" / "norms" / "BRM-emot-submit.csv").items()}),
    ]
    for sense in senses:
        tables.append((f"lancaster_{sense}", {w: v[sense] for w, v in lancaster.items()}))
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


def _mapping(centered, naming_idx, k50_scores, names) -> dict:
    model = joblib.load(ROOT / "results" / "round3" / "ica_k200_seed0.joblib")
    k200_scores, _signs = _oriented(model, centered, naming_idx)
    k200_names = json.loads((ROOT / "docs" / "kstar_names.json").read_text(encoding="utf-8"))
    labels = [axis["label"] for axis in k200_names["axes"]]
    correlation = np.abs(_column_unit(k50_scores).T @ _column_unit(k200_scores))
    k50_components = np.load(ROOT / "results" / "round3" / "ica_k50_seed0.npy").astype(np.float64)
    k200_components = np.load(ROOT / "results" / "round3" / "ica_k200_seed0.npy").astype(np.float64)
    cosine = np.abs(_row_unit(k50_components) @ _row_unit(k200_components).T)
    per_axis = []
    n_children = []
    for index in range(K):
        order = np.argsort(correlation[index])[::-1]
        children = np.flatnonzero(correlation[index] >= CHILD_R)
        top = []
        for rank in order[:3]:
            top.append({
                "k200_index": int(rank),
                "k200_label": labels[int(rank)],
                "abs_r": float(correlation[index, rank]),
            })
        cos_index = int(np.argmax(cosine[index]))
        per_axis.append({
            "index": index,
            "n_children_abs_r_0.5": int(children.size),
            "top_matches": top,
            "best_unmixing_abs_cos": float(cosine[index, cos_index]),
            "best_unmixing_k200_index": cos_index,
            "best_unmixing_k200_label": labels[cos_index],
        })
        n_children.append(int(children.size))
    child_counts = np.asarray(n_children)
    covered = np.unique(np.concatenate([
        np.flatnonzero(correlation[i] >= CHILD_R) for i in range(K) if np.any(correlation[i] >= CHILD_R)
    ])) if np.any(child_counts) else np.array([], dtype=int)
    summary = {
        "child_abs_r": CHILD_R,
        "split_means_at_least_two_children": True,
        "n_split": int(np.sum(child_counts >= 2)),
        "n_with_no_child": int(np.sum(child_counts == 0)),
        "median_n_children": float(np.median(child_counts)),
        "mean_n_children": float(child_counts.mean()),
        "median_best_abs_r": float(np.median(correlation.max(axis=1))),
        "median_second_abs_r": float(np.median(np.partition(correlation, -2, axis=1)[:, -2])),
        "median_best_unmixing_abs_cos": float(np.median(cosine.max(axis=1))),
        "n_k200_axes_that_are_a_child": int(covered.size),
    }
    print(
        f"  mapping split {summary['n_split']}/{K} median best |r| {summary['median_best_abs_r']:.3f} "
        f"median best |cos| {summary['median_best_unmixing_abs_cos']:.3f}",
        flush=True,
    )
    return {"summary": summary, "per_axis": per_axis}


def _axis_rows(names, named, stable, contrast, per_axis) -> list:
    rows = []
    for axis, mapping in zip(names["axes"], per_axis):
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
            "n_children_abs_r_0.5": mapping["n_children_abs_r_0.5"],
            "top_k200": mapping["top_matches"],
            "best_unmixing_abs_cos": mapping["best_unmixing_abs_cos"],
            "best_unmixing_k200_index": mapping["best_unmixing_k200_index"],
            "best_unmixing_k200_label": mapping["best_unmixing_k200_label"],
        })
    return rows


def _pearson_columns(scores, target) -> np.ndarray:
    y = target - target.mean()
    centered = scores - scores.mean(axis=0)
    return (centered.T @ y) / np.maximum(np.linalg.norm(centered, axis=0) * np.linalg.norm(y), 1e-12)


def _column_unit(scores: np.ndarray) -> np.ndarray:
    centered = scores - scores.mean(axis=0, keepdims=True)
    return centered / np.maximum(np.linalg.norm(centered, axis=0, keepdims=True), 1e-12)


def _row_unit(components: np.ndarray) -> np.ndarray:
    return components / np.maximum(np.linalg.norm(components, axis=1, keepdims=True), 1e-12)


if __name__ == "__main__":
    raise SystemExit(main())
