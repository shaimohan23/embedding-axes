#!/usr/bin/env python3
"""Component-count sweep on the naming half. Does not score names.

Writes the stability table, chooses K* by the pre-registered rule, and exports
the seed-0 naming-half top-20 words for that K*.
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
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from embaxes.bases import fit_ica, orient_by_positive_skew
from embaxes.naming import extreme_words, naming_word_blob, sha256_text
from embaxes.validate import choose_component_count, match_components, median_stability

KS = (25, 50, 75, 100, 150, 200, 300)
SEEDS = (0, 1, 2, 3, 4)


def main() -> int:
    bundle, words, centered = _load()
    naming_idx = bundle["naming_idx"].astype(np.int64)
    naming = centered[naming_idx]
    cache = ROOT / "results" / "round3"
    cache.mkdir(parents=True, exist_ok=True)
    out = ROOT / "data" / "results"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for k in KS:
        print(f"K={k}", flush=True)
        explained = _explained_variance(naming, k)
        ica = [_fit_cached(naming, k, seed, cache, "ica") for seed in SEEDS]
        pca = [_fit_cached(naming, k, seed, cache, "pca") for seed in SEEDS]
        ica_stats = _stability(ica)
        pca_stats = _stability(pca)
        row = {
            "k": k,
            "explained_variance": explained,
            "ica": ica_stats,
            "pca": pca_stats,
            "n_stable": ica_stats["n_stable_0.9"],
            "fraction_stable": ica_stats["fraction_stable_0.9"],
        }
        rows.append(row)
        print(
            f"  var={explained:.3f} ICA stable@0.9 {ica_stats['n_stable_0.9']}/{k} "
            f"({ica_stats['fraction_stable_0.9']:.3f}) @0.8 {ica_stats['n_stable_0.8']}/{k} "
            f"median |cos| {ica_stats['median_matched_abs_cos']:.3f} "
            f"PCA @0.9 {pca_stats['fraction_stable_0.9']:.3f}",
            flush=True,
        )
    k_star, rule = choose_component_count(rows)
    print(f"K*={k_star} via {rule}", flush=True)
    _export_naming_words(cache, naming, naming_idx, words, k_star, rows, rule)
    payload = {"k_star": k_star, "rule": rule, "rows": _plain(rows)}
    (out / "k_sweep.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("wrote", out / "k_sweep.json", flush=True)
    return 0


def _stability(components: list[np.ndarray]) -> dict:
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
    pair_values = []
    for left, right in combinations(range(len(components)), 2):
        pair_values.append(match_components(components[left], components[right]).abs_cosines)
    all_pairs = np.concatenate(pair_values)
    return {
        "median_matched_abs_cos": float(np.median(all_pairs)),
        "mean_matched_abs_cos": float(all_pairs.mean()),
        "n_stable_0.9": int(stable09.sum()),
        "fraction_stable_0.9": float(stable09.mean()),
        "n_stable_0.8": int(stable08.sum()),
        "fraction_stable_0.8": float(stable08.mean()),
        "stable_0.9": stable09.astype(bool).tolist(),
        "median_vs_other_seeds": median.tolist(),
    }


def _fit_cached(naming, k: int, seed: int, cache: Path, kind: str) -> np.ndarray:
    path = cache / f"{kind}_k{k}_seed{seed}.npy"
    meta_path = cache / f"{kind}_k{k}_seed{seed}.json"
    if path.is_file():
        print(f"  load {kind} K={k} seed={seed}", flush=True)
        return np.load(path)
    started = time.perf_counter()
    if kind == "ica":
        components, info = _fit_ica(naming, k, seed)
        model = info.pop("model")
        if seed == 0:
            joblib.dump(model, cache / f"ica_k{k}_seed0.joblib")
    else:
        components, info = _fit_pca(naming, k, seed)
    np.save(path, components.astype(np.float32))
    info["seconds"] = round(time.perf_counter() - started, 3)
    meta_path.write_text(json.dumps(info) + "\n", encoding="utf-8")
    print(
        f"  fit {kind} K={k} seed={seed} {info['seconds']:.1f}s {info.get('note', '')}",
        flush=True,
    )
    return components


def _fit_ica(naming, k: int, seed: int):
    cap = 500
    while True:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            _scores, model = fit_ica(naming, n_components=k, random_state=seed, max_iter=cap, tol=1e-4)
        converged = not any(issubclass(item.category, ConvergenceWarning) for item in caught)
        n_iter = int(getattr(model, "n_iter_", -1))
        if converged or cap >= 2000:
            info = {"converged": converged, "n_iter": n_iter, "max_iter": cap, "model": model}
            return np.asarray(model.components_, dtype=np.float64), info
        cap = min(cap * 2, 2000)


def _fit_pca(naming, k: int, seed: int):
    if k == naming.shape[1]:
        model = PCA(n_components=k, svd_solver="full", random_state=seed)
        note = "full SVD, deterministic up to sign"
    else:
        model = PCA(n_components=k, svd_solver="randomized", random_state=seed)
        note = "randomized SVD"
    model.fit(naming)
    return np.asarray(model.components_, dtype=np.float64), {"note": note, "converged": True}


def _explained_variance(naming, k: int) -> float:
    model = PCA(n_components=k, svd_solver="full")
    model.fit(naming)
    return float(model.explained_variance_ratio_.sum())


def _export_naming_words(cache, naming, naming_idx, words, k_star, rows, rule) -> None:
    model = joblib.load(cache / f"ica_k{k_star}_seed0.joblib")
    sources = model.transform(naming)
    oriented, signs, _skew = orient_by_positive_skew(sources)
    np.save(cache / f"ica_k{k_star}_seed0_signs.npy", signs)
    naming_words = [words[int(i)] for i in naming_idx]
    extremes = extreme_words(naming_words, oriented, k=20)
    lists = [[word for word, _score in axis.top] for axis in extremes]
    blob = naming_word_blob(lists)
    digest = sha256_text(blob)
    payload = {
        "k": k_star,
        "rule": rule,
        "fit": "FastICA on the naming half only, seed 0",
        "sha256": digest,
        "note": "Positive top-20 on the naming half after skew orientation. No scoring-half words.",
        "axes": [{"index": i, "words": w} for i, w in enumerate(lists)],
    }
    path = ROOT / "docs" / "kstar_naming_words.json"
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    path.with_suffix(".txt").write_text(blob + "\n", encoding="utf-8")
    print(f"wrote {path}", flush=True)


def _load():
    pilot = ROOT / "results" / "pilot"
    bundle = np.load(pilot / "fit.npz")
    words = json.loads((pilot / "words.json").read_text(encoding="utf-8"))
    centered = bundle["vectors"].astype(np.float64) - bundle["mean"].astype(np.float64)
    return bundle, words, centered


def _plain(rows):
    cleaned = []
    for row in rows:
        item = {
            "k": row["k"],
            "explained_variance": row["explained_variance"],
            "n_stable": row["n_stable"],
            "fraction_stable": row["fraction_stable"],
        }
        for kind in ("ica", "pca"):
            stats = dict(row[kind])
            stats.pop("stable_0.9", None)
            stats.pop("median_vs_other_seeds", None)
            item[kind] = stats
        cleaned.append(item)
    return cleaned


if __name__ == "__main__":
    raise SystemExit(main())
