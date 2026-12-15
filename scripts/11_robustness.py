#!/usr/bin/env python3
"""Modest checks of the GloVe K=50 basis: a second split, and a higher zipf floor.

Neither check renames axes or changes K*.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from embaxes.bases import fit_ica, orient_by_positive_skew
from embaxes.validate import match_score_axes, train_test_split_indices

ZIPF_FLOOR = 4.0
MIN_NAMING = 2000
RECOVERY = 0.8


def main() -> int:
    bundle, words, centered = _glove()
    model = joblib.load(ROOT / "results" / "round3" / "ica_k50_seed0.joblib")
    naming_idx = bundle["naming_idx"].astype(np.int64)
    original, signs, _skew = orient_by_positive_skew(model.transform(centered[naming_idx]))
    full = model.transform(centered) * signs
    passing = _passing_indices()
    split = _alternate_split(centered, full, passing)
    threshold = _zipf(words, centered, naming_idx, original, passing)
    payload = {"alternate_split": split, "zipf": threshold}
    out = ROOT / "data" / "results" / "robustness.json"
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"split_median": split["median_abs_r"], "zipf": threshold.get("median_abs_r")}, indent=2))
    print(f"wrote {out}", flush=True)
    return 0


def _alternate_split(centered, full, passing) -> dict:
    train, _test = train_test_split_indices(centered.shape[0], 0.5, np.random.default_rng(1))
    print(f"refit split seed 1 on {len(train)} words", flush=True)
    scores, new = _fit_oriented(centered[train])
    del scores
    projected = new.transform(centered)
    oriented, signs, _skew = orient_by_positive_skew(projected[train])
    projected = projected * signs
    match = match_score_axes(full, projected)
    aligned = np.empty(full.shape[1])
    aligned[match.row_ind] = match.abs_cosines
    return _summary(aligned, passing, {"n_naming": int(len(train)), "seed": 1})


def _zipf(words, centered, naming_idx, original, passing) -> dict:
    from wordfreq import zipf_frequency

    keep = np.array([zipf_frequency(word, "en") >= ZIPF_FLOOR for word in words], dtype=bool)
    naming_keep = keep[naming_idx]
    n_naming = int(naming_keep.sum())
    payload = {"zipf_floor": ZIPF_FLOOR, "n_words": int(keep.sum()), "n_naming": n_naming}
    if n_naming < MIN_NAMING:
        payload["status"] = "skipped"
        payload["reason"] = f"naming half has {n_naming} words, below {MIN_NAMING}"
        return payload
    print(f"refit zipf >= {ZIPF_FLOOR} on {n_naming} naming words", flush=True)
    rows = naming_idx[naming_keep]
    _scores, new = _fit_oriented(centered[rows])
    projected = new.transform(centered[rows])
    oriented, signs, _skew = orient_by_positive_skew(projected)
    projected = projected * signs
    reference = original[naming_keep]
    match = match_score_axes(reference, projected)
    aligned = np.empty(reference.shape[1])
    aligned[match.row_ind] = match.abs_cosines
    payload.update(_summary(aligned, passing, {}))
    payload["status"] = "fit"
    return payload


def _fit_oriented(matrix):
    _scores, model = fit_ica(matrix, n_components=50, random_state=0, max_iter=500, tol=1e-4)
    return _scores, model


def _summary(aligned: np.ndarray, passing: list[int], extra: dict) -> dict:
    recovered = [int(i) for i in passing if aligned[i] >= RECOVERY]
    payload = {
        "median_abs_r": float(np.median(aligned)),
        "n_abs_r_at_least_0.8": int(np.sum(aligned >= RECOVERY)),
        "n_passing_axes": len(passing),
        "n_passing_recovered_at_0.8": len(recovered),
        "passing_abs_r": {str(i): float(aligned[i]) for i in passing},
    }
    payload.update(extra)
    return payload


def _passing_indices() -> list[int]:
    scores = json.loads((ROOT / "data" / "results" / "k50_scores.json").read_text(encoding="utf-8"))
    return [row["index"] for row in scores["axes"] if row["named_stable_description"]]


def _glove():
    pilot = ROOT / "results" / "pilot"
    bundle = np.load(pilot / "fit.npz")
    words = json.loads((pilot / "words.json").read_text(encoding="utf-8"))
    centered = bundle["vectors"].astype(np.float64) - bundle["mean"].astype(np.float64)
    return bundle, words, centered


if __name__ == "__main__":
    raise SystemExit(main())
