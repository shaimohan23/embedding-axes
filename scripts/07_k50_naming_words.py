#!/usr/bin/env python3
"""Export the K=50 naming-half top-20 words. Does not score them."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from embaxes.bases import orient_by_positive_skew
from embaxes.naming import extreme_words, naming_word_blob, sha256_text

K = 50


def main() -> int:
    pilot = ROOT / "results" / "pilot"
    bundle = np.load(pilot / "fit.npz")
    words = json.loads((pilot / "words.json").read_text(encoding="utf-8"))
    centered = bundle["vectors"].astype(np.float64) - bundle["mean"].astype(np.float64)
    naming_idx = bundle["naming_idx"].astype(np.int64)
    model = joblib.load(ROOT / "results" / "round3" / "ica_k50_seed0.joblib")
    sources = model.transform(centered[naming_idx])
    oriented, signs, _skew = orient_by_positive_skew(sources)
    cache = ROOT / "results" / "round3"
    np.save(cache / "ica_k50_seed0_signs.npy", signs)
    naming_words = [words[int(i)] for i in naming_idx]
    lists = [[word for word, _score in axis.top] for axis in extreme_words(naming_words, oriented, k=20)]
    digest = sha256_text(naming_word_blob(lists))
    payload = {
        "k": K,
        "fit": "Existing FastICA K=50 seed 0, fit on the naming half only",
        "sha256": digest,
        "note": "Positive top-20 on the naming half after skew orientation. No scoring-half words.",
        "axes": [{"index": i, "words": words_i} for i, words_i in enumerate(lists)],
    }
    path = ROOT / "docs" / "k50_naming_words.json"
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    path.with_suffix(".txt").write_text(naming_word_blob(lists) + "\n", encoding="utf-8")
    print(f"wrote {path} {digest}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
