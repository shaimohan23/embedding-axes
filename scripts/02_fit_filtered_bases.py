#!/usr/bin/env python3
"""Filter GloVe to common English words and fit ICA plus varimax PCA.

This script does not name axes and does not score names. It writes the
naming-split top words that a later naming pass is allowed to see.

The vocabulary floor is zipf 3. ``choose_zipf_min`` then raises that floor
only if zipf 3 keeps more than 40,000 words, taking the smallest cutoff whose
count is between 20,000 and 40,000.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
from sklearn.exceptions import ConvergenceWarning

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from embaxes.bases import fit_ica, orient_by_positive_skew, pca_varimax
from embaxes.data import (
    choose_zipf_min,
    load_filtered_text_embeddings,
    take_zipf_at_least,
)
from embaxes.naming import extreme_words, naming_word_blob, sha256_text


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--glove", type=Path, default=ROOT / "data" / "glove" / "glove.6B.300d.txt")
    parser.add_argument("--zipf-floor", type=float, default=3.0)
    parser.add_argument("--n-components", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--k", type=int, default=20)
    parser.add_argument("--max-iter", type=int, default=500)
    parser.add_argument("--tol", type=float, default=1e-4)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results" / "pilot")
    parser.add_argument("--docs-dir", type=Path, default=ROOT / "docs")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.glove.is_file():
        raise SystemExit(f"missing GloVe file: {args.glove}")
    args.results_dir.mkdir(parents=True, exist_ok=True)
    args.docs_dir.mkdir(parents=True, exist_ok=True)

    print(f"filtering {args.glove} at zipf floor {args.zipf_floor}", flush=True)
    started = time.perf_counter()
    loaded = load_filtered_text_embeddings(
        args.glove,
        expected_dim=300,
        zipf_floor=args.zipf_floor,
        source="glove.6B.300d",
    )
    zipf_min, counts = choose_zipf_min(loaded.zipf, floor=args.zipf_floor)
    embeddings, zipf = take_zipf_at_least(loaded.embeddings, loaded.zipf, zipf_min)
    print(
        f"lines={loaded.n_lines} token_rejected={loaded.n_token_rejected} "
        f"zipf_rejected_at_floor={loaded.n_zipf_rejected} duplicates={loaded.n_duplicate} "
        f"bad_vectors={loaded.n_bad_vector}",
        flush=True,
    )
    print("zipf counts: " + ", ".join(f">={step:g}:{count}" for step, count in sorted(counts.items())), flush=True)
    print(f"using zipf >= {zipf_min:g}: {len(embeddings)} words", flush=True)

    raw = np.asarray(embeddings.vectors, dtype=np.float64)
    mean = raw.mean(axis=0)
    centered = raw - mean
    naming_idx, scoring_idx = _split(len(embeddings), args.split_seed)
    print(
        f"split seed {args.split_seed}: naming {naming_idx.shape[0]}, scoring {scoring_idx.shape[0]}",
        flush=True,
    )

    print(f"fitting FastICA n_components={args.n_components} max_iter={args.max_iter}", flush=True)
    fit_started = time.perf_counter()
    ica_scores, ica_model, ica_iters, ica_converged, ica_max_iter = _fit_ica_until_converged(
        centered, args.n_components, args.seed, args.max_iter, args.tol
    )
    ica_sec = time.perf_counter() - fit_started
    print(f"ica {ica_sec:.1f}s n_iter={ica_iters} converged={ica_converged} max_iter={ica_max_iter}", flush=True)
    _check_transform(ica_model, centered, ica_scores)

    print("fitting PCA + varimax", flush=True)
    varimax_started = time.perf_counter()
    varimax_components, varimax_scores, _rotation, _pca = pca_varimax(
        centered, n_components=args.n_components, random_state=args.seed
    )
    varimax_sec = time.perf_counter() - varimax_started
    recon = centered @ varimax_components.T
    recon_error = float(np.max(np.abs(recon - varimax_scores)))
    print(f"varimax {varimax_sec:.1f}s max |score - X C^T| = {recon_error:.3e}", flush=True)
    if recon_error > 1e-4:
        raise SystemExit("varimax scores do not match the component directions")

    ica_oriented, ica_signs, ica_skew = orient_by_positive_skew(ica_scores, naming_idx)
    varimax_oriented, varimax_signs, varimax_skew = orient_by_positive_skew(varimax_scores, naming_idx)
    varimax_components = varimax_components * varimax_signs[:, None]
    print(
        f"flipped {int(np.sum(ica_signs < 0))} ICA axes and {int(np.sum(varimax_signs < 0))} varimax axes",
        flush=True,
    )

    ica_words = _top_words(embeddings.words, ica_oriented, naming_idx, args.k)
    varimax_words = _top_words(embeddings.words, varimax_oriented, naming_idx, args.k)
    _assert_naming_only(ica_words, embeddings.words, naming_idx)
    _assert_naming_only(varimax_words, embeddings.words, naming_idx)

    ica_hash = _write_naming_words(args.docs_dir / "naming_words_ica_pilot.json", "ica", ica_words, zipf_min, len(embeddings), args)
    varimax_hash = _write_naming_words(
        args.docs_dir / "naming_words_varimax_pilot.json",
        "varimax-pca",
        varimax_words,
        zipf_min,
        len(embeddings),
        args,
    )
    np.savez_compressed(
        args.results_dir / "fit.npz",
        vectors=np.asarray(embeddings.vectors, dtype=np.float32),
        mean=mean.astype(np.float32),
        zipf=zipf.astype(np.float32),
        naming_idx=naming_idx.astype(np.int32),
        scoring_idx=scoring_idx.astype(np.int32),
        ica_scores=ica_oriented.astype(np.float32),
        ica_signs=ica_signs.astype(np.float32),
        varimax_scores=varimax_oriented.astype(np.float32),
        varimax_components=varimax_components.astype(np.float32),
        varimax_signs=varimax_signs.astype(np.float32),
    )
    (args.results_dir / "words.json").write_text(json.dumps(embeddings.words), encoding="utf-8")
    joblib.dump(ica_model, args.results_dir / "ica_model.joblib")
    meta = {
        "glove": str(args.glove),
        "n_lines": loaded.n_lines,
        "n_token_rejected": loaded.n_token_rejected,
        "n_zipf_rejected_at_floor": loaded.n_zipf_rejected,
        "n_duplicate": loaded.n_duplicate,
        "n_bad_vector": loaded.n_bad_vector,
        "zipf_floor": args.zipf_floor,
        "zipf_min": zipf_min,
        "zipf_counts": {str(step): count for step, count in sorted(counts.items())},
        "n_words": len(embeddings),
        "first_word": embeddings.words[0],
        "last_word": embeddings.words[-1],
        "split_seed": args.split_seed,
        "n_naming": int(naming_idx.shape[0]),
        "n_scoring": int(scoring_idx.shape[0]),
        "ica_seed": args.seed,
        "ica_max_iter": ica_max_iter,
        "ica_n_iter": ica_iters,
        "ica_converged": ica_converged,
        "ica_seconds": round(ica_sec, 3),
        "ica_skew_min": float(np.nanmin(ica_skew)),
        "varimax_seconds": round(varimax_sec, 3),
        "varimax_recon_error": recon_error,
        "varimax_skew_min": float(np.nanmin(varimax_skew)),
        "k": args.k,
        "naming_words_ica_sha256": ica_hash,
        "naming_words_varimax_sha256": varimax_hash,
        "filter_seconds": round(time.perf_counter() - started, 3),
        "mean_centered": True,
        "sklearn_version": _version("sklearn"),
        "numpy_version": _version("numpy"),
        "wordfreq_version": _version("wordfreq"),
    }
    (args.results_dir / "fit_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: meta[key] for key in ("n_words", "zipf_min", "ica_converged", "ica_n_iter")}, indent=2), flush=True)
    return 0


def _fit_ica_until_converged(centered, n_components, seed, max_iter, tol):
    cap = max_iter
    while True:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            scores, model = fit_ica(
                centered,
                n_components=n_components,
                random_state=seed,
                max_iter=cap,
                tol=tol,
            )
        converged = not any(issubclass(item.category, ConvergenceWarning) for item in caught)
        n_iter = int(getattr(model, "n_iter_", -1))
        if converged or cap >= 2000:
            return scores, model, n_iter, converged, cap
        cap = min(cap * 2, 2000)
        print(f"ICA did not converge by {n_iter} iterations; retrying max_iter={cap}", flush=True)


def _check_transform(model, centered, scores) -> None:
    rebuilt = model.transform(centered)
    error = float(np.max(np.abs(rebuilt - scores)))
    print(f"ica transform max abs diff {error:.3e}", flush=True)
    if error > 1e-4:
        raise SystemExit("ICA transform does not reproduce the training scores")


def _split(n_words: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    permutation = np.random.default_rng(seed).permutation(n_words)
    half = n_words // 2
    return permutation[:half], permutation[half:]


def _top_words(words, scores, naming_idx, k) -> list[list[str]]:
    subset_words = [words[int(index)] for index in naming_idx]
    extremes = extreme_words(subset_words, scores[naming_idx], k=k)
    return [[word for word, _score in axis.top] for axis in extremes]


def _assert_naming_only(word_lists, words, naming_idx) -> None:
    allowed = {words[int(index)] for index in naming_idx}
    for word_list in word_lists:
        if not set(word_list) <= allowed:
            raise SystemExit("a naming list contains a word from outside the naming split")


def _write_naming_words(path: Path, basis: str, word_lists, zipf_min, n_words, args) -> str:
    blob = naming_word_blob(word_lists)
    digest = sha256_text(blob)
    payload = {
        "basis": basis,
        "zipf_min": zipf_min,
        "n_words": n_words,
        "split_seed": args.split_seed,
        "fit_seed": args.seed,
        "k": args.k,
        "sha256": digest,
        "note": (
            "Positive pole only, after skew orientation estimated on the naming split. "
            "These are the only words the pilot names were allowed to use."
        ),
        "axes": [{"index": index, "words": words} for index, words in enumerate(word_lists)],
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    path.with_suffix(".txt").write_text(blob + "\n", encoding="utf-8")
    print(f"wrote {path}", flush=True)
    return digest


def _version(package: str) -> str:
    import importlib.metadata as metadata

    names = {"sklearn": "scikit-learn"}
    return metadata.version(names.get(package, package))


if __name__ == "__main__":
    raise SystemExit(main())
