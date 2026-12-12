#!/usr/bin/env python3
"""Score committed axis names on the held-out half of the filtered vocabulary.

Refuses to run unless each names file records the sha256 of the naming-split
word list it was written from. Label content words are removed from the
held-out rows before any correlation or intrusion item is computed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from embaxes.naming import content_words, naming_word_blob, sha256_text
from embaxes.validate import (
    bonferroni_reject,
    correlations_with_masks,
    label_intrusion_accuracy,
    nameable_by_fdr,
    projection_ranks,
    random_direction_p_values,
    shuffle_name_p_values,
    topk_hit_rate,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results" / "pilot")
    parser.add_argument("--docs-dir", type=Path, default=ROOT / "docs")
    parser.add_argument("--n-random", type=int, default=10_000)
    parser.add_argument("--random-seed", type=int, default=1)
    parser.add_argument("--intrusion-seed", type=int, default=3)
    parser.add_argument("--alpha", type=float, default=0.05)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    bundle = np.load(args.results_dir / "fit.npz")
    words = json.loads((args.results_dir / "words.json").read_text(encoding="utf-8"))
    vectors = bundle["vectors"].astype(np.float64)
    mean = bundle["mean"].astype(np.float64)
    centered = vectors - mean
    scoring_idx = bundle["scoring_idx"].astype(np.int64)
    ica_model = joblib.load(args.results_dir / "ica_model.joblib")
    summaries = []
    for basis, names_name, words_name, project in (
        (
            "ica",
            "axis_names_ica_pilot.json",
            "naming_words_ica_pilot.json",
            lambda labels: _project_ica(ica_model, labels, bundle["ica_signs"].astype(np.float64)),
        ),
        (
            "varimax-pca",
            "axis_names_varimax_pilot.json",
            "naming_words_varimax_pilot.json",
            lambda labels: _project_directions(labels, bundle["varimax_components"].astype(np.float64)),
        ),
    ):
        names = json.loads((args.docs_dir / names_name).read_text(encoding="utf-8"))
        shown = json.loads((args.docs_dir / words_name).read_text(encoding="utf-8"))
        _check_hash(names, shown)
        summary = _score_basis(
            basis=basis,
            names=names,
            words=words,
            centered=centered,
            scoring_idx=scoring_idx,
            axis_scores=_axis_scores(bundle, basis),
            project=project,
            args=args,
        )
        out = args.docs_dir / f"pilot_scores_{'ica' if basis == 'ica' else 'varimax'}.json"
        out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(
            f"{basis}: nameable_fdr={summary['n_nameable_fdr']} "
            f"bonferroni={summary['n_nameable_bonferroni']} "
            f"top1={summary['top1_accuracy']:.3f} top5={summary['top5_accuracy']:.3f} "
            f"intrusion={summary['intrusion_accuracy']:.3f}",
            flush=True,
        )
        summaries.append(summary["n_nameable_fdr"])
    return 0


def _check_hash(names: dict, shown: dict) -> None:
    blob = naming_word_blob([axis["words"] for axis in shown["axes"]])
    digest = sha256_text(blob)
    recorded = names.get("naming_words_sha256")
    if recorded != digest or shown.get("sha256") != digest:
        raise SystemExit(
            "names file does not match the naming-split word list. "
            f"names={recorded} words={shown.get('sha256')} recomputed={digest}"
        )


def _axis_scores(bundle, basis: str) -> np.ndarray:
    key = "ica_scores" if basis == "ica" else "varimax_scores"
    return bundle[key].astype(np.float64)


def _project_ica(model, centered_labels, signs) -> np.ndarray:
    # The saved model was fit on vectors that were already mean-centered.
    return model.transform(centered_labels) * signs


def _project_directions(centered_labels, components) -> np.ndarray:
    return centered_labels @ components.T


def _score_basis(basis, names, words, centered, scoring_idx, axis_scores, project, args) -> dict:
    axes = names["axes"]
    if len(axes) != axis_scores.shape[1]:
        raise SystemExit(f"{basis}: {len(axes)} names for {axis_scores.shape[1]} axes")
    if [axis["index"] for axis in axes] != list(range(len(axes))):
        raise SystemExit(f"{basis}: axis indices are not 0..n-1 in order")
    index = {word: row for row, word in enumerate(words)}
    label_vectors = []
    used_words = []
    for axis in axes:
        tokens = content_words(f"{axis['label']}. {axis['description']}")
        rows = []
        used = []
        seen = set()
        for token in tokens:
            row = index.get(token)
            if row is None or token in seen:
                continue
            seen.add(token)
            used.append(token)
            rows.append(centered[row])
        if not rows:
            label_vectors.append(np.zeros(centered.shape[1]))
            used_words.append([])
        else:
            label_vectors.append(np.mean(np.stack(rows), axis=0))
            used_words.append(used)
    label_matrix = np.stack(label_vectors)
    held_vectors = centered[scoring_idx]
    held_scores = axis_scores[scoring_idx]
    label_cosine = _cosine_rows(label_matrix, held_vectors)
    keep = np.ones_like(label_cosine, dtype=bool)
    scoring_position = {int(row): position for position, row in enumerate(scoring_idx)}
    for axis_index, used in enumerate(used_words):
        for token in used:
            position = scoring_position.get(index[token])
            if position is not None:
                keep[axis_index, position] = False
    corr = correlations_with_masks(label_cosine, held_scores.T, keep)
    observed = np.diag(corr).copy()
    print(f"{basis}: correlations done, drawing {args.n_random} random directions", flush=True)
    p_random = random_direction_p_values(
        held_vectors,
        label_cosine,
        keep,
        observed,
        n_random=args.n_random,
        rng=np.random.default_rng(args.random_seed),
    )
    print(f"{basis}: scoring each name against the other axes", flush=True)
    p_shuffled = shuffle_name_p_values(corr)
    fdr = nameable_by_fdr(p_random, p_shuffled, alpha=args.alpha)
    bonferroni = bonferroni_reject(p_random, args.alpha) & bonferroni_reject(p_shuffled, args.alpha)
    projections = project(label_matrix)
    ranks = projection_ranks(projections)
    intrusion = label_intrusion_accuracy(
        held_scores,
        label_cosine,
        keep,
        rng=np.random.default_rng(args.intrusion_seed),
    )
    per_axis = []
    for axis, used in zip(axes, used_words):
        i = axis["index"]
        per_axis.append(
            {
                "index": i,
                "label": axis["label"],
                "description": axis["description"],
                "content_words": used,
                "correlation": None if not np.isfinite(observed[i]) else float(observed[i]),
                "p_random": float(p_random[i]),
                "p_shuffled": float(p_shuffled[i]),
                "nameable_fdr": bool(fdr[i]),
                "nameable_bonferroni": bool(bonferroni[i]),
                "projection_rank": int(ranks[i]),
                "intrusion_accuracy": None
                if not np.isfinite(intrusion["per_axis"][i])
                else float(intrusion["per_axis"][i]),
            }
        )
    finite = observed[np.isfinite(observed)]
    return {
        "basis": basis,
        "author": names.get("author"),
        "n_axes": len(axes),
        "n_scoring_words": int(scoring_idx.shape[0]),
        "n_random": args.n_random,
        "shuffle_null": "exact p from the other axes; floor is 1/n_axes",
        "alpha": args.alpha,
        "correction": (
            "BH-FDR within each null family; nameable means both families reject. "
            "The shuffled-name p-value cannot fall below 1/n_axes, so Bonferroni "
            "across 300 tests is not attainable for that null."
        ),
        "n_nameable_fdr": int(np.sum(fdr)),
        "n_nameable_bonferroni": int(np.sum(bonferroni)),
        "median_correlation": float(np.median(finite)) if finite.size else None,
        "top1_accuracy": topk_hit_rate(ranks, 1),
        "top5_accuracy": topk_hit_rate(ranks, 5),
        "median_projection_rank": float(np.median(ranks)),
        "intrusion_accuracy": intrusion["accuracy"],
        "intrusion_n_items": intrusion["n_items"],
        "intrusion_chance": intrusion["chance"],
        "intrusion_n_axes": intrusion["n_axes"],
        "axes": per_axis,
    }


def _cosine_rows(labels: np.ndarray, words: np.ndarray) -> np.ndarray:
    label_norms = np.linalg.norm(labels, axis=1, keepdims=True)
    word_norms = np.linalg.norm(words, axis=1, keepdims=True)
    safe_labels = labels / np.maximum(label_norms, 1e-12)
    safe_words = words / np.maximum(word_norms, 1e-12)
    return safe_labels @ safe_words.T


if __name__ == "__main__":
    raise SystemExit(main())
