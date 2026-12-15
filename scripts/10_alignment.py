#!/usr/bin/env python3
"""Project GloVe K=50 axes into Procrustes-aligned word2vec and fastText.

The rotation is fit on the shared naming half only. Names are the committed
K=50 names. This script does not rename anything.
"""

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

from embaxes.bases import orient_by_positive_skew, orthogonal_align

N_RANDOM = 10_000
N_ROTATIONS = 50
TOP_K = 20


def main() -> int:
    kstar = _kstar()
    shared_words, shared = _shared()
    n_naming = int(json.loads((ROOT / "results" / "round4" / "shared.json").read_text())["n_shared_naming"])
    glove = shared["glove"]
    bundle, words, full_centered = _glove()
    model = joblib.load(ROOT / "results" / "round3" / "ica_k50_seed0.joblib")
    naming_idx = bundle["naming_idx"].astype(np.int64)
    _oriented, signs, _skew = orient_by_positive_skew(model.transform(full_centered[naming_idx]))
    glove_scores = model.transform(glove) * signs
    names = json.loads((ROOT / "docs" / "k50_names.json").read_text(encoding="utf-8"))
    named = np.array([axis["label"] != "unclear" for axis in names["axes"]])
    before = json.loads((ROOT / "data" / "results" / "cross_model.json").read_text(encoding="utf-8"))
    before_by_axis = {row["index"]: row for row in before["axes"]}
    models = {}
    for key, pair_name in (("word2vec", "glove_word2vec"), ("fasttext", "glove_fasttext")):
        print(f"align {key}", flush=True)
        models[key] = _one_model(
            kstar, key, shared[key], glove, glove_scores, signs, model, shared_words,
            n_naming, names, named, before["pairs"][pair_name], before_by_axis,
        )
    payload = {"n_shared": len(shared_words), "n_naming": n_naming, "models": models}
    out = ROOT / "data" / "results" / "alignment.json"
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    _svg(ROOT / "data" / "results" / "alignment.svg", models)
    print(f"wrote {out}", flush=True)
    return 0


def _one_model(kstar, key, raw, glove, glove_scores, signs, ica, words, n_naming, names, named, before_pair, before_by_axis):
    y_mean = raw[:n_naming].mean(axis=0)
    g_mean = glove[:n_naming].mean(axis=0)
    centered = raw - y_mean
    source = centered[:n_naming]
    target = glove[:n_naming] - g_mean
    rotation = orthogonal_align(source, target)
    aligned = centered @ rotation + g_mean
    residual = float(np.linalg.norm(source @ rotation - target) / np.linalg.norm(target))
    scores = ica.transform(aligned) * signs
    fit = _correlations(glove_scores[:n_naming], scores[:n_naming])
    held = _correlations(glove_scores[n_naming:], scores[n_naming:])
    overlap = _overlap(glove_scores[n_naming:], scores[n_naming:], TOP_K)
    print(f"  name test {key}", flush=True)
    passes, cache = _name_test(
        kstar, centered, np.arange(n_naming, len(words)), words, names, scores[n_naming:]
    )
    print(f"  rotations {key}", flush=True)
    baseline = _rotations(
        kstar, raw, y_mean, g_mean, glove_scores, scores, ica, signs, n_naming, named, cache, words, names
    )
    rows = []
    for axis, name in enumerate(names["axes"]):
        if not named[axis]:
            continue
        before = before_by_axis[axis]
        rows.append(
            {
                "index": axis,
                "label": name["label"],
                "round4_matched_abs_r": before[f"abs_r_{'word2vec' if key == 'word2vec' else 'fasttext'}"],
                "naming_abs_r": float(abs(fit[axis])),
                "scoring_abs_r": float(abs(held[axis])),
                "scoring_signed_r": float(held[axis]),
                "top20_overlap": float(overlap[axis]),
                "label_fdr": bool(passes["label"][axis]),
                "description_fdr": bool(passes["description"][axis]),
            }
        )
    named_idx = np.flatnonzero(named)
    summary = {
        "procrustes_relative_residual": residual,
        "round4_median_matched_abs_r": before_pair["median_abs_r"],
        "after_naming_median_abs_r": float(np.median(np.abs(fit))),
        "after_scoring_median_abs_r": float(np.median(np.abs(held))),
        "named_scoring_median_abs_r": float(np.median(np.abs(held[named_idx]))),
        "named_mean_top20_overlap": float(overlap[named_idx].mean()),
        "n_named_label_pass": int(passes["label"][named_idx].sum()),
        "n_named_description_pass": int(passes["description"][named_idx].sum()),
        "rotation_baseline": baseline,
    }
    print(
        f"  {key} naming |r| {summary['after_naming_median_abs_r']:.3f} "
        f"scoring |r| {summary['after_scoring_median_abs_r']:.3f} "
        f"desc {summary['n_named_description_pass']}",
        flush=True,
    )
    return {"summary": summary, "named_axes": rows}


def _rotations(kstar, raw, y_mean, g_mean, glove_scores, aligned_scores, ica, signs, n_naming, named, cache, words, names):
    rng = np.random.default_rng(11)
    scoring = slice(n_naming, None)
    medians, overlaps, passes = [], [], []
    centered = raw - y_mean
    for _ in range(N_ROTATIONS):
        random_rotation, _ = np.linalg.qr(rng.normal(size=(raw.shape[1], raw.shape[1])))
        projected = ica.transform(centered @ random_rotation + g_mean) * signs
        held = _correlations(glove_scores[scoring], projected[scoring])
        medians.append(float(np.median(np.abs(held))))
        overlap = _overlap(glove_scores[scoring], projected[scoring], TOP_K)
        overlaps.append(float(overlap[named].mean()))
        passed, _cache = _name_test(
            kstar, centered, np.arange(n_naming, len(words)),
            words, names, projected[scoring], cache=cache,
        )
        passes.append(int(passed["description"][named].sum()))
    return {
        "n_rotations": N_ROTATIONS,
        "seed": 11,
        "mean_median_scoring_abs_r": float(np.mean(medians)),
        "mean_named_top20_overlap": float(np.mean(overlaps)),
        "mean_named_description_pass": float(np.mean(passes)),
        "max_named_description_pass": int(np.max(passes)),
    }


def _name_test(kstar, space, scoring_idx, words, names, scoring_scores, cache=None):
    held = space[scoring_idx]
    index = {word: row for row, word in enumerate(words)}
    scoring_pos = {int(row): pos for pos, row in enumerate(scoring_idx)}
    axis_pos, axis_neg = kstar._axis_contrasts(scoring_scores, 20, np.random.default_rng(5))
    if cache is None:
        print("    random-direction null", flush=True)
        random_pos, random_neg = kstar._random_contrasts(held, N_RANDOM, 20, np.random.default_rng(1))
        cache = {}
        for field in ("label", "description"):
            vectors, bans = kstar._embeddings(names, field, index, space, scoring_pos)
            cosine = kstar._row_cosine(vectors, held)
            null = np.vstack(
                [
                    kstar.pairwise_auc(cosine[i][random_pos], cosine[i][random_neg])
                    for i in range(len(names["axes"]))
                ]
            )
            cache[field] = {"bans": bans, "cosine": cosine, "null": null}
    passes = {}
    for field in ("label", "description"):
        cosine = cache[field]["cosine"]
        bans = cache[field]["bans"]
        observed = np.array(
            [
                kstar._auc_excluding(cosine[i], axis_pos[:, i], axis_neg[:, i], bans[i])
                for i in range(len(names["axes"]))
            ]
        )
        shuffle = np.vstack(
            [
                [
                    kstar._auc_excluding(cosine[i], axis_pos[:, j], axis_neg[:, j], bans[i])
                    for j in range(scoring_scores.shape[1])
                ]
                for i in range(len(names["axes"]))
            ]
        )
        p_shuffle = kstar._exact_row_p(shuffle)
        p_random = np.ones(len(observed))
        for i in np.flatnonzero(np.isfinite(observed)):
            p_random[i] = (1 + np.count_nonzero(cache[field]["null"][i] >= observed[i])) / (N_RANDOM + 1)
        passes[field] = kstar.benjamini_hochberg(p_random) & kstar.benjamini_hochberg(p_shuffle) & np.isfinite(observed)
    return passes, cache


def _correlations(reference, other) -> np.ndarray:
    left = reference - reference.mean(axis=0)
    right = other - other.mean(axis=0)
    denom = np.linalg.norm(left, axis=0) * np.linalg.norm(right, axis=0)
    return (left * right).sum(axis=0) / np.maximum(denom, 1e-12)


def _overlap(reference, other, k: int) -> np.ndarray:
    overlaps = np.empty(reference.shape[1])
    for axis in range(reference.shape[1]):
        left = set(np.argsort(-reference[:, axis], kind="mergesort")[:k].tolist())
        right = set(np.argsort(-other[:, axis], kind="mergesort")[:k].tolist())
        overlaps[axis] = len(left & right) / k
    return overlaps


def _svg(path: Path, models: dict) -> None:
    rows = []
    for name, payload in models.items():
        summary = payload["summary"]
        rows.append((f"{name} round 4", summary["round4_median_matched_abs_r"]))
        rows.append((f"{name} aligned", summary["after_scoring_median_abs_r"]))
        rows.append((f"{name} random R", summary["rotation_baseline"]["mean_median_scoring_abs_r"]))
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="640" height="260">', '<rect width="100%" height="100%" fill="white"/>']
    for i, (label, value) in enumerate(rows):
        y = 16 + i * 40
        parts.append(f'<text x="8" y="{y + 18}" font-size="14" font-family="sans-serif">{label}</text>')
        parts.append(f'<rect x="180" y="{y}" width="{360 * max(value, 0):.1f}" height="24" fill="#246"/>')
        parts.append(f'<text x="550" y="{y + 16}" font-size="14" font-family="sans-serif">{value:.3f}</text>')
    parts.append("</svg>")
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def _kstar():
    spec = importlib.util.spec_from_file_location("kstar_score", ROOT / "scripts" / "06_kstar_score.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["kstar_score"] = module
    spec.loader.exec_module(module)
    return module


def _shared():
    cache = ROOT / "results" / "round4" / "shared_order.npy"
    shared = np.load(ROOT / "results" / "round4" / "shared.npz")
    bundle, words, centered = _glove()
    if cache.is_file():
        order = np.load(cache)
    else:
        order = np.asarray(_match_rows(centered, shared["glove"]), dtype=np.int64)
        np.save(cache, order)
    return [words[int(i)] for i in order], shared


def _match_rows(haystack: np.ndarray, needles: np.ndarray) -> list[int]:
    flat = np.ascontiguousarray(haystack)
    item = flat.shape[1] * flat.dtype.itemsize
    void = flat.view(np.dtype((np.void, item))).ravel()
    index = {bytes(row): i for i, row in enumerate(void)}
    wanted = np.ascontiguousarray(needles).view(np.dtype((np.void, item))).ravel()
    return [index[bytes(row)] for row in wanted]


def _glove():
    pilot = ROOT / "results" / "pilot"
    bundle = np.load(pilot / "fit.npz")
    words = json.loads((pilot / "words.json").read_text(encoding="utf-8"))
    centered = bundle["vectors"].astype(np.float64) - bundle["mean"].astype(np.float64)
    return bundle, words, centered


if __name__ == "__main__":
    raise SystemExit(main())
