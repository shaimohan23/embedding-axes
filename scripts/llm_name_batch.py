#!/usr/bin/env python3
"""Prepare and, once a key exists, run one Anthropic batch of naming prompts.

Commands
--------
prepare
    Write ``data/results/llm_prompts.jsonl`` from naming-half words only.
dry-run
    Print the request count and the cost estimate. No network.
submit
    Send requests that are not already cached. Requires ``ANTHROPIC_API_KEY``.
finish
    When the batch has ended, write names, then score them.
    ``--names-only`` stops after the names file so it can be committed first.
score
    Score the names files already on disk. Does not call the API.

The command to run once a key exists is ``submit``. After the batch ends,
``finish`` is the single command that writes names and then runs the
naming test, the norm comparisons, and the figure.
"""

from __future__ import annotations

import argparse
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
from embaxes.llm_batch import (
    DEFAULT_MODEL,
    EXPECTED_INTRUSION_OUTPUT_TOKENS,
    EXPECTED_NAME_OUTPUT_TOKENS,
    INTRUSION_SYSTEM,
    NAMING_SYSTEM,
    AnthropicBatchClient,
    build_requests,
    choose_axes_per_request,
    collect,
    estimate_prepared,
    estimate_tokens,
    intrusion_answer,
    intrusion_from_cache,
    intrusion_user,
    load_records,
    name_user,
    names_from_cache,
    submit_missing,
    write_jsonl,
)
from embaxes.naming import extreme_words, naming_word_blob, sha256_text
from embaxes.norms import load_brysbaert, load_lancaster, load_warriner
from embaxes.validate import build_intrusion_item, max_abs_pearson_of_rotation

PROMPTS = ROOT / "data" / "results" / "llm_prompts.jsonl"
WORD_LISTS = ROOT / "data" / "results" / "llm_naming_words.json"
CACHE = ROOT / "results" / "llm_batch"
N_INTRUSION = 4
INTRUSION_SEED = 12
SET_ORDER = ("glove_k50", "glove_k200", "word2vec_k50", "fasttext_k50")


def main() -> int:
    parser = argparse.ArgumentParser(description="Batch LLM naming for embedding axes")
    parser.add_argument("command", choices=("prepare", "dry-run", "submit", "finish", "score"))
    parser.add_argument("--names-only", action="store_true")
    parser.add_argument("--model", default=None)
    args = parser.parse_args()
    if args.command == "prepare":
        return prepare(args.model or _model())
    if args.command == "dry-run":
        return dry_run()
    if args.command == "submit":
        return submit()
    if args.command == "finish":
        return finish(names_only=args.names_only)
    if args.command == "score":
        payload = score()
        out = ROOT / "data" / "results" / "llm_scores.json"
        out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        _write_figure(ROOT / "data" / "results" / "llm_scores.svg", payload)
        print(f"wrote {out}", flush=True)
        return 0
    raise SystemExit(f"unknown command {args.command}")


def prepare(model: str) -> int:
    sets = _axis_sets()
    sample = name_user([{"index": 0, "words": ["word"] * 20}])
    pack = choose_axes_per_request(
        estimate_tokens(NAMING_SYSTEM),
        estimate_tokens(sample),
        EXPECTED_NAME_OUTPUT_TOKENS,
        n_axes=sum(len(item["axes"]) for item in sets.values()),
        model=model,
    )
    rng = np.random.default_rng(INTRUSION_SEED)
    records = []
    saved_sets = {}
    for model_set in SET_ORDER:
        payload = sets[model_set]
        lists = [axis["words"] for axis in payload["axes"]]
        digest = sha256_text(naming_word_blob(lists))
        saved_sets[model_set] = {
            "k": payload["k"],
            "sha256": digest,
            "source": payload["source"],
            "axes": payload["axes"],
        }
        records.extend(
            build_requests(
                "name",
                model_set,
                payload["axes"],
                NAMING_SYSTEM,
                name_user,
                None,
                pack,
                model,
                max_tokens_per_axis=200,
            )
        )
        intrusion_axes = _intrusion_axes(payload, rng)
        records.extend(
            build_requests(
                "intrusion",
                model_set,
                intrusion_axes,
                INTRUSION_SYSTEM,
                intrusion_user,
                intrusion_answer,
                pack,
                model,
                max_tokens_per_axis=80,
            )
        )
    write_jsonl(PROMPTS, records)
    WORD_LISTS.write_text(
        json.dumps({"model": model, "axes_per_request": pack, "sets": saved_sets}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {len(records)} requests, pack {pack}, {PROMPTS}", flush=True)
    return 0


def dry_run() -> int:
    records = load_records(PROMPTS)
    estimate = estimate_prepared(records)
    one = _one_axis_cost(records)
    print(f"model {estimate.model}")
    print(f"requests {estimate.n_requests}")
    print(f"axes {estimate.n_axes}")
    print(f"axes_per_request {estimate.axes_per_request}")
    print(f"input_tokens {estimate.input_tokens}")
    print(f"expected_output_tokens {estimate.expected_output_tokens}")
    print(f"max_output_tokens {estimate.max_output_tokens}")
    print(f"shared_system_cacheable {estimate.cacheable}")
    print(f"usd_nocache_expected {estimate.usd_nocache_expected:.4f}")
    print(f"usd_nocache_at_max_output {estimate.usd_nocache_at_max_output:.4f}")
    print(f"usd_cache70_expected {estimate.usd_cache70_expected:.4f}")
    print(f"usd_if_one_axis_per_request {one:.4f}")
    return 0


def submit() -> int:
    records = load_records(PROMPTS)
    result = submit_missing(AnthropicBatchClient(), records, CACHE)
    print(json.dumps(result), flush=True)
    return 0


def finish(names_only: bool = False, client=None, scorer=None) -> int:
    """Collect results, write names, then score. A waiting batch does not score."""

    records = load_records(PROMPTS)
    client = AnthropicBatchClient() if client is None else client
    status = collect(client, CACHE)
    print(json.dumps(status), flush=True)
    if status.get("processing_status") not in {None, "ended"} and status.get("action") == "waiting":
        return 0
    grouped = names_from_cache(records, CACHE)
    intrusion = intrusion_from_cache(records, CACHE)
    _write_names(grouped)
    if names_only:
        print("wrote names; scoring not run", flush=True)
        return 0
    scorer = score if scorer is None else scorer
    payload = scorer(intrusion)
    out = ROOT / "data" / "results" / "llm_scores.json"
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    _write_figure(ROOT / "data" / "results" / "llm_scores.svg", payload)
    print(f"wrote {out}", flush=True)
    return 0


def score(intrusion: dict | None = None) -> dict:
    """Score names already written to disk. This does not call an API."""

    if intrusion is None:
        intrusion = intrusion_from_cache(load_records(PROMPTS), CACHE)
    kstar = _kstar()
    lists = json.loads(WORD_LISTS.read_text(encoding="utf-8"))
    bundle, words, centered = _glove_matrix()
    payload = {"intrusion": intrusion, "sets": {}}
    for model_set, spec in (
        ("glove_k50", 50),
        ("glove_k200", 200),
    ):
        names = _load_names(model_set, lists)
        model = joblib.load(ROOT / "results" / "round3" / f"ica_k{spec}_seed0.joblib")
        naming_idx = bundle["naming_idx"].astype(np.int64)
        scoring_idx = bundle["scoring_idx"].astype(np.int64)
        _oriented, signs, _skew = orient_by_positive_skew(model.transform(centered[naming_idx]))
        scoring_scores = model.transform(centered[scoring_idx]) * signs
        payload["sets"][model_set] = _score_matrix(
            kstar, centered, words, scoring_idx, scoring_scores, names
        )
    shared_words, shared = _shared()
    n_naming = int(json.loads((ROOT / "results" / "round4" / "shared.json").read_text())["n_shared_naming"])
    scoring_idx = np.arange(n_naming, len(shared_words))
    for model_set, matrix_key in (("word2vec_k50", "word2vec"), ("fasttext_k50", "fasttext")):
        names = _load_names(model_set, lists)
        raw = shared[matrix_key]
        centered_model = raw - raw[:n_naming].mean(axis=0)
        model = joblib.load(ROOT / "results" / "round4" / f"{matrix_key}_k50_seed0.joblib")
        _oriented, signs, _skew = orient_by_positive_skew(model.transform(centered_model[:n_naming]))
        scoring_scores = model.transform(centered_model[n_naming:]) * signs
        payload["sets"][model_set] = _score_matrix(
            kstar, centered_model, shared_words, scoring_idx, scoring_scores, names
        )
    return payload


def _score_matrix(kstar, centered, words, scoring_idx, scoring_scores, names) -> dict:
    contrast = kstar._contrast(centered, scoring_idx, words, names, scoring_scores)
    named = np.array([axis["label"] != "unclear" for axis in names["axes"]])
    return {
        "n_axes": len(names["axes"]),
        "n_named": int(named.sum()),
        "n_label_pass": int(contrast["label_pass"].sum()),
        "n_description_pass": int(contrast["description_pass"].sum()),
        "n_named_description_pass": int((contrast["description_pass"] & named).sum()),
        "contrast": contrast["summary"],
        "norms": _norms(scoring_scores, words, scoring_idx, names),
    }


def _norms(scoring_scores, words, scoring_idx, names) -> list:
    index = {words[int(row)]: pos for pos, row in enumerate(np.asarray(scoring_idx))}
    labels = [axis["label"] for axis in names["axes"]]
    lancaster = load_lancaster(ROOT / "data" / "norms" / "lancaster.csv")
    senses = list(next(iter(lancaster.values())).keys())
    tables = [
        ("brysbaert_concreteness", load_brysbaert(ROOT / "data" / "norms" / "brysbaert_concreteness.csv")),
        ("warriner_valence", {word: row["valence"] for word, row in load_warriner(ROOT / "data" / "norms" / "BRM-emot-submit.csv").items()}),
        ("warriner_dominance", {word: row["dominance"] for word, row in load_warriner(ROOT / "data" / "norms" / "BRM-emot-submit.csv").items()}),
    ]
    for sense in senses:
        tables.append((f"lancaster_{sense}", {word: row[sense] for word, row in lancaster.items()}))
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
        if len(rows) < 3:
            continue
        sub = scoring_scores[np.asarray(rows)]
        target = np.asarray(values, dtype=np.float64)
        signed = _pearson(sub, target)
        best = int(np.nanargmax(np.abs(signed)))
        observed = float(abs(signed[best]))
        null = np.empty(300)
        for draw in range(300):
            rotation, _ = np.linalg.qr(rng.normal(size=(sub.shape[1], sub.shape[1])))
            null[draw] = max_abs_pearson_of_rotation(sub, target, rotation)
        results.append(
            {
                "norm": name,
                "n": int(len(rows)),
                "best_axis": best,
                "best_axis_label": labels[best],
                "best_signed_r": float(signed[best]),
                "rotation_null_p": float((1 + np.count_nonzero(null >= observed)) / 301),
            }
        )
    return results


def _write_names(grouped: dict[str, list[dict]]) -> None:
    lists = json.loads(WORD_LISTS.read_text(encoding="utf-8"))
    for model_set, axes in grouped.items():
        spec = lists["sets"][model_set]
        if [axis["index"] for axis in axes] != [axis["index"] for axis in spec["axes"]]:
            raise SystemExit(f"{model_set} names do not cover the prepared axes")
        payload = {
            "k": spec["k"],
            "model_set": model_set,
            "author": "anthropic",
            "model": lists["model"],
            "written_before_scoring": True,
            "naming_words_sha256": spec["sha256"],
            "n_unclear": sum(axis["label"] == "unclear" for axis in axes),
            "axes": axes,
        }
        text = json.dumps(payload, indent=2) + "\n"
        for folder in (ROOT / "docs", ROOT / "data" / "results"):
            folder.mkdir(parents=True, exist_ok=True)
            (folder / f"llm_names_{model_set}.json").write_text(text, encoding="utf-8")
        print(f"wrote names for {model_set}", flush=True)


def _load_names(model_set: str, lists: dict) -> dict:
    path = ROOT / "docs" / f"llm_names_{model_set}.json"
    names = json.loads(path.read_text(encoding="utf-8"))
    spec = lists["sets"][model_set]
    digest = sha256_text(naming_word_blob([axis["words"] for axis in spec["axes"]]))
    if names.get("naming_words_sha256") != digest or spec["sha256"] != digest:
        raise SystemExit(f"{model_set} names do not match the naming-half word list")
    return names


def _axis_sets() -> dict:
    glove_words, glove_centered, naming_idx = _glove_naming()
    sets = {}
    for key, k, doc in (
        ("glove_k50", 50, ROOT / "docs" / "k50_naming_words.json"),
        ("glove_k200", 200, ROOT / "docs" / "kstar_naming_words.json"),
    ):
        model = joblib.load(ROOT / "results" / "round3" / f"ica_k{k}_seed0.joblib")
        oriented, _signs, _skew = orient_by_positive_skew(model.transform(glove_centered[naming_idx]))
        computed = _top_lists(glove_words, oriented)
        committed = [axis["words"] for axis in json.loads(doc.read_text(encoding="utf-8"))["axes"]]
        if computed != committed:
            raise SystemExit(f"{key} top words do not match {doc.name}")
        sets[key] = {
            "k": k,
            "source": doc.name,
            "words": glove_words,
            "scores": oriented,
            "axes": [{"index": i, "words": words} for i, words in enumerate(computed)],
        }
    shared_words, shared = _shared()
    n_naming = int(json.loads((ROOT / "results" / "round4" / "shared.json").read_text())["n_shared_naming"])
    naming_words = shared_words[:n_naming]
    for key, matrix_key in (("word2vec_k50", "word2vec"), ("fasttext_k50", "fasttext")):
        raw = shared[matrix_key]
        centered = raw - raw[:n_naming].mean(axis=0)
        model = joblib.load(ROOT / "results" / "round4" / f"{matrix_key}_k50_seed0.joblib")
        oriented, _signs, _skew = orient_by_positive_skew(model.transform(centered[:n_naming]))
        sets[key] = {
            "k": 50,
            "source": f"round-4 {matrix_key} K=50 seed 0, shared naming half",
            "words": naming_words,
            "scores": oriented,
            "axes": [{"index": i, "words": words} for i, words in enumerate(_top_lists(naming_words, oriented))],
        }
    return sets


def _intrusion_axes(payload: dict, rng: np.random.Generator) -> list[dict]:
    axes = []
    for axis in payload["axes"]:
        items = []
        column = payload["scores"][:, axis["index"]]
        for _ in range(N_INTRUSION):
            item = build_intrusion_item(payload["words"], column, n_top=5, intruder_pool=50, rng=rng, axis=axis["index"])
            items.append({"words": list(item.words), "intruder": item.intruder})
        axes.append({"index": axis["index"], "items": items})
    return axes


def _top_lists(words, scores) -> list[list[str]]:
    return [[word for word, _score in axis.top] for axis in extreme_words(words, scores, k=20)]


def _one_axis_cost(records: list[dict]) -> float:
    from embaxes.llm_batch import _nocache_cost

    name_rows = [row for row in records if row["task"] == "name"]
    system = estimate_tokens(name_rows[0]["params"]["system"])
    user = sum(estimate_tokens(row["params"]["messages"][0]["content"]) for row in name_rows)
    n_axes = sum(len(row["axes"]) for row in name_rows)
    per_user = user / n_axes
    naming = _nocache_cost(system, per_user, EXPECTED_NAME_OUTPUT_TOKENS, n_axes, 1, name_rows[0]["params"]["model"])
    intrusion_rows = [row for row in records if row["task"] == "intrusion"]
    system_i = estimate_tokens(intrusion_rows[0]["params"]["system"])
    user_i = sum(estimate_tokens(row["params"]["messages"][0]["content"]) for row in intrusion_rows)
    n_i = sum(len(row["axes"]) for row in intrusion_rows)
    intrusion = _nocache_cost(
        system_i, user_i / n_i, EXPECTED_INTRUSION_OUTPUT_TOKENS, n_i, 1, intrusion_rows[0]["params"]["model"]
    )
    return naming + intrusion


def _write_figure(path: Path, payload: dict) -> None:
    rows = []
    for model_set, result in payload["sets"].items():
        rows.append((model_set, result["n_named_description_pass"], result["n_axes"]))
    width, height, bar = 640, 40 + 36 * len(rows), 28
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="white"/>',
    ]
    for i, (label, passed, total) in enumerate(rows):
        y = 20 + i * 36
        length = 0 if total == 0 else 360 * passed / total
        parts.append(f'<text x="8" y="{y + 18}" font-size="14" font-family="sans-serif">{label}</text>')
        parts.append(f'<rect x="180" y="{y}" width="360" height="{bar}" fill="#eee"/>')
        parts.append(f'<rect x="180" y="{y}" width="{length:.1f}" height="{bar}" fill="#246"/>')
        parts.append(
            f'<text x="550" y="{y + 18}" font-size="14" font-family="sans-serif">{passed}/{total}</text>'
        )
    parts.append("</svg>")
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def _pearson(scores, target) -> np.ndarray:
    y = target - target.mean()
    centered = scores - scores.mean(axis=0)
    return (centered.T @ y) / np.maximum(np.linalg.norm(centered, axis=0) * np.linalg.norm(y), 1e-12)


def _model() -> str:
    return __import__("os").environ.get("EMBAXES_LLM_MODEL", DEFAULT_MODEL)


def _kstar():
    spec = importlib.util.spec_from_file_location("kstar_score", ROOT / "scripts" / "06_kstar_score.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _glove_matrix():
    pilot = ROOT / "results" / "pilot"
    bundle = np.load(pilot / "fit.npz")
    words = json.loads((pilot / "words.json").read_text(encoding="utf-8"))
    centered = bundle["vectors"].astype(np.float64) - bundle["mean"].astype(np.float64)
    return bundle, words, centered


def _glove_naming():
    bundle, words, centered = _glove_matrix()
    naming_idx = bundle["naming_idx"].astype(np.int64)
    return [words[int(i)] for i in naming_idx], centered, naming_idx


def _shared():
    cache = ROOT / "results" / "round4" / "shared_order.npy"
    shared = np.load(ROOT / "results" / "round4" / "shared.npz")
    bundle, words, centered = _glove_matrix()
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


if __name__ == "__main__":
    raise SystemExit(main())
