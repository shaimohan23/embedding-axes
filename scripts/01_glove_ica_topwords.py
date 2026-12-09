#!/usr/bin/env python3
"""Fit FastICA to GloVe 6B and write the extreme words of each component.

This is the first runnable step of experiment 1 (docs/experiments.md). It does
not name axes and it does not validate them. One seed is not a stability result.
Component order and sign are arbitrary.

The first run downloads the GloVe 6B zip (about 862 MB) if it is not already
under data/, then reads the 300d file. FastICA on 50,000 x 300 is the slow step.

The iteration cap defaults to 500. With seed 0 and tol 1e-4, scikit-learn 1.10
reached that tolerance at iteration 213 on this GloVe setup, so the library
default of 200 stopped short of convergence.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sklearn.exceptions import ConvergenceWarning

from embaxes import __version__
from embaxes.bases import fit_ica
from embaxes.data import ensure_glove_6b, load_text_embeddings
from embaxes.naming import extreme_words


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dim", type=int, default=300)
    parser.add_argument("--vocab-cap", type=int, default=50_000)
    parser.add_argument("--n-components", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--k", type=int, default=10, help="words to keep at each pole")
    parser.add_argument("--max-iter", type=int, default=500)
    parser.add_argument("--tol", type=float, default=1e-4)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--print-components", type=int, default=3, help="how many components to print")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.results_dir.mkdir(parents=True, exist_ok=True)
    print("resolving GloVe 6B", flush=True)
    path = ensure_glove_6b(dim=args.dim, cache_dir=args.data_dir)
    print(f"loading {path} (first {args.vocab_cap} words)", flush=True)
    started = time.perf_counter()
    embeddings = load_text_embeddings(
        path,
        vocab_cap=args.vocab_cap,
        expected_dim=args.dim,
        source=f"glove.6B.{args.dim}d",
    )
    load_sec = time.perf_counter() - started
    print(
        f"loaded {len(embeddings)} words, dim {embeddings.dim}, "
        f"first={embeddings.words[0]!r}, load_sec={load_sec:.1f}",
        flush=True,
    )
    print(
        f"fitting FastICA n_components={args.n_components} seed={args.seed} "
        f"max_iter={args.max_iter} tol={args.tol}",
        flush=True,
    )
    started = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        sources, model = fit_ica(
            embeddings.vectors,
            n_components=args.n_components,
            random_state=args.seed,
            max_iter=args.max_iter,
            tol=args.tol,
        )
    fit_sec = time.perf_counter() - started
    converged = not any(issubclass(item.category, ConvergenceWarning) for item in caught)
    n_iter = int(getattr(model, "n_iter_", -1))
    print(f"ica finished in {fit_sec:.1f}s, n_iter={n_iter}, converged={converged}", flush=True)

    extremes = extreme_words(embeddings.words, sources, k=args.k)
    stem = f"glove6B_{args.dim}d_top{args.vocab_cap}_ica{args.n_components}"
    text_path = args.results_dir / f"{stem}_topbottom.txt"
    tsv_path = args.results_dir / f"{stem}_topbottom.tsv"
    meta_path = args.results_dir / f"{stem}_meta.json"
    header = [
        "embaxes GloVe 6B FastICA extreme words",
        "This file is a dump of one fit. It is not a validated naming result.",
        f"source_file: {path}",
        f"vocab_cap: {args.vocab_cap}",
        f"n_words: {len(embeddings)}",
        f"dim: {embeddings.dim}",
        f"n_components: {args.n_components}",
        f"seed: {args.seed}",
        f"max_iter: {args.max_iter}",
        f"tol: {args.tol}",
        f"n_iter: {n_iter}",
        f"converged: {str(converged).lower()}",
        f"load_sec: {load_sec:.3f}",
        f"fit_sec: {fit_sec:.3f}",
        "preprocessing: FastICA centers and whitens. Word vectors were not L2-normalized.",
        "poles: top = highest projection, bottom = lowest. Sign and order are arbitrary.",
    ]
    _write_text(text_path, header, extremes)
    _write_tsv(tsv_path, extremes)
    meta = {
        "package_version": __version__,
        "sklearn_version": _sklearn_version(),
        "numpy_version": _numpy_version(),
        "source_file": str(path),
        "source_bytes": path.stat().st_size,
        "vocab_cap": args.vocab_cap,
        "n_words": len(embeddings),
        "dim": embeddings.dim,
        "first_word": embeddings.words[0],
        "last_word": embeddings.words[-1],
        "n_components": args.n_components,
        "seed": args.seed,
        "k": args.k,
        "max_iter": args.max_iter,
        "tol": args.tol,
        "n_iter": n_iter,
        "converged": converged,
        "load_sec": round(load_sec, 3),
        "fit_sec": round(fit_sec, 3),
        "preprocessing": "FastICA centers and whitens. Word vectors were not L2-normalized.",
        "text": str(text_path),
        "tsv": str(tsv_path),
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {text_path}", flush=True)
    print(f"wrote {tsv_path}", flush=True)
    print(f"wrote {meta_path}", flush=True)
    n_print = min(args.print_components, len(extremes))
    for axis in extremes[:n_print]:
        print(_format_axis(axis), flush=True)
    return 0


def _write_text(path: Path, header: list[str], extremes) -> None:
    lines = [f"# {line}" for line in header]
    lines.append("")
    for axis in extremes:
        lines.append(_format_axis(axis))
        lines.append("")
    path.write_text("\n".join(lines))


def _write_tsv(path: Path, extremes) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["component", "pole", "rank", "word", "projection"])
        for axis in extremes:
            for rank, (word, score) in enumerate(axis.top, start=1):
                writer.writerow([axis.index, "top", rank, word, f"{score:.6f}"])
            for rank, (word, score) in enumerate(axis.bottom, start=1):
                writer.writerow([axis.index, "bottom", rank, word, f"{score:.6f}"])


def _format_axis(axis) -> str:
    def side(pairs) -> str:
        return ", ".join(f"{word} ({score:.3f})" for word, score in pairs)

    return f"component {axis.index}\n  top:    {side(axis.top)}\n  bottom: {side(axis.bottom)}"


def _sklearn_version() -> str:
    import sklearn

    return sklearn.__version__


def _numpy_version() -> str:
    import numpy

    return numpy.__version__


if __name__ == "__main__":
    raise SystemExit(main())
