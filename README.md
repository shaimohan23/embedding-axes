# embedding-axes

Static word embeddings (GloVe, word2vec, fastText) are about 50–300 dimensional, and the space is rotation-invariant: a raw coordinate axis is not a meaning. This project looks for a basis whose directions can be described in plain English (concrete vs abstract, valence, size), names each direction with a language model, and checks those names against held-out words, random-direction controls, and a word-intrusion test.

## Research question

How much of a static embedding space can be written down as English contrasts, and which of those contrasts are shared across embedding models?

## The gap

Pieces of this exist. Sparse and overcomplete embeddings (NNSE, SPINE, Word2Sense), rotated axes (Densifier, DensRay, Park et al. 2017), ICA geometry (Yamagiwa et al.), ICA plus an intruder test (Musil & Mareček 2024), LLM names for ICA axes (Musil & Mareček; Sato et al.), polar axes defined in advance (SemAxis, POLAR, semantic projection), and regressions onto human norms. The gap this repository is built to close is the whole pipeline in one place: discover axes, name them automatically, test that the name predicts held-out words against random directions and a word-intrusion test, check stability across seeds and models, and report how much of the space the names cover. The reading list is `docs/literature.md`. Working notes from the review are `docs/notes.md`. The experiment plan is `docs/experiments.md`.

## Experiments

1. **Name every axis, then test the names.** Fit three bases (FastICA, varimax rotation of PCA, sparse dictionary learning) on GloVe, word2vec, and fastText. An LLM names each axis from its top and bottom words. Score the name on held-out words against random directions, run a word-intrusion test, and match axes across seeds.
2. **How much of the space English can say.** Keep the axes that pass. As more of them are added, measure how much similarity, analogy, and nearest-neighbour behaviour they reproduce, against random directions and against PCA. This is the headline result.
3. **Shared English axes.** Align named axes across word2vec, GloVe, fastText, and an open model's input embeddings.

Human norms (Brysbaert concreteness, Warriner valence/arousal/dominance, Lancaster sensorimotor norms, Binder features) are a separate check. Herasimchyk et al. 2025 show that a norm regression can look successful on random targets, so random-direction and shuffled-target controls are part of the analysis, not an optional extra.

Early pilot target: CogSci 2027 (submissions November 20, 2026 – February 1, 2027; meeting in Bilbao, July 28–31, 2027). Those dates were checked on December 9, 2026; recheck the society page before submitting. Other venue dates from the same check are in `docs/literature.md`.

## Repository layout

```
embaxes/          package: data, bases, naming, validate, norms
scripts/          runnable experiment steps
tests/            unit tests on synthetic data
docs/             experiments, literature, notes
tools/            arXiv helpers (arx.py, abs.py)
data/             downloaded embeddings (gitignored)
results/          script output (gitignored)
```

## Quickstart

Python 3.11 or newer. Either pip or uv:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

```bash
uv venv && uv pip install -e ".[dev]"
```

The unit tests use synthetic arrays. They do not download embeddings.

## First script

```bash
python scripts/01_glove_ica_topwords.py
```

This loads GloVe 6B 300d, keeps the first 50,000 words (the most frequent tokens in that file), fits FastICA with 300 components and seed 0, and writes the top 10 and bottom 10 words of every component to `results/`. The official zip is about 862 MB; the 300d text file inside it is about 1.0 GB. FastICA on 50,000 × 300 is the slow step. The Stanford URL is tried first, then a Hugging Face mirror of the same zip.

The script does not name axes and does not claim that a pole is interpretable. Sign and component order are arbitrary. Word vectors are not L2-normalized; centering and whitening are the ones inside scikit-learn's FastICA. The iteration cap defaults to 500. On scikit-learn 1.10, seed 0 reached the tolerance at iteration 213; the library default of 200 stopped short.

## Filtered pilot

```bash
python scripts/02_fit_filtered_bases.py
python scripts/03_score_names.py
```

Script 02 keeps common English words (wordfreq zipf, target 20–40k), mean-centers them, and fits ICA and varimax-PCA. Script 03 scores names that were written from the naming-split top words only. The protocol and the pilot numbers are in `docs/experiments.md`. `wordfreq` is a dependency.

## License

The code in this repository is MIT. See `LICENSE`. The copyright line names the contributors because no individual holder was set; replace it if you want a name on it.

Pretrained embeddings and human-norm files are not included. They keep their own upstream terms. Norm loaders only read local files; the download pages are documented in `embaxes/norms.py`.
