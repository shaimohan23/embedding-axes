# Experiments

Plan for the interpretable-basis pipeline. Nothing in this file is a result. Thresholds marked "proposed" should be frozen before the run they govern, and then left alone.

Recommended start: experiments 1 and 2 on GloVe 6B, 300 dimensions, first 50,000 words, on a laptop. `scripts/01_glove_ica_topwords.py` is only the first dump of ICA extreme words for seed 0. Naming, held-out scoring, and the coverage curve are not implemented as scripts yet. The functions they need are in the package and covered by unit tests on synthetic data.

## Question

Embedding geometry is defined up to rotation, so a coordinate of a GloVe or word2vec matrix is not a feature a person can name. The question is how much of that space can be replaced by directions that have stable English names, and how much of ordinary embedding behaviour those directions still carry.

## What a positive result has to include

A named axis counts only if the name, produced from one set of words, predicts where held-out words fall, and does so beyond random directions in the same space. The same axis has to survive a word-intrusion test, and a second seed has to recover it up to sign and order. Coverage is a curve, not a single percentage: behaviour recovered as named axes are added, set next to the same curve for PCA and for random directions.

## Shared decisions already coded

- The vocabulary cap keeps the first N rows. GloVe 6B, Google News word2vec, and fastText wiki-news are frequency-sorted, so this is the most frequent tokens. Function words and punctuation stay.
- `embaxes.bases.fit_ica` does not L2-normalize words. Centering and whitening are sklearn's FastICA defaults (`whiten="unit-variance"`, logcosh, parallel updates). Normalization and all-but-the-top are a later comparison, not the default.
- Axis sign and order are arbitrary. `embaxes.validate.match_components` matches two bases with the Hungarian algorithm on absolute cosine.
- The namer reads its key from the environment (`embaxes.naming.OpenAIChatProvider`). A local model can use `FunctionProvider`. No key is written into the source.
- Human-norm files are loaded from disk only (`embaxes.norms`).

## Experiment 1 — Name every axis, then test the names

**Data.** GloVe 6B 300d, Google News word2vec 300d, fastText wiki-news 300d. Each uses the first 50,000 words. Loaders: `ensure_glove_6b`, `ensure_word2vec_google_news`, `ensure_fasttext_wiki_news`.

**Bases, all at 300 components for the matched comparison.**

- FastICA, several seeds (`fit_ica`).
- PCA then varimax (`pca_varimax`). Varimax does not sort axes by variance.
- Sparse dictionary learning (`fit_sparse_dictionary`), 300 atoms. An overcomplete dictionary is a separate setting, not the first comparison.

**Split.** `train_test_split_indices` on the vocabulary, proposed 50/50. Fit the basis on the training rows only. Take top and bottom words with `extreme_words` on the training projections (proposed k = 10). Name from those words only, scores not shown to the model.

**Held-out score.** A judge rates held-out words on the named contrast. `score_held_out` is the absolute Pearson correlation between those ratings and the projection. The direction is not refit on the test words. `random_direction_baseline` gives the null for that same test fold. `compare_to_baseline` reports the fraction of nulls the real score beats, and a z-score.

The rating step is a model call. It is not run by the scaffold, and it costs money, so it stays outside the unit tests.

**Word intrusion.** `build_intrusion_item` builds a set of `n_top - 1` high-end words plus one intruder from the low end (Chang et al. 2009). Chance for a 5-word set is 0.2. `intrusion_accuracy` scores a judge's answers. Do not score the intruder with the same projection that built the item; that test cannot fail. `guess_intruder_by_cohesion` is a different number: it picks the item with the lowest mean cosine to the others in the original embedding space. Report it as a heuristic, separate from the judge.

**Seed stability.** Fit the same basis at two seeds. `match_components` returns the matched absolute cosines. Report the mean and the distribution, not a single "stable / not" cut, until a cut is frozen. Proposed description cut, not yet frozen: share of axes with matched absolute cosine at least 0.8.

**Proposed pass rule, not yet frozen.** An axis passes when its held-out absolute correlation beats 95% of random directions on the same fold, and the intrusion judge is above chance on that axis's items. Freeze the percentile, the number of random directions, the number of intrusion items, and the judge before looking at the full table.

## Experiment 2 — How much meaning can be said in English

This is the headline. It uses only axes that passed experiment 1, ordered by their held-out score.

For a prefix of k axes, project the vocabulary onto those k directions and measure:

- **Similarity.** Spearman correlation between pairwise cosines in the original space and pairwise cosines in the k-dimensional coordinates, on a fixed sample of words (proposed: 1,000 words, all pairs). All 50,000 × 50,000 pairs are unnecessary.
- **Analogy.** 3CosAdd accuracy on a public analogy set (Google analogies or BATS), restricted to words inside the vocabulary.
- **Neighbours.** For a fixed sample of query words, the overlap of the 10 nearest neighbours in the original space and in the k-dimensional space.

Two comparison curves, same k, same queries:

- The first k principal components, in variance order.
- k random orthonormal directions, redrawn enough times to show a band.

Also report the pass rate from experiment 1: how many axes were nameable under the frozen rule. The curve and the pass rate together are the coverage claim. A single percentage without the baselines is not.

The reconstruction metrics are not coded yet. Experiment 1's outputs are the input.

## Experiment 3 — Universal English axes across models

Models: word2vec Google News, GloVe 6B, fastText wiki-news, and the input embedding matrix of one open language model (a small model whose embedding matrix can be read locally). The language-model loader is not in the scaffold.

On the intersection of the vocabularies, align each space to one reference (proposed: GloVe) with orthogonal Procrustes. `scipy.linalg.orthogonal_procrustes` does this; there is no wrapper yet.

Then match named axes with `match_components`. Report geometric match and name agreement separately. A high cosine with two unrelated names, or the same name with a low cosine, should both stay visible. Repeat the seed-stability match inside each model before calling an axis shared.

## Human norms, with the random controls required

Loaders, local files only:

| Norm | Function | Where to get it |
| --- | --- | --- |
| Brysbaert concreteness | `load_brysbaert` | Supplementary file of doi:10.3758/s13428-013-0403-5 |
| Warriner valence, arousal, dominance | `load_warriner` | Supplementary file of doi:10.3758/s13428-012-0314-x |
| Lancaster sensorimotor norms | `load_lancaster` | https://osf.io/7emr6/ |
| Binder features | `load_binder` | https://www.neuro.mcw.edu/index.php/resources/brain-based-semantic-representations/ |

Column names the loaders accept are documented on those functions. Export Excel releases to CSV first.

**Analysis.** Name axes without looking at the norms. Then, for each norm dimension, score the named axes with `score_held_out` and compare to `random_direction_baseline` and `shuffled_target_baseline`. The shuffle keeps the target's values and breaks the pairing with words. Herasimchyk et al. 2025 (Prediction is not explanation) is the reason this control is mandatory: a regression onto norm-like numbers can succeed when the target is not a real feature.

Do not choose the axis by searching for the one that correlates with concreteness and then describe it as the concreteness direction. That correlation is biased by the search. A best-aligned axis may be reported only as a secondary, clearly labeled check, with both random controls.

## Practical order

1. Seed-0 ICA extreme words on GloVe 6B 300d, top 50,000. The script for this exists. Its iteration cap is 500 because, on scikit-learn 1.10, this fit reached tolerance at iteration 213.
2. Two more ICA seeds, then varimax and the sparse dictionary, same data. Stability via `match_components`.
3. Name the axes and run the held-out and intrusion tests (experiment 1).
4. The coverage curves (experiment 2) on the axes that pass.
5. The other embedding models, then Procrustes and the shared-axis table (experiment 3).
6. Norms last, as a check on names that already exist.

## Pilot

CogSci 2027 is the early target. The submission window checked on December 9, 2026 runs from November 20, 2026 through February 1, 2027, for the meeting in Bilbao on July 28–31, 2027. Recheck https://cognitivesciencesociety.org/submissions/ before submitting. A laptop-scale GloVe version of experiments 1 and 2 is the piece that has to exist for that deadline. Experiments on the other models can follow if that core is solid.

### Filtered GloVe pilot protocol

`scripts/02_fit_filtered_bases.py` keeps lowercase ASCII tokens of length at least 2, including an internal apostrophe or hyphen, and drops everything else (digits, URLs, emails, phone numbers, uppercase rows). Tokens must also sit at or above a wordfreq English zipf floor of 3. If that floor keeps more than 40,000 words, the smallest higher cutoff in steps of 0.25 whose count is between 20,000 and 40,000 is used.

The kept vectors are mean-centered. FastICA (300 components, seed 0, tolerance 1e-4, at least 500 iterations) and a varimax rotation of the full PCA are fit on that matrix. A random 50/50 split of the words, seed 0, is the naming half and the scoring half. Each component is signed so its skew on the naming half is positive, and the name is written from the 20 highest naming-half words only.

The pilot names are written by the agent from those lists, before any score is computed. No labeling API is called. The lists are `docs/naming_words_ica_pilot.json` and `docs/naming_words_varimax_pilot.json`. The names are `docs/axis_names_ica_pilot.json` and `docs/axis_names_varimax_pilot.json`, and each names file records the sha256 of the list it was written from.

`scripts/03_score_names.py` then embeds each label as the average of its content words in the centered GloVe space, dropping stopwords and any held-out row whose word appears in the label. It records whether that vector's signed projection ranks its own axis first or in the top 5, the correlation between label-word cosines and held-out axis scores, a 10,000-draw random-direction null, and an exact shuffled-name p-value against the other 299 axes. Nameable means both p-values survive Benjamini-Hochberg FDR at 0.05. The shuffled-name p-value cannot fall below 1/300, so a Bonferroni cutoff of 0.05/300 is not attainable for that null. A label-cosine intrusion check (4 top held-out words plus one low word; chance 0.2) is reported alongside, not inside the nameable rule.

The names are committed before `scripts/03_score_names.py` is run. The counts from that scoring run are added to this file afterward.
