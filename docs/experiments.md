# Experiments

Plan for the interpretable-basis pipeline. The filtered GloVe pilot below is a result of one run. Thresholds marked "proposed" in the later experiments were not used for that pilot; the pilot's nameable rule was fixed in code before the scores were computed.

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

The names were committed in `b1000c4` before `scripts/03_score_names.py` was run. The pilot names were written by the agent, not by an API.

### Pilot results (12 December 2026)

One run. GloVe 6B 300d, scikit-learn 1.10.0, numpy 2.5.5, wordfreq 3.1.1. Full per-axis numbers are in `docs/pilot_scores_ica.json` and `docs/pilot_scores_varimax.json`.

**Vocabulary.** 400,001 lines scanned. 63,356 failed the lowercase-word filter, 293,332 fell below zipf 3, 29 were duplicates, and none had a bad vector. Zipf ≥ 3 left 43,284 words, above the 40,000 cap, so the pre-set rule moved the cutoff to the next step that lands in range: **zipf ≥ 3.25, 34,823 words** (from `the` through `v-battalion`). The naming/scoring split, seed 0, is 17,411 / 17,412.

**Fits.** Both bases were fit on the mean-centered 34,823 × 300 matrix. FastICA, seed 0, tolerance 1e-4, reached tolerance at iteration 134 of a 500-iteration cap (34.5 s). Replaying `transform` on the training matrix differed from the training scores by at most 4.5e-14. Varimax of the full PCA took 0.8 s; scores matched `X Cᵀ` to 2.6e-13. Skew on the naming half flipped 155 ICA axes and 151 varimax axes, so the heavy tail is the positive pole.

**Names.** Written from that positive top-20 only, then committed before scoring. 206 ICA axes received a theme and 94 were labeled `unclear`. Varimax was much less legible: 30 themes and 270 `unclear`.

**Nameable rule.** An axis is nameable when its random-direction p-value and its shuffled-name p-value both survive Benjamini-Hochberg FDR at 0.05. Random directions: 10,000 Gaussian unit vectors in the centered GloVe space, seed 1; p = (1 + count of null correlations at least as large) / 10001. Shuffled names: exact comparison with the other 299 axes; a perfect unique match has p = 1/300. That floor is above 0.05/300, so Bonferroni cannot be met on the shuffle null. Label content words that landed in the scoring half were removed before the correlation and before the intrusion items.

| | ICA | varimax-PCA |
| --- | ---: | ---: |
| Nameable, both nulls, FDR | 3 / 300 | 0 / 300 |
| Nameable, both nulls, Bonferroni | 0 / 300 | 0 / 300 |
| Random-direction p < 0.05, uncorrected | 29 | 17 |
| Random-direction FDR | 3 | 3 |
| Random-direction Bonferroni | 2 | 3 |
| Shuffled-name p = 1/300 | 130 | 2 |
| Shuffled-name p < 0.05 | 177 | 16 |
| Shuffled-name FDR | 168 | 0 |
| Median held-out correlation | 0.167 | 0.026 |
| Label projection, top-1 | 172 / 300 (57.3%) | 6 / 300 (2.0%) |
| Label projection, top-5 | 197 / 300 (65.7%) | 24 / 300 (8.0%) |
| Median projection rank (1 is best) | 1 | 131.5 |
| Label intrusion accuracy (chance 0.20, 1,500 items) | 0.755 | 0.318 |

Chance for top-1 projection is 1/300. For ICA the binding constraint on the FDR conjunction is the random-direction test (only 3 survive it), not the shuffled-name test (168 survive it). For varimax the shuffled-name FDR lets none through.

The three ICA axes that meet the rule, with the naming-split words the name was based on and the highest held-out scoring-split words:

1. **Ordinal numbers** (axis 164, r = 0.682, random p = 1/10001, shuffle p = 1/300, projection rank 1). Naming: fifty-fourth, forty-fourth, fifty-eighth, forty-third, fifty-ninth. Held-out: fifty-second, sixty-third, fifty-third, sixty-eighth, fifty-first.
2. **Durations of time** (axis 222, r = 0.540, random p = 1/10001, shuffle p = 1/300, rank 1). Naming: seven-year, six-year, nine-year, four-month, twelve-year. Held-out: six-month, eight-year, three-month, two-month, ten-year.
3. **Pleasant personalities** (axis 71, r = 0.510, random p = 2/10001, shuffle p = 1/300, rank 1). Naming: thoughtful, gracious, charming, respectful, candid. Held-out: witty, polite, considerate, gentle, dignified.

Seven further ICA axes are the next-strongest by held-out correlation. Each is the best shuffled-name match (p = 1/300) and has projection rank 1, and none passes the random-direction FDR:

4. Comparative adjectives (114, r = 0.478). Naming: smarter, smoother, richer, sweeter, taller. Held-out: thinner, non-fifa, cheaper, thicker, hotter.
5. Superheroes and monsters (126, r = 0.449). Naming: superman, monsters, avengers, x-men, evil. Held-out: gods, demon, spider-man, demons, jedi.
6. Mathematics (186, r = 0.442). Naming: integer, non-zero, non-negative, algebra, equation. Held-out: finite, vector, theorem, equations, vectors.
7. Cell biology (244, r = 0.434). Naming: receptor, enzyme, membrane, neurons, mitochondrial. Held-out: rna, protein, proteins, receptors, genes.
8. Emotions (208, r = 0.431). Naming: resentment, anger, distrust, bitterness, despair. Held-out: sadness, frustration, dissatisfaction, sorrow, hatred.
9. Infectious diseases (50, r = 0.430). Naming: influenza, ebola, flu, polio, contagious. Held-out: virus, swine, measles, hepatitis, cholera.
10. Spaceflight (226, r = 0.428). Naming: astronauts, astronaut, nasa, iss, orbit. Held-out: spacecraft, shuttle, endeavour, atlantis, mir.

Five ICA axes with the most negative held-out correlation, all labeled `unclear` before scoring. Naming-split words:

- Axis 122, r = −0.193: non-families, dossier, reckon, yep, a-international, dutch-speaking.
- Axis 192, r = −0.050: non-highly, pre-apprenticeship, sea-birds, border-style, a-advanced, double-pile.
- Axis 225, r = −0.035: non-lgbt, reduced-price, peer-reviewed, plus-minus, gram-positive, indexed.
- Axis 256, r = −0.030: inflation-adjusted, co-emperor, pseudo-random, title-winning, t-distribution, a-body.
- Axis 57, r = −0.028: p-l, non-highly, career-highs, r-pa, r-oh, owner-occupied.

**Caveats.** The bases were estimated on all 34,823 words, so a scoring-split word influenced its own coordinate. The test asks whether the name tracks those coordinates, not whether a basis fit on the naming half would recover them. The label vector is the mean of the label's content words in the centered GloVe space; `unclear` is itself one of those words, so a refusal is not a zero vector. On varimax, that single word correlated about 0.80 with two broad axes and still failed the shuffled-name test, because it was not specific to one of them. One seed, one embedding, and agent names rather than an LLM or a human rater. Projection rank and the correlation test answer different questions: 57% of ICA labels point most strongly along their own axis, while the stricter word-level correlation clears FDR for 3 axes. `non-fifa` sitting among the held-out comparatives is a reminder that the positive tail is not pure.

## Round 2 protocol

Registered before the round-2 scores were computed. The vocabulary, the seed-0 split, the seed-0 ICA scores, and the names in `b1000c4` stay fixed. Nothing is renamed. Small outputs go in `data/results/`, which is committed; the large embedding files under `data/` stay gitignored.

**A. Seed stability.** Fit FastICA on the same mean-centered matrix for seeds 1, 2, 3, and 4 (300 components, tolerance 1e-4, iteration cap 500, raised to at most 2000 only if a seed has not converged). Match unmixing directions with `match_components` (Hungarian on absolute cosine). A seed-0 axis is stable when the median of its four matched absolute cosines, against seeds 1–4, is at least 0.9. Also report the distribution of matched absolute cosines over all 10 unordered seed pairs.

**B. Contrast AUC.** For each seed-0 axis, take the 20 highest scoring-half words and 20 words drawn at random from the scoring-half words at or below that axis's median (seed 5 for that draw; if the pool is smaller than 20, use the 20 lowest). The score is the AUC of cosine to a fixed embedding, with the high cosine predicting the top-20 class. Two embeddings, both from the committed names and the existing `content_words` tokenizer: the label alone, and the description alone. Content words of that text which fall in the scoring half are removed from the contrast before the AUC; a class left with fewer than 10 words makes the AUC undefined and the axis not nameable. Nulls: the same embedding scored on the other 299 axes' contrasts (exact p, floor 1/300), and 10,000 random unit directions (seed 1) with contrasts built the same way. Nameable under a new test means both p-values survive Benjamini-Hochberg FDR at 0.05. The old nameable count remains the committed correlation test (3/300), not a rescoring. Random-direction contrasts are built on the full scoring half; label words are removed from the observed and shuffled contrasts only.

**C. Norms.** Brysbaert concreteness, Warriner valence, arousal, and dominance, and each Lancaster sensorimotor mean that the loader returns. Intersect lowercased norm words with the 34,823-word vocabulary. For each norm, record the ICA axis with the largest absolute Pearson r, and compare that absolute r with the largest absolute r in each of 300 random orthogonal rotations of the ICA score space (seed 0). The rotation p-value is `(1 + count of rotation maxima at least as large) / 301`. Separately, a ridge readout (`alpha = 1`, intercept on, 5-fold CV, shuffle seed 0) from all 300 ICA scores, scored by Pearson r of the out-of-fold predictions. The same CV on a permutation of the norm (same seed stream, one shuffle) is the readout control. A norm whose file cannot be downloaded is skipped.

**D. Coverage.** Two primary subspaces of the seed-0 ICA scores: axes that are named (`label != "unclear"`) and stable, and axes that pass the description-only contrast test. The label-only pass set is reported as well. Neighbors use cosine. kNN overlap is the mean, over 500 vocabulary queries drawn with seed 0, of the fraction of the 10 nearest neighbors (self excluded) shared with the full centered GloVe space. SimLex-999 and WordSim-353 (the combined 353) contribute a Spearman correlation between the human rating and cosine, using only pairs inside the vocabulary. The full-space Spearman is the ceiling. Controls, 50 draws each: a random subset of the same number of ICA axes (seed 7), and a random k-dimensional orthogonal projection of the centered GloVe vectors (seed 8). The headline is the kNN overlap and the ratio of benchmark Spearman to the full-space Spearman, next to those controls.

The ten clearest axes in the round-2 report are the ten named axes with the highest description-only AUC. The report says which of them are stable and which pass the new FDR rule.
