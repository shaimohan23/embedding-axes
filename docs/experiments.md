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

The ten clearest axes in the round-2 report are the ten named axes with the highest description-only AUC. Ties at AUC 1 are broken by stability, then by axis index. The report says which of them are stable and which pass the new FDR rule.

## Round 3 protocol

Registered before any round-3 score. Round 2 left 22 of 300 axes stable at median matched absolute cosine 0.9, with a typical match of 0.64. This round asks whether a smaller ICA is stable enough to name. The filtered vocabulary and the seed-0 naming/scoring split stay fixed. ICA is fit on the naming half only.

**A. Component-count sweep.** K in {25, 50, 75, 100, 150, 200, 300}, seeds 0–4. FastICA uses its default unit-variance PCA whitening down to K; there is no second whitening. Stability matches unmixing directions by Hungarian absolute cosine, as in round 2. An axis of the seed-0 fit is stable at 0.9 when the median of its matches against seeds 1–4 is at least 0.9, and the same rule is reported at 0.8. The table also gives the median matched absolute cosine over all 10 seed pairs, and the fraction of naming-half variance captured by a full K-component PCA. Plain PCA is the reference: randomized SVD with the same five seeds when K is below 300, and one full SVD when K is 300, which is deterministic up to sign. K* is the largest K at which at least 80% of seed-0 ICA axes are stable at 0.9. If no K reaches that, K* is the value with the most stable axes, and the largest such K breaks a tie. The fallback is reported if it is used.

**B. Names at K*.** Seed 0 only. Skew is estimated on the naming-half scores and the positive pole is the heavy tail. Names use the top 20 naming-half words and no scoring-half words. Each axis gets a short label, one sentence, or `unclear`. Those names are committed before the contrast AUC. Scoring uses the round-2 contrast: top 20 scoring-half words versus 20 random scoring-half words from the bottom half, label-only and description-only embeddings, 10,000 random directions (seed 1) and the exact other-axis null, BH-FDR 0.05 on both. An axis counts as named, stable, and passing when its label is not `unclear`, it is stable at 0.9, and the description AUC passes. A K* axis corresponds to a round-2 named axis when its best absolute cosine with a round-2 unmixing direction is at least 0.8 and that round-2 axis was named.

**C. Sayable fraction.** The subspace is the named, stable, description-passing axes. Also report the full K* subspace. Metrics and controls match round 2: 500 queries (seed 0), 10-NN cosine overlap with centered GloVe, SimLex-999 and WordSim-353 Spearman, 50 random ICA subsets (seed 7), and 50 random subspaces (seed 8).

**D. Norms.** On the scoring half only: concreteness, valence, dominance, and Lancaster gustatory. Best absolute correlation among the K* axes, against 300 random rotations of that K*-dimensional score space (seed 0).

### Round 2 results (14 December 2026)

Seeds 1–4 all converged within the 500-iteration cap (iterations 169, 210, 173, and 291). The seed-0 model matches the saved pilot scores to 9.3e-7.

**A. Stability.** Across the 10 seed pairs, matched absolute cosine has mean 0.604 and median 0.644 (10th percentile 0.290, 90th 0.892). Only 8.2% of matched pairs reach 0.9, and 33.5% reach 0.8. Pair-mean absolute cosines sit between 0.591 and 0.626. **22 / 300** seed-0 axes are stable under the pre-set rule (median matched absolute cosine against seeds 1–4 at least 0.9). **21 of the 206 named axes** are stable. Of the three axes that passed the pilot correlation test, only ordinal numbers (164) is stable. Pleasant personalities (71) and durations of time (222) are not.

**B. Contrast AUC, names unchanged.**

| Test | Nameable at FDR |
| --- | ---: |
| Old: label+description correlation, both nulls | 3 / 300 |
| New: AUC, label words only | 149 / 300 |
| New: AUC, description words only | 147 / 300 |

Every axis that passes either new test was one of the 206 named axes; no `unclear` axis passes. Median description AUC is 0.978 on named axes and 0.362 on `unclear` ones. 55 named axes have description AUC 1.0, and all 55 pass the description FDR rule. 130 axes pass both new tests, 19 pass only the label test, and 17 pass only the description test.

The old test's three winners do not all survive the label-only AUC. Ordinal numbers and durations of time score 0.378 and 0.258 on the short labels "ordinal numbers" and "durations of time", and fail that test. Their descriptions quote the hyphenated forms, and the description AUC is 1.0 for both, so they pass the description test. Pleasant personalities passes both (label AUC 0.915, description AUC 1.0).

**C. Norms.** All three sources downloaded: Brysbaert from the Springer supplement (11,940 words in the vocabulary), Warriner from the Springer supplement (8,828), Lancaster from OSF `48wsc` (11,934). A rotation p-value of 0.003 is the floor, 1/301: the observed best absolute correlation beat all 300 random rotations.

| Norm | Best axis | Signed r | Beats rotation null | Ridge CV r | Shuffled-norm CV r |
| --- | --- | ---: | --- | ---: | ---: |
| Concreteness | 34 cooking | +0.227 | no, p = 0.143 | 0.786 | +0.005 |
| Valence | 200 moral condemnation | −0.343 | yes, p = 0.003 | 0.748 | −0.020 |
| Arousal | 126 superheroes and monsters | +0.152 | no, p = 0.226 | 0.564 | −0.005 |
| Dominance | 200 moral condemnation | −0.239 | yes, p = 0.003 | 0.646 | +0.005 |
| Lancaster auditory | 86 cheering and shouting | +0.251 | yes, p = 0.003 | 0.651 | 0.000 |
| Lancaster gustatory | 34 cooking | +0.541 | yes, p = 0.003 | 0.739 | +0.024 |
| Lancaster haptic | 31 body parts | +0.355 | yes, p = 0.003 | 0.682 | +0.009 |
| Lancaster interoceptive | 208 emotions | +0.304 | yes, p = 0.003 | 0.695 | +0.010 |
| Lancaster olfactory | 34 cooking | +0.387 | yes, p = 0.003 | 0.653 | +0.019 |
| Lancaster visual | 197 clothing | +0.194 | yes, p = 0.030 | 0.601 | +0.004 |
| Lancaster foot/leg | 46 outdoor tourism | +0.196 | yes, p = 0.010 | 0.606 | −0.032 |
| Lancaster hand/arm | 31 body parts | +0.279 | yes, p = 0.003 | 0.578 | +0.007 |
| Lancaster head | 31 body parts | −0.155 | no, p = 0.053 | 0.515 | −0.008 |
| Lancaster mouth | 67 alcoholic drinks | +0.198 | yes, p = 0.017 | 0.622 | −0.012 |
| Lancaster torso | 281 surgery and organs | +0.175 | yes, p = 0.023 | 0.566 | −0.026 |

The linear readout from all 300 axes predicts every norm well above a shuffled target. The single best axis often does not beat the best axis of a random rotation. Concreteness is the clearest case: CV r = 0.786, while the best axis (cooking, r = 0.227) is inside the rotation null. Gustatory alignment with the cooking axis (r = 0.541) is the strongest single-axis hit.

**D. Coverage.** SimLex uses 983 of 999 pairs; WordSim-353 uses 334 of 353. Full centered GloVe Spearman is 0.360 on SimLex and 0.625 on WordSim.

| Subspace | Axes | 10-NN overlap | SimLex | WordSim | Random ICA subset (mean) | Random subspace (mean) |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Named and stable | 21 | 0.047 | 0.151 | 0.340 | knn 0.035, SimLex 0.206, WordSim 0.273 | knn 0.096, SimLex 0.258, WordSim 0.425 |
| Description AUC, FDR | 147 | 0.449 | 0.429 | 0.678 | knn 0.334, SimLex 0.371, WordSim 0.559 | knn 0.571, SimLex 0.346, WordSim 0.601 |
| Label AUC, FDR | 149 | 0.430 | 0.446 | 0.675 | knn 0.340, SimLex 0.376, WordSim 0.559 | knn 0.576, SimLex 0.345, WordSim 0.600 |

The 21 named-and-stable axes keep 4.7% of 10-nearest-neighbor overlap, 42% of the full-space SimLex correlation, and 54% of the WordSim correlation. They beat a same-sized random ICA subset on neighbors and WordSim, and lose to it on SimLex. A random 21-dimensional subspace of GloVe beats them on all three. The 147 axes that pass the description test are the headline in the other direction: neighbor overlap 0.45, and SimLex and WordSim correlations above the full 300-dimensional space (0.429 vs 0.360, 0.678 vs 0.625) and above both controls. Random subspaces still share more neighbors (0.57), which is what a distance-preserving projection is built to do.

**Ten clearest named axes** by description AUC. Fifty-five named axes tie at 1.0; the list puts the stable ones among that tie first, then the lowest axis indexes. All ten pass the description FDR rule. Only the first five are seed-stable: ships and navies (92), Christian churches (113), ordinal numbers (164), mathematics (186), noblewomen's names (297), then laws and bans (10), sex and reproduction (17), cooking (34), mining and metals (41), and buildings and institutions (42).

**What changed.** The pilot's correlation test called 3 axes nameable and was limited by the random-direction null. The contrast AUC calls about half the named axes nameable and calls none of the unclear ones. Seed stability at 0.9 is rare: most named axes, including two of the original three, move across seeds. The strict "named and stable" subspace is 21 axes and carries a minority of the geometry. The looser description-passing subspace carries the similarity benchmarks and more. Single ICA axes are a weak account of concreteness and arousal once random rotations are the control; a linear readout of the whole basis is not.

**Caveats.** Directions were matched in unmixing space, so a high absolute cosine means the same direction in GloVe, not the same list of words after a skew flip. The 0.9 bar is severe relative to a median match of 0.64; it was not moved after the run. Description embeddings quote examples from the naming split, so a perfect description AUC is evidence that those examples' neighborhood predicts held-out extremes, which is a different claim from the short label doing so. Random-direction contrasts were not stripped of label words; the observed and shuffled contrasts were. The axes are still fit on every word, including the scoring half. One embedding, one naming pass, agent names. Norm files were downloaded for the run and were not committed.

### Round 3 results (14 December 2026)

The 80% rule was not met at any K, so K* is **200**, the larger of the two values tied for the most axes stable at 0.9 (81 axes, tied with K = 150). ICA was fit on the naming half only. K = 300 seed 4 did not converge after 2,000 iterations; the other four seeds at K = 300 did. That seed does not change K*.

| K | PCA variance | ICA median \|cos\| | Stable at 0.9 | Stable at 0.8 | PCA stable at 0.9 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 25 | 0.287 | 0.953 | 17 / 25 (68%) | 21 / 25 (84%) | 20 / 25 (80%) |
| 50 | 0.413 | 0.980 | 37 / 50 (74%) | 43 / 50 (86%) | 20 / 50 (40%) |
| 75 | 0.519 | 0.957 | 54 / 75 (72%) | 61 / 75 (81%) | 26 / 75 (35%) |
| 100 | 0.616 | 0.944 | 65 / 100 (65%) | 76 / 100 (76%) | 32 / 100 (32%) |
| 150 | 0.787 | 0.915 | 81 / 150 (54%) | 101 / 150 (67%) | 47 / 150 (31%) |
| 200 | 0.931 | 0.874 | 81 / 200 (41%) | 118 / 200 (59%) | 99 / 200 (50%) |
| 300 | 1.000 | 0.508 | 11 / 300 (4%) | 56 / 300 (19%) | 300 / 300 (100%) |

PCA at K = 300 is a full SVD, so its stability is 1 by construction. At smaller K the PCA reference is a randomized SVD, and its seed agreement falls once the trailing components are included. The explained-variance column is from an exact PCA.

Names at K = 200 were written from the naming-half top 20 only and committed before scoring. 181 axes were named and 19 were `unclear`. 81 are stable at 0.9. Description AUC passes for 144, label AUC for 127. **66 axes are named, stable, and description-passing.**

No K* axis has absolute cosine at least 0.8 with a round-2 named axis. The closest are the same English labels at 0.70–0.77 (Hispanic male names 0.77, baseball 0.76, Chinese surnames 0.74, military units, churches, and clothing near 0.72).

The 66-axis sayable subspace, against the full centered GloVe space (SimLex 0.360 on 983 pairs, WordSim 0.625 on 334 pairs): 10-NN overlap **0.245** (random ICA subset 0.250, random subspace 0.337), SimLex **0.303** (random ICA 0.345, random subspace 0.318), WordSim **0.601** (random ICA 0.505, random subspace 0.551). WordSim keeps 96% of the full-space correlation and beats both controls. Neighbors and SimLex do not beat a random subspace. The full 200-axis subspace has 10-NN overlap 0.650, SimLex 0.446, and WordSim 0.694, above the full 300-d space on both benchmarks. A random subset of 200 out of 200 is the same subspace, so that control is degenerate there; a random 200-d subspace has neighbor overlap 0.684, SimLex 0.354, and WordSim 0.612.

Scoring-half norms. Valence and dominance both land on harsh moral judgments (r = −0.309, rotation p = 0.007; r = −0.244, p = 0.023). Gustatory lands on cooking (r = +0.612, p = 0.003, the floor). Concreteness also lands on harsh moral judgments (r = −0.239) and does not beat the rotation null (p = 0.219).

The 81 named and stable axes, with the 15 that fail the description test marked: tennis, units of measurement, world cities (fails), professions and experts, ordinal numbers, India, European football clubs, informal speech, aircraft, bombings and attacks, verbs of effort, baseball (fails), movies, superlatives, golf, military units, action verbs, finance and lending, courts and lawsuits, universities, popular music, US presidential politics, personal appearance (fails), basketball (fails), cricket, cardinal numbers, infectious diseases, taxes and payments, cheering crowds, visual art, Hispanic male names, spaceflight, ships and navies, all-star sports honors, television and radio, animals, trains and transit, English male given names (fails), building architecture (fails), mathematics, eight- prefixed compounds (fails), English counties, stock markets, automobiles, Christian churches, athletic competitions, Korea (fails), Chinese surnames, clothing, jobs and wages, Romance-language function words (fails), classical music, ice hockey, durations of time, guns and missiles, roads and highways, cell biology, newspapers, celebrations, economic forecasts, US states, personal virtues, criminal convictions, short abbreviations (fails), country names, schools and grades, Germany, letter-hyphen codes (fails), France (fails), Arabic and Islamic names, American football, foreign-born labels, corporate acquisitions, noblewomen's names, gerunds, multi-game series (fails), scoring points (fails), cooking, Russia and Eastern Europe, African countries (fails), positive qualities.

**Caveats.** No K reached 80% stability, so K* is a count maximum, not the fraction rule. K = 150 has the same count of stable axes and a higher fraction (54% versus 41%) and a higher median match (0.915 versus 0.874); the tie break, fixed in advance, selects 200. Randomized PCA is a noisy reference for mid-range K. One K = 300 seed did not converge. Description AUC still uses naming-split examples. The sayable set does not beat a random subspace on neighbors or SimLex. Directions at K = 200 are related to the round-2 names but stay below the pre-set 0.8 match.

## Round 4 protocol

Registered before any round-4 score and before any cross-model match. K = 50 is the round-3 point closest to the 80% stability bar (37/50 axes stable at 0.9, median matched absolute cosine 0.980). The filtered vocabulary, the seed-0 split, and the existing naming-half FastICA fits stay fixed. Nothing from K = 200 is renamed.

**A. GloVe K = 50.** Use the cached seed-0 fit (`results/round3/ica_k50_seed0.joblib`). Do not refit it. An axis is stable when its median matched absolute cosine against seeds 1–4 is at least 0.9, the same rule as round 3; the 0.8 count is reported beside it. Skew is estimated on the full naming half, and the positive pole is the heavy tail. Names use the top 20 naming-half words and no scoring-half words. Each axis gets a short label, one sentence, or `unclear`. Those names are committed before the contrast AUC.

Scoring is the round-2 contrast: top 20 scoring-half words versus 20 random scoring-half words from the bottom half, label-only and description-only embeddings, 10,000 random directions (seed 1) and the exact other-axis null, Benjamini-Hochberg FDR 0.05 on both. An axis is named when its label is not `unclear`. It is named, stable, and passing when it is also stable at 0.9 and the description AUC passes.

The sayable subspace is that triple set. Also report the full 50-axis subspace. Metrics and controls match round 2: 500 queries (seed 0), 10-NN cosine overlap with centered GloVe, SimLex-999 and WordSim-353 Spearman, 50 random subsets of these 50 ICA axes (seed 7), and 50 random subspaces (seed 8). A random subset of all 50 axes is the same subspace; that degeneracy is reported rather than replaced.

Norms, on the scoring half only: Brysbaert concreteness, Warriner valence, Warriner dominance, and every Lancaster column the loader returns, including gustatory. For each norm, the best absolute Pearson correlation among the 50 axes is compared with 300 random rotations of that 50-dimensional score space (seed 0). The rotation p-value is `(1 + count of rotation maxima at least as large) / 301`. This is a search over axes. The rotation null is the control for that search. There is no further correction across norms.

**Mapping to K = 200.** Both bases are the existing naming-half seed-0 fits. The split is decided by Pearson absolute correlation of per-word scores on the full naming half, not by a one-to-one assignment. A K = 200 axis is a child of a K = 50 axis when that absolute correlation is at least 0.5. The K = 50 axis splits when it has at least two children. Also report, for each K = 50 axis, the three strongest K = 200 axes and the best absolute cosine between unmixing directions in the original 300-dimensional space. The cosine is a geometric check. It does not decide the split.

**B. Cross-model.** Word2vec is the Google News 300-dimensional binary. FastText is wiki-news-300d-1M. If that file cannot be downloaded, use crawl-300d-2M and say so. The vocabulary is the 34,823-word GloVe list restricted to words present in all three models. A word keeps its existing naming or scoring assignment; the split is not redrawn. Word2vec may contribute a case variant when the exact lowercase token is absent. FastText must match the exact token. Underscore phrases are not rewritten into spaces.

Each model's shared rows are mean-centered with the mean of all shared words, then FastICA (K = 50, seeds 0–4, tolerance 1e-4, iteration cap 500 and at most 2000) is fit on the shared naming half only. This includes a GloVe refit, so the three stability numbers use the same words. Stability is the round-3 rule: median matched absolute cosine of unmixing directions against the other seeds, at 0.9 and at 0.8, plus the median over the 10 seed pairs.

Universality is a property of the part-A GloVe axes, not of the refit. Their scores on the shared naming words use the part-A model and the signs from the full naming half. Word2vec and fastText seed-0 scores are oriented by skew on their own shared naming half. Axes are matched by `match_score_axes` (Hungarian on absolute Pearson correlation). A part-A axis is universal when its matched absolute correlation is at least 0.7 with word2vec, at least 0.7 with fastText, those two partners are each other's Hungarian match, and that third absolute correlation is also at least 0.7. `triangle_universal` implements this. A count on the three refit solutions is reported beside it and is not the named list.

The random baseline draws 50 orthogonal rotations of the part-A scores (seed 9) and repeats the triangle against the real word2vec and fastText scores, using the real word2vec–fastText match as the third side. Report the mean number of axes that would be called universal, and the mean of the median matched absolute correlations. A separate 50 rotations of the word2vec scores (seed 10), matched to real fastText, are the baseline for that pair alone.

If `data/results/k50_scores.json` is present, compare universal and non-universal axes on two pre-set flags: named, and description-AUC FDR. Each comparison is a two-sided Fisher exact test at 0.05, reported without a further correction. The named-and-stable-and-passing rates are counts only, not a third test.

### Round 4 results (14 December 2026)

Names for the existing K=50 seed-0 fit were committed before scoring. 46 axes were named and 4 were left `unclear`. **37 are stable at 0.9. 16 are named, stable, and description-AUC passing.** Label AUC passes 20; description AUC passes 22. No unclear axis passes. The median description AUC is 0.968, so the FDR nulls, not a low AUC, are what keep most axes out.

**Sayable fraction.** Full-space Spearman is 0.360 on SimLex-999 (983 pairs) and 0.625 on WordSim-353 (334 pairs).

| Subspace | Axes | 10-NN overlap | SimLex | WordSim | Random ICA subset | Random subspace |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Named, stable, description-passing | 16 | 0.094 | 0.249 | 0.486 | 0.093, 0.238, 0.418 | 0.061, 0.226, 0.399 |
| Full K=50 | 50 | 0.378 | 0.319 | 0.631 | same subspace | 0.267, 0.305, 0.519 |

The 16 passing axes are 69% of the full-space SimLex correlation and 78% of WordSim, and they beat both same-size controls on all three measures. The full 50-axis subspace keeps 89% of SimLex and 101% of WordSim, and its 10-NN overlap (0.378) beats a random 50-dimensional subspace (0.267). A random subset of 50 out of 50 is that same subspace.

The 16 axes are clothing, scholarly publications, personal virtues, mathematics, waste and sanitation, militants and insurgency, finance and markets, elections and political parties, animals, leisure and hospitality, popular music, religion, diseases, cooking, statistical rates, and laws and sanctions.

**Norms on the scoring half.** Gustatory again lands on cooking (r = +0.664, rotation p = 0.003, the floor), and olfactory lands on the same axis (r = +0.514, p = 0.003). Haptic and hand/arm land on body parts (r = +0.359, p = 0.040; r = +0.273, p = 0.017). Visual lands on clothing (r = +0.330, p = 0.017). Concreteness (emphatic judgments, r = −0.344, p = 0.468), valence (criminal law, r = −0.334, p = 0.299), and dominance (crises and turmoil, r = −0.337, p = 0.060) do not beat the rotation null. Auditory, interoceptive, foot/leg, head, mouth, and torso do not either.

**Mapping onto K=200.** A child is a K=200 axis with naming-half score correlation at least 0.5, and a split is two or more children. **One axis splits: education**, into universities (0.572) and schools and grades (0.517). Twenty-three axes have a single child, and 27 have none. The median best absolute correlation is 0.493 and the median second-best is 0.308. The median best unmixing absolute cosine, in the original 300-d space, is 0.393. K=50 axes do not each break into several K=200 axes. The nearest finer axis is often the same theme (cooking 0.828, software 0.842, popular music 0.787), and the runner-up is much weaker.

| # | Label | Stable | Description FDR | Best K=200 axis | best abs r | second abs r | Children at 0.5 |
| ---: | --- | --- | --- | --- | ---: | ---: | ---: |
| 0 | US sports teams | yes | no | American football | 0.477 | 0.408 | 0 |
| 1 | roads and directions | yes | no | roads and highways | 0.505 | 0.353 | 1 |
| 2 | naval and air forces | yes | no | military units | 0.514 | 0.390 | 1 |
| 3 | automobiles | yes | no | automobiles | 0.674 | 0.284 | 1 |
| 4 | Britain | yes | no | English counties | 0.478 | 0.398 | 0 |
| 5 | grammar and word classes | no | yes | word meanings | 0.324 | 0.193 | 0 |
| 6 | clothing | yes | yes | clothing | 0.677 | 0.282 | 1 |
| 7 | scholarly publications | yes | yes | books and publishing | 0.518 | 0.358 | 1 |
| 8 | Spanish-language names | yes | no | Hispanic male names | 0.496 | 0.269 | 0 |
| 9 | personal virtues | yes | yes | personal virtues | 0.680 | 0.256 | 1 |
| 10 | cardinal numbers | yes | no | cardinal numbers | 0.550 | 0.334 | 1 |
| 11 | mathematics | yes | yes | mathematics | 0.620 | 0.258 | 1 |
| 12 | sports scoring | no | no | executive titles | 0.296 | 0.287 | 0 |
| 13 | unclear | no | no | multi-game series | 0.281 | 0.241 | 0 |
| 14 | hyphenated compound modifiers | no | no | World War II | 0.298 | 0.289 | 0 |
| 15 | festivals and exhibitions | yes | no | celebrations | 0.347 | 0.251 | 0 |
| 16 | criminal law | yes | no | criminal convictions | 0.495 | 0.338 | 0 |
| 17 | waste and sanitation | yes | yes | hidden caches and loot | 0.345 | 0.247 | 0 |
| 18 | superlatives | no | no | superlatives | 0.614 | 0.275 | 1 |
| 19 | body parts | no | yes | engines and gears | 0.424 | 0.390 | 0 |
| 20 | foreign-born people | yes | no | foreign-born labels | 0.665 | 0.229 | 1 |
| 21 | militants and insurgency | yes | yes | bombings and attacks | 0.522 | 0.256 | 1 |
| 22 | chemistry | yes | no | chemicals and pollution | 0.490 | 0.359 | 0 |
| 23 | buildings | yes | no | building architecture | 0.712 | 0.414 | 1 |
| 24 | unclear | yes | no | Chinese surnames | 0.425 | 0.320 | 0 |
| 25 | finance and markets | yes | yes | corporate acquisitions | 0.455 | 0.365 | 0 |
| 26 | regions and territories | no | no | country names | 0.448 | 0.261 | 0 |
| 27 | English female given names | yes | no | English male given names | 0.802 | 0.368 | 1 |
| 28 | championships and playoffs | no | yes | athletic competitions | 0.486 | 0.362 | 0 |
| 29 | elections and political parties | yes | yes | US presidential politics | 0.448 | 0.399 | 0 |
| 30 | animals | yes | yes | animals | 0.638 | 0.269 | 1 |
| 31 | leisure and hospitality | yes | yes | rooms and interiors | 0.374 | 0.355 | 0 |
| 32 | television | no | yes | television and radio | 0.520 | 0.440 | 1 |
| 33 | crowd reactions | no | yes | cheering crowds | 0.502 | 0.328 | 1 |
| 34 | popular music | yes | yes | popular music | 0.787 | 0.249 | 1 |
| 35 | religion | yes | yes | Christian churches | 0.536 | 0.295 | 1 |
| 36 | education | yes | no | universities | 0.572 | 0.517 | 2 |
| 37 | political ideologies | yes | no | political parties | 0.463 | 0.291 | 0 |
| 38 | crises and turmoil | yes | no | emotions | 0.304 | 0.236 | 0 |
| 39 | diseases | yes | yes | surgery and injuries | 0.561 | 0.418 | 1 |
| 40 | emphatic judgments | yes | no | harsh moral judgments | 0.548 | 0.436 | 1 |
| 41 | durations of time | no | yes | durations of time | 0.456 | 0.277 | 0 |
| 42 | unclear | no | no | letter-hyphen codes | 0.264 | 0.245 | 0 |
| 43 | cooking | yes | yes | cooking | 0.828 | 0.254 | 1 |
| 44 | ordinal numbers | yes | no | ordinal numbers | 0.459 | 0.398 | 0 |
| 45 | style and technique | no | no | positive qualities | 0.308 | 0.292 | 0 |
| 46 | smartphones and software | yes | no | software and computing | 0.842 | 0.145 | 1 |
| 47 | unclear | yes | no | verbs of effort | 0.438 | 0.437 | 0 |
| 48 | statistical rates | yes | yes | economic forecasts | 0.416 | 0.350 | 0 |
| 49 | laws and sanctions | yes | yes | laws and compliance | 0.492 | 0.348 | 0 |

**Cross-model.** Of the 34,823 GloVe words, word2vec has an exact token for 19,982 and a case fallback for 698, and 14,143 are absent. FastText wiki-news has 32,094. The intersection is 20,579 words (10,268 naming, 10,311 scoring). Both files downloaded: Google News from the gensim-data release, wiki-news-300d-1M from `dl.fbaipublicfiles.com`.

| Fit | Stable at 0.9 | Stable at 0.8 | Median matched abs cosine |
| --- | ---: | ---: | ---: |
| GloVe part A, full naming half | 37/50 (74%) | 43/50 (86%) | 0.980 |
| GloVe refit, shared naming half | 36/50 (72%) | 42/50 (84%) | 0.955 |
| word2vec | 36/50 (72%) | 44/50 (88%) | 0.968 |
| fastText | 33/50 (66%) | 38/50 (76%) | 0.951 |

The GloVe refit seed 0 did not converge after 2,000 iterations. The other four seeds did. Matched absolute correlations of seed-0 scores:

| Pair | Median matched abs r | Axes at or above 0.7 |
| --- | ---: | ---: |
| GloVe part A – word2vec | 0.406 | 3 |
| GloVe part A – fastText | 0.398 | 2 |
| word2vec – fastText | 0.530 | 8 |
| Rotated GloVe vs word2vec (50 draws) | 0.245 | 0 axes called universal |
| Rotated GloVe vs fastText | 0.240 | |
| Rotated word2vec vs fastText | 0.254 | |

**One GloVe K=50 axis is universal: cooking** (axis 43), with matched absolute correlation 0.754 against word2vec and 0.748 against fastText, and those two partners match each other. It is also named, stable, and description-passing. The next closest are diseases (0.759 and 0.658) and smartphones and software (0.701 and 0.593); both miss 0.7 on one side. No rotated draw produced a universal axis (mean count 0, maximum 0). The observed median match is above that null, and the 0.7 rule still lets one axis through.

The intersection refit also has one universal axis. It matches the part-A cooking axis at absolute correlation 0.939, despite the non-converged seed.

The pre-registered Fisher tests do not show that universal axes are more often nameable. There is one universal axis, so the named comparison is 1/1 versus 45/49 (p = 1.00) and the description-FDR comparison is 1/1 versus 21/49 (p = 0.44).

**Caveats.** The 0.5 child rule was not moved after seeing that the median best match is 0.493. Description AUC still quotes naming-half examples. The cross-model vocabulary drops most hyphenated GloVe tokens because they are missing from word2vec, so universality is about the words the three models share, not about the full filtered list. Part-A signs were estimated on the full naming half; the other models were centered on all shared words, including the scoring half, and fit on the shared naming half. One refit seed did not converge. A random 50-of-50 axis subset is the full subspace. With one universal axis, the rate comparison has no power.

## Round 5 protocol

Registered before the alignment scores, the robustness refits, and any LLM score. The K=50 names in `54c8c8d` stay fixed. Round 4's matched correlations are not recomputed.

**A. Procrustes.** On the round-4 shared vocabulary, center word2vec and fastText with the mean of their shared naming-half rows only. Center the shared GloVe rows, which already live in the full-vocabulary centered space the K=50 ICA was trained in, with that same naming-half mean. `orthogonal_align` fits an orthogonal map on the naming half only, from the other model onto GloVe. The map is applied to the scoring half with the GloVe naming-half mean added back, and the committed K=50 unmixing, with its naming-half signs, scores the aligned vectors.

For every axis, report the absolute Pearson correlation of those scores with the GloVe scores, separately on the shared naming half and the shared scoring half, and the overlap of the top 20 scoring-half words. For each named axis, also run the round-4 contrast AUC in the other model's own naming-centered space: the orthogonal map does not change cosines there, and it is used only to choose the extreme words. Label-only and description-only, 10,000 random directions (seed 1), exact other-axis null, BH-FDR 0.05 across all 50 axes. The reported pass counts are among named axes.

The random-rotation baseline replaces the Procrustes map with 50 Haar orthogonal matrices (seed 11). Report the mean of the median scoring-half absolute correlation, the mean top-20 overlap of named axes, and the mean number of named axes that pass the description AUC. The random-direction null is computed once, because it does not depend on the map.

Round 4's median matched absolute correlation is the before number. It compares two independently fit ICAs and does not change if one space is rotated. The after number is the median absolute correlation of the transferred GloVe axis. Alignment explains the round-4 mismatch to the extent that the transferred correlation is higher than that independent-ICA correlation. Also report the relative residual of the Procrustes fit on the naming half.

**B. LLM names, later.** Prompts use naming-half words only. GloVe K=50 and K=200 use the committed top-20 lists. Word2vec and fastText K=50 use the positive top 20 of the round-4 seed-0 fits on the shared naming half. Each axis also gets 4 intrusion items of 5 words, built with seed 12 from that naming half, in set order GloVe K=50, GloVe K=200, word2vec, fastText. Intrusion accuracy is a naming-half coherence check. Chance is 0.2. It is not part of the held-out nameable rule.

The batch packs the number of axes per request, among 1, 5, and 10, that minimizes the no-cache batch cost, and ties take the larger pack. The default model is `claude-sonnet-5-5`, overridable with `EMBAXES_LLM_MODEL`. Shared instructions carry a 1-hour cache breakpoint. Responses are cached under `results/llm_batch/`. A succeeded response is never submitted again. An unparseable success is stored as `unclear` and is not paid for a second time. Errored or expired results can be resent.

When names exist, scoring is the round-4 contrast on the scoring half: label-only and description-only, the same two nulls, BH-FDR 0.05. GloVe uses its own full vocabulary. Word2vec and fastText use the shared scoring half and that model's K=50 scores. Norms are the round-4 rotation-null check, 300 rotations, seed 0, on that scoring half. The scorer reads the names file and refuses to run if its hash does not match the naming-half word list. `finish --names-only` writes the names and stops, so they can be committed before `score`.

**C. Robustness.** Two descriptive checks, neither of which changes K* or the names. An alternate 50/50 split of the 34,823 words, seed 1, is refit with K=50 FastICA (seed 0, tolerance 1e-4, 500 iterations) on its naming half. Hungarian absolute correlation of scores on all 34,823 words is the match to the existing basis. Separately, words with wordfreq zipf at least 4.0 are kept, the existing naming half is restricted to those words, and K=50 is refit if at least 2,000 naming words remain. The match is on that reduced naming half. For both, report the median absolute correlation and how many of the 16 named, stable, description-passing axes have matched absolute correlation at least 0.8.

### Round 5 results (15 December 2026)

**Alignment.** Orthogonal Procrustes, fit on the 10,268 shared naming words, does not make the full 300-dimensional spaces coincide. The relative residual is 0.794 for word2vec and 0.845 for fastText. A best scale on top of the rotation only moves those residuals to 0.779 and 0.789, so the gap is not a difference in vector length. The K=50 directions still transfer. Round 4's independent ICAs matched at median absolute correlation 0.406 (word2vec) and 0.398 (fastText). The same GloVe axis, scored in the aligned space, has median absolute correlation 0.810 on the word2vec naming half and 0.805 on its scoring half, and 0.790 and 0.783 for fastText. A random orthogonal map gives median scoring-half absolute correlation 0.049 and 0.048.

| | word2vec | fastText |
| --- | ---: | ---: |
| Round-4 independent-ICA median absolute correlation | 0.406 | 0.398 |
| After alignment, naming half | 0.810 | 0.790 |
| After alignment, scoring half | 0.805 | 0.783 |
| Named axes, scoring-half median | 0.807 | 0.786 |
| Named axes, mean top-20 overlap | 0.499 | 0.508 |
| Named axes passing label AUC | 29 / 46 | 23 / 46 |
| Named axes passing description AUC | 34 / 46 | 31 / 46 |
| Random maps, mean median absolute correlation | 0.049 | 0.048 |
| Random maps, mean top-20 overlap | 0.003 | 0.002 |
| Random maps, mean description passes (maximum) | 0 (0) | 0 (0) |

Every named axis has scoring-half absolute correlation at least 0.656 in word2vec and 0.696 in fastText. Forty-five of 46 named axes are at or above 0.7 in word2vec, and 44 of 46 in fastText. None reaches 0.9. Cooking, the one round-4 universal axis, transfers at 0.863 (word2vec, top-20 overlap 0.40) and 0.830 (fastText, overlap 0.50), and its description passes in both. The description failures are concentrated on form-like and name-like axes: ordinals, cardinals, hyphenated compounds, durations, grammar, foreign-born labels, and English female names (word2vec overlap 0.10). Their scores still correlate; the held-out extremes in the other model are not the words the English label points at.

| # | Label | word2vec abs r | word2vec top-20 | word2vec description | fastText abs r | fastText top-20 | fastText description |
| ---: | --- | ---: | ---: | --- | ---: | ---: | --- |
| 0 | US sports teams | 0.722 | 0.20 | pass | 0.711 | 0.45 | pass |
| 1 | roads and directions | 0.791 | 0.45 | pass | 0.798 | 0.40 | fail |
| 2 | naval and air forces | 0.794 | 0.50 | pass | 0.781 | 0.40 | pass |
| 3 | automobiles | 0.779 | 0.55 | pass | 0.759 | 0.60 | pass |
| 4 | Britain | 0.656 | 0.25 | fail | 0.696 | 0.55 | pass |
| 5 | grammar and word classes | 0.752 | 0.60 | fail | 0.736 | 0.30 | fail |
| 6 | clothing | 0.848 | 0.55 | pass | 0.823 | 0.55 | pass |
| 7 | scholarly publications | 0.840 | 0.65 | pass | 0.828 | 0.60 | pass |
| 8 | Spanish-language names | 0.721 | 0.45 | fail | 0.698 | 0.40 | pass |
| 9 | personal virtues | 0.849 | 0.75 | pass | 0.830 | 0.65 | pass |
| 10 | cardinal numbers | 0.750 | 0.35 | fail | 0.704 | 0.30 | fail |
| 11 | mathematics | 0.809 | 0.55 | pass | 0.790 | 0.50 | pass |
| 12 | sports scoring | 0.766 | 0.50 | fail | 0.767 | 0.40 | fail |
| 14 | hyphenated compound modifiers | 0.705 | 0.30 | fail | 0.702 | 0.40 | fail |
| 15 | festivals and exhibitions | 0.839 | 0.35 | fail | 0.804 | 0.50 | fail |
| 16 | criminal law | 0.858 | 0.75 | pass | 0.826 | 0.70 | pass |
| 17 | waste and sanitation | 0.827 | 0.55 | pass | 0.808 | 0.60 | pass |
| 18 | superlatives | 0.765 | 0.60 | pass | 0.762 | 0.70 | pass |
| 19 | body parts | 0.846 | 0.45 | pass | 0.813 | 0.50 | pass |
| 20 | foreign-born people | 0.728 | 0.45 | fail | 0.721 | 0.55 | fail |
| 21 | militants and insurgency | 0.827 | 0.30 | pass | 0.789 | 0.40 | pass |
| 22 | chemistry | 0.847 | 0.45 | pass | 0.826 | 0.60 | pass |
| 23 | buildings | 0.817 | 0.55 | pass | 0.828 | 0.55 | pass |
| 25 | finance and markets | 0.822 | 0.65 | pass | 0.781 | 0.55 | pass |
| 26 | regions and territories | 0.797 | 0.40 | pass | 0.786 | 0.45 | fail |
| 27 | English female given names | 0.721 | 0.10 | fail | 0.764 | 0.20 | fail |
| 28 | championships and playoffs | 0.778 | 0.55 | pass | 0.762 | 0.50 | pass |
| 29 | elections and political parties | 0.771 | 0.55 | pass | 0.732 | 0.55 | pass |
| 30 | animals | 0.828 | 0.55 | pass | 0.820 | 0.50 | pass |
| 31 | leisure and hospitality | 0.836 | 0.55 | pass | 0.772 | 0.55 | pass |
| 32 | television | 0.760 | 0.65 | pass | 0.763 | 0.60 | pass |
| 33 | crowd reactions | 0.821 | 0.65 | pass | 0.776 | 0.70 | pass |
| 34 | popular music | 0.742 | 0.55 | pass | 0.752 | 0.55 | fail |
| 35 | religion | 0.822 | 0.45 | pass | 0.810 | 0.55 | pass |
| 36 | education | 0.803 | 0.70 | pass | 0.802 | 0.60 | pass |
| 37 | political ideologies | 0.808 | 0.60 | pass | 0.786 | 0.65 | pass |
| 38 | crises and turmoil | 0.873 | 0.55 | pass | 0.844 | 0.60 | pass |
| 39 | diseases | 0.874 | 0.65 | pass | 0.819 | 0.55 | pass |
| 40 | emphatic judgments | 0.853 | 0.45 | pass | 0.764 | 0.50 | pass |
| 41 | durations of time | 0.763 | 0.40 | fail | 0.776 | 0.35 | fail |
| 43 | cooking | 0.863 | 0.40 | pass | 0.830 | 0.50 | pass |
| 44 | ordinal numbers | 0.714 | 0.25 | fail | 0.700 | 0.45 | fail |
| 45 | style and technique | 0.806 | 0.65 | pass | 0.801 | 0.45 | fail |
| 46 | smartphones and software | 0.788 | 0.40 | pass | 0.794 | 0.35 | pass |
| 48 | statistical rates | 0.851 | 0.50 | fail | 0.826 | 0.50 | fail |
| 49 | laws and sanctions | 0.859 | 0.65 | pass | 0.827 | 0.55 | fail |

**LLM batch, not yet run.** `prepare` wrote 70 requests covering 350 naming tasks and 350 intrusion tasks, ten axes per request. The no-cache batch estimate for `claude-sonnet-5-5` is $0.255 at the expected output length (80,331 input tokens, 35,000 output tokens) and $0.570 if every request uses its full output cap. A 70% cache-hit estimate on the shared instructions is $0.230. Sending one axis per request would be 700 requests and $0.626. No API call has been made.

**Robustness.** A second split, seed 1, recovers the existing K=50 basis at median absolute correlation 0.856. Thirty of 50 axes match at 0.8 or above, including 11 of the 16 named, stable, description-passing axes. The five that fall short are waste and sanitation (0.444), elections and political parties (0.506), finance and markets (0.693), statistical rates (0.740), and leisure and hospitality (0.747). Restricting to zipf at least 4.0 leaves 17,297 words and 8,670 naming words. The refit matches at median absolute correlation 0.684, with 12 of 50 axes at 0.8 or above and 4 of the 16 passing axes (personal virtues, popular music, diseases, cooking).

**Caveats.** The Procrustes residual shows that one rotation does not align the ambient spaces; the high transferred correlations are about these 50 directions. Description AUC still uses naming-half examples inside the label text. The name test on the other model uses that model's own cosines, so a pass means the GloVe name tracks extremes of the transferred axis, not that the other model's own ICA found the same component. Intrusion items and the LLM prompts have not been sent. The zipf-4 refit drops the less frequent half of the vocabulary, which is a harder change than a new split of the same words.
