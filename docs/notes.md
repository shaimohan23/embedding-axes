# Notes

Working notes from the landscape review, December 9, 2026. Imported as written, including items the notes themselves mark as unconfirmed. Those items are memory, not findings of this repository.

---

# Notes — interpretable embedding dimensions (Dec 9, 2026)
Page: https://cursor.com/canvas/store-23da53bb-21ed-4394-bed8-b322d1deb4f9/d09e642e-9030-4da5-82ff-8f7d01562872
Sources: sources.md (all verified unless flagged). Raw search logs: v1.txt s1.txt s2.txt s3.txt s4.txt. Helpers: arx.py, abs.py (arXiv API).

Closest: POLAR (Mathew 2020), Hollis & Westbury 2016, Yamagiwa ICA 2023, Musil & Marecek 2024 (+2409.19813), Sato et al. NLP2025 (LLM-named ICA axes; 63% nameable at 300 comps -> 0% at 20), Arora atoms 2018, Senel SEMCAT 2018, Grand semantic projection 2022.
Key cautions: Herasimchyk 2025 (norm mappings predict random features), Quigley 2026 (matched nulls; ID 26-27 vs 61-71), Paulo & Belrose 2025 (SAE seed instability).
Gap: end-to-end discover -> auto-name -> validate vs human norms w/ random controls -> coverage ("how much is nameable") -> cross-model + stability.
Ideas: 1 name every axis + held-out predictive scoring; 2 nameable-coverage curve; 3 norm-anchored basis + residual ICA; 4 cross-model universal axes; 5 hierarchical SAE dictionary; 6 stability audit; 7 contextual/LLM extension.
Venue/author items from memory, not confirmed on a page: Mu & Viswanath = ICLR 2018; Belrose LEACE = NeurIPS 2023; Bricken/Templeton author lists (titles verified).

## Pilot, 12 December 2026

Agent-written names, committed before scoring (`b1000c4`). GloVe 6B 300d, zipf ≥ 3.25, 34,823 words, mean-centered, seed 0. ICA converged at iteration 134. Varimax is the full PCA rotation.

Nameable means both the 10,000-draw random-direction null and the exact shuffled-name null survive BH-FDR at 0.05. That is 3/300 ICA axes (ordinal numbers, durations of time, pleasant personalities) and 0/300 varimax axes. Bonferroni on the conjunction is 0/300 for both, because a perfect shuffled-name match still has p = 1/300, which is above 0.05/300.

The projection test is much kinder to ICA than that correlation rule: the label vector's strongest axis is the named one for 172/300 ICA components (median rank 1) and for 6/300 varimax components (median rank 131.5). Label intrusion accuracy is 0.755 for ICA and 0.318 for varimax, against a chance of 0.20. Median held-out correlation is 0.167 (ICA) and 0.026 (varimax).

The names were written by the agent from the naming-split top-20 only. 94 ICA axes and 270 varimax axes were left as `unclear`. Details and the word lists are in `docs/experiments.md`.

## Round 2, 14 December 2026

Rules were committed in `14e84bd` before these scores. Names were not changed.

Seed stability at median matched absolute cosine ≥ 0.9 is 22/300 axes. 21 of the 206 named axes are in that set. Only ordinal numbers, of the original three FDR axes, is stable.

The contrast AUC, with the same two nulls and BH-FDR, calls 149/300 nameable from the label alone and 147/300 from the description alone, against 3/300 for the old correlation test. No unclear axis passes. Ordinal numbers and durations fail the short-label AUC and pass when the description quotes the hyphenated forms.

Concreteness and arousal do not beat a 300-rotation null on their best axis. Valence, dominance, and most Lancaster modalities do. Gustatory r = +0.541 on the cooking axis. A ridge readout of all 300 scores has cross-validated r from 0.52 to 0.79, against about 0 for a shuffled norm.

Named and stable axes (21) keep 4.7% of 10-NN overlap and about half of WordSim's correlation, and they lose to a random subspace of the same size. The 147 description-passing axes exceed the full space on SimLex (0.429 vs 0.360) and WordSim (0.678 vs 0.625) and keep 45% of neighbor overlap.

## Round 3, 14 December 2026

Rules in `956fbe0`, names in `5bcc364`, before scoring. ICA on the naming half only. No K has 80% of axes stable at 0.9, so K* = 200 by the count rule (81 stable axes, tied with K = 150; the larger K wins). K = 25–50 are the most stable as a fraction (68–74%) but have fewer stable axes.

At K = 200, 181 axes were named, 81 are stable, and 66 are named, stable, and description-AUC passing. Label AUC passes 127; description AUC passes 144. None of these directions matches a round-2 named axis at absolute cosine 0.8; the closest same-name matches are about 0.70–0.77.

The 66-axis sayable set keeps WordSim at 0.601 against 0.625 for the full space, and beats same-size random controls there. SimLex is 0.303 against 0.360, and 10-NN overlap is 0.245, both short of a random subspace. The full 200-axis subspace exceeds the 300-d space on both benchmarks (SimLex 0.446, WordSim 0.694).

Scoring-half norms: gustatory r = +0.612 on cooking (beats every random rotation). Valence r = −0.309 and dominance r = −0.244 on harsh moral judgments, both past the rotation null. Concreteness r = −0.239 on that same axis, p = 0.219, not past it.

## Round 4, 14 December 2026

Rules in `76783ad`, names in `54c8c8d`, before scoring. The existing K=50 naming-half ICA is the stable size from round 3: 37/50 axes at median matched absolute cosine 0.9, median match 0.980.

46 axes were named and 4 left unclear. 16 are named, stable, and description-AUC passing. Those 16 keep WordSim at 0.486 against 0.625 and SimLex at 0.249 against 0.360, and they beat same-size random controls on neighbors, SimLex, and WordSim. The full 50-axis subspace matches WordSim (0.631 against 0.625) and keeps 89% of SimLex.

Only education splits into two K=200 axes at absolute correlation 0.5. The median best match is 0.493 and the median second match is 0.308, so a K=50 axis is not a bundle of several K=200 axes.

On the 20,579 words shared with word2vec Google News and fastText wiki-news, K=50 stays about as stable in each model (33 to 37 axes). One axis clears absolute correlation 0.7 on all three pairs: cooking. Rotations of the score space produce none. The Fisher tests were pre-registered and, with a single universal axis, do not show a higher pass rate. Gustatory and olfactory track cooking. Concreteness, valence, and dominance do not beat the rotation null at this K.

## Round 5, 15 December 2026

Rules in `a04dff3`, before these scores. Orthogonal Procrustes on the shared naming half leaves a relative residual of 0.794 (word2vec) and 0.845 (fastText), so one rotation does not line the ambient spaces up. The K=50 GloVe directions still transfer: scoring-half median absolute correlation 0.805 and 0.783, against 0.406 and 0.398 for the round-4 independent ICAs and about 0.05 for a random orthogonal map. Mean top-20 overlap is about 0.50, against about 0.002 for random maps. The existing names pass description AUC for 34 of 46 named axes in word2vec and 31 of 46 in fastText. Random maps pass none.

The naming batch is prepared as 70 requests and has not been sent. The no-cache estimate is $0.26. A second split of the same vocabulary recovers the basis at median absolute correlation 0.856, with 11 of the 16 passing axes at 0.8 or above. Keeping only zipf 4.0 and refitting drops that median to 0.684.
