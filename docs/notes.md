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
