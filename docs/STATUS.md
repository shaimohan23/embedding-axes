# Status

Round 4, 14 December 2026. K = 50 is the stable GloVe size from the sweep: 37/50 axes stable at median matched absolute cosine 0.9, median match 0.980. The agent named 46 of 50 axes before scoring. **16** are named, stable, and description-AUC passing.

Those 16 axes keep WordSim at 0.486 versus 0.625 for the full space, and SimLex at 0.249 versus 0.360, and they beat same-size random controls on neighbors, SimLex, and WordSim. The full 50-axis subspace keeps 89% of SimLex and matches WordSim (0.631 versus 0.625).

They do not split into the K = 200 axes. Under the pre-set rule, only education has two K = 200 children. The median best match is 0.493 and the median second match is 0.308.

On the 20,579 words present in GloVe, word2vec, and fastText, K = 50 is stable in each model (33–37 axes at 0.9). **One axis is universal at absolute correlation 0.7 on every side of the triangle: cooking.** A rotation null produces none. With one such axis, the pre-set tests do not show that universal axes are more often nameable.

Gustatory and olfactory track cooking and beat the rotation null. Concreteness, valence, and dominance do not, at this K.

Details: `docs/experiments.md`. Numbers: `data/results/k50_scores.json`, `data/results/cross_model.json`.
