# Status

Round 3, 14 December 2026. ICA is fit on the naming half only. No K in {25, 50, 75, 100, 150, 200, 300} has 80% of axes stable at median matched absolute cosine 0.9, so **K\* = 200** by the pre-set count rule (81 stable axes, tied with K = 150). Smaller K is more stable as a fraction (74% at K = 50) but has fewer stable axes. K = 300 on this half is unstable (11/300).

At K = 200 the agent named 181 of 200 axes before scoring. **66** are named, stable, and description-AUC passing (label AUC passes 127; description AUC passes 144). None matches a round-2 named axis at absolute cosine 0.8.

Those 66 axes keep WordSim at 0.601 versus 0.625 for the full space, and beat same-size random controls on WordSim. SimLex is 0.303 versus 0.360, and 10-NN overlap is 0.245; a random subspace does better on both. The full 200-axis subspace beats the 300-d space on SimLex (0.446) and WordSim (0.694).

Gustatory still tracks cooking (r = +0.612, past every random rotation). Valence and dominance track harsh moral judgments and pass the rotation null. Concreteness does not (p = 0.219).

Details: `docs/experiments.md`. Numbers: `data/results/k_sweep.json`, `data/results/kstar_scores.json`.
