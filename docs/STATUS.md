# Status

Filtered GloVe 6B pilot, 34,823 words (zipf ≥ 3.25), names frozen in `b1000c4`. Round-2 rules were registered in `14e84bd` before scoring. One embedding, one naming pass, agent names.

**Stability.** 22/300 ICA axes have median matched absolute cosine ≥ 0.9 across seeds 1–4. The typical matched absolute cosine is 0.64. 21 of 206 named axes are stable. Of the original three correlation-test axes, only ordinal numbers is stable.

**Naming tests.** Old correlation test: 3/300. New contrast AUC: 149/300 from the label, 147/300 from the description. Unclear axes: 0. The new test is easier because it asks whether the name separates the axis's own extremes from weak words, not whether word-level similarity tracks the whole axis.

**Norms.** Best single axis beats 300 random rotations for valence, dominance, and most Lancaster senses (gustatory r = +0.541 on cooking). Concreteness and arousal do not. A linear readout of all axes predicts every norm (cross-validated r 0.52–0.79) far above a shuffled target.

**Coverage.** 21 named-and-stable axes: 4.7% of 10-NN overlap, SimLex 0.151 vs 0.360 for the full space, WordSim 0.340 vs 0.625. A random subspace of the same size does better. 147 description-passing axes: 45% of neighbor overlap, and SimLex and WordSim above the full space.

Details: `docs/experiments.md`. Numbers: `data/results/`.
