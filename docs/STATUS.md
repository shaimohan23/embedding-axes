# Status

Round 5, 15 December 2026. A naming-half Procrustes map does not make the full spaces coincide (relative residual 0.794 for word2vec and 0.845 for fastText). It does transfer GloVe's K=50 axes. Scoring-half median absolute correlation is **0.805** in word2vec and **0.783** in fastText, against 0.406 and 0.398 for round 4's independently fit ICAs, and against about 0.05 for a random rotation. Description AUC for the existing names passes for 34 of 46 named axes in word2vec and 31 of 46 in fastText. No random map produced a pass.

The LLM batch is prepared and not submitted: 70 requests, estimated $0.26 for `claude-sonnet-5-5` before cache hits. A second data split recovers the K=50 basis at median absolute correlation 0.856 (11 of 16 passing axes at 0.8 or above). A zipf-4 refit matches at 0.684.

Details: `docs/experiments.md`. Numbers: `data/results/alignment.json`, `data/results/robustness.json`.
