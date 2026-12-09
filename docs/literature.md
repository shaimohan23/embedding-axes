# Literature

Source list for this project, taken from the landscape review and checked there on December 9, 2026.

The review's verification note is kept with the list: arXiv ids were checked against the arXiv API, and ACL Anthology titles were checked from the anthology pages. Flags in the list (an unverified venue, unverified author names, a book that was not opened) stay flags. This file is a map of what to read. It is not a set of results from this repository.

`tools/arx.py` and `tools/abs.py` query the arXiv API if you want to re-check a record.

---

# Interpretable embedding dimensions — verified source list (checked Dec 9, 2026)
Verification: arXiv API (id lookup), ACL Anthology page titles via curl, publisher/PubMed pages via web search. Raw logs: v1.txt, s1-s4.txt.

## Sparse / interpretable word embeddings
- Murphy, Talukdar, Mitchell 2012 COLING — NNSE — https://aclanthology.org/C12-1118/
- Fyshe et al. 2014 ACL — JNNSE brain+text — https://aclanthology.org/P14-1046/
- Faruqui et al. 2015 ACL — Sparse overcomplete vectors — https://arxiv.org/abs/1506.02004
- Subramanian et al. 2018 AAAI — SPINE — https://arxiv.org/abs/1711.08792 (code github.com/harsh19/SPINE)
- Panigrahi et al. 2019 ACL — Word2Sense — https://aclanthology.org/P19-1570/
- Senel et al. 2018 IEEE/ACM TASLP — Semantic structure & interpretability (SEMCAT) — https://arxiv.org/abs/1711.00331 ; data github.com/avaapm/SEMCATdataset2018
- Senel et al. 2018 arXiv — Imparting interpretability — https://arxiv.org/abs/1807.07279 (journal venue not verified)
- Arora et al. 2018 TACL — Linear algebraic structure of word senses (atoms of discourse) — https://arxiv.org/abs/1601.03764
- Prouteau et al. 2024 arXiv — SINr — https://arxiv.org/abs/2412.08187
## Rotation / ICA
- Rothe, Ebert, Schütze 2016 NAACL — Densifier — https://aclanthology.org/N16-1091/
- Park, Bak, Oh 2017 EMNLP — Rotated word vectors — https://aclanthology.org/D17-1041/
- Dufter & Schütze 2019 EMNLP — DensRay — https://arxiv.org/abs/1904.08654
- Yamagiwa, Oyama, Shimodaira 2023 EMNLP — Universal geometry with ICA — https://arxiv.org/abs/2305.13175
- Musil & Mareček 2024 LREC-COLING — ICA + automated word intruder — https://aclanthology.org/2024.lrec-main.605/
- Musil & Mareček 2024 arXiv — Binary semantic features from hidden states (GPT-4o naming) — https://arxiv.org/abs/2409.19813
- Yamagiwa, Takase, Shimodaira 2024 EMNLP Findings — Axis Tour — https://arxiv.org/abs/2401.06112
- Oyama, Yamagiwa, Shimodaira 2024 EMNLP — Higher-order correlations — https://arxiv.org/abs/2409.19919
- Yamagiwa, Oyama, Shimodaira 2025 COLING — Normalized ICA cosine — https://aclanthology.org/2025.coling-main.497/
- Li, Matsuda, Yanaka 2024 arXiv — ICA consistency — https://arxiv.org/abs/2406.12474
- Sato et al. 2025 NLP2025 (Japanese, domestic) — ICA granularity + LLM labels — https://anlp.jp/proceedings/annual_meeting/2025/pdf_dir/P2-22.pdf (English author names not verified)
## Polar axes / projection
- An, Kwak, Ahn 2018 ACL — SemAxis — https://arxiv.org/abs/1806.05521
- Kozlowski, Taddy, Evans 2019 ASR — Geometry of Culture — https://journals.sagepub.com/doi/full/10.1177/0003122419877135
- Mathew et al. 2020 WWW — POLAR — https://arxiv.org/abs/2001.09876
- Engler et al. 2022 EMNLP Findings — SensePOLAR — https://aclanthology.org/2022.findings-emnlp.338/
- Grand et al. 2022 Nature Human Behaviour — Semantic projection — https://www.nature.com/articles/s41562-022-01316-8
- Hollis & Westbury 2016 Psychon Bull Rev — Principals of meaning — https://doi.org/10.3758/s13423-016-1053-2
- Sommerauer & Fokkens 2018 BlackboxNLP — https://aclanthology.org/W18-5430/
- Plisiecki 2026 arXiv — Constructs in shared semantic space — https://arxiv.org/abs/2605.26801
- Sikora et al. 2026 arXiv — Cross-cultural SSD — https://arxiv.org/abs/2605.28225
## Human feature norms
- Binder et al. 2016 Cogn Neuropsychol — https://www.tandfonline.com/doi/full/10.1080/02643294.2016.1147426 ; data https://www.neuro.mcw.edu/index.php/resources/brain-based-semantic-representations/
- Utsumi 2020 Cognitive Science — https://onlinelibrary.wiley.com/doi/10.1111/cogs.12844
- Turton et al. 2020 LiNCr — https://aclanthology.org/2020.lincr-1.1/ ; Turton et al. 2020 arXiv (BERT) https://arxiv.org/abs/2012.15353
- Chersoni et al. 2021 Computational Linguistics — https://aclanthology.org/2021.cl-3.20/
- Chronis, Mahowald, Erk 2023 arXiv — https://arxiv.org/abs/2305.18598
- Ranganathan et al. 2025 SCiL — semantic-features tool — https://arxiv.org/abs/2506.06169
- Gupta, Mintz, Thomason 2026 arXiv — SENSE — https://arxiv.org/abs/2602.00469
- Herasimchyk et al. 2025 ECAI — Prediction is not explanation — https://arxiv.org/abs/2508.13729
- Tsvetkov et al. 2015 EMNLP — QVEC — https://aclanthology.org/D15-1243/
- McRae et al. 2005 BRM — https://link.springer.com/article/10.3758/BF03192726
- Hebart et al. 2020 Nature Human Behaviour — 49 object dims — https://www.nature.com/articles/s41562-020-00951-3
- Lynott et al. 2020 BRM — Lancaster norms — https://link.springer.com/article/10.3758/s13428-019-01316-z
- Brysbaert et al. 2014 BRM — concreteness — https://link.springer.com/article/10.3758/s13428-013-0403-5
- Warriner et al. 2013 BRM — VAD — https://link.springer.com/article/10.3758/s13428-012-0314-x
- Mohammad 2018 ACL — NRC VAD — https://aclanthology.org/P18-1017/
- Chang et al. 2009 NeurIPS — word intrusion — https://proceedings.neurips.cc/paper_files/paper/2009/file/f92586a25bb3145facd64ab20fd554ff-Paper.pdf
- Lau et al. 2014 EACL — automated intrusion — https://aclanthology.org/E14-1056/
- Osgood, Suci, Tannenbaum 1957 book — The Measurement of Meaning (not opened)
## Geometry
- Mikolov et al. 2013 — https://arxiv.org/abs/1301.3781 ; Mikolov, Yih, Zweig 2013 NAACL https://aclanthology.org/N13-1090/
- Pennington et al. 2014 EMNLP GloVe — https://aclanthology.org/D14-1162/
- Bojanowski et al. 2017 TACL — https://arxiv.org/abs/1607.04606
- Arora et al. 2016 TACL — https://arxiv.org/abs/1502.03520
- Ethayarajh, Duvenaud, Hirst 2019 ACL — https://aclanthology.org/P19-1315/
- Mu & Viswanath 2018 — All-but-the-top — https://arxiv.org/abs/1702.01417
- Gong et al. 2018 NeurIPS — FRAGE — https://arxiv.org/abs/1809.06858
- Yin & Shen 2018 NeurIPS — Dimensionality — https://arxiv.org/abs/1812.04224
- Ethayarajh 2019 EMNLP — https://arxiv.org/abs/1909.00512
- Park, Choe, Veitch 2024 ICML — LRH — https://arxiv.org/abs/2311.03658
- Park et al. 2025 ICLR — categorical/hierarchical — https://arxiv.org/abs/2406.01506
- Engels et al. 2025 ICLR — https://arxiv.org/abs/2405.14860
- Quigley 2026 arXiv — matched-null — https://arxiv.org/abs/2611.40144
- Xue et al. 2026 arXiv — POS subspaces — https://arxiv.org/abs/2611.15114
- Huh et al. 2024 ICML — Platonic — https://arxiv.org/abs/2405.07987
- Jha et al. 2025 — vec2vec — https://arxiv.org/abs/2505.12540
- Bommasani et al. 2020 ACL — https://aclanthology.org/2020.acl-main.431/
## Probing / concepts
- Bolukbasi et al. 2016 — https://arxiv.org/abs/1607.06520
- Kim et al. 2018 ICML — TCAV — https://arxiv.org/abs/1711.11279
- Ravfogel et al. 2020 ACL — INLP — https://arxiv.org/abs/2004.07667
- Belrose et al. 2023 — LEACE — https://arxiv.org/abs/2306.03819
- Hewitt & Liang 2019 EMNLP — https://arxiv.org/abs/1909.03368
- Belinkov 2022 CL — https://arxiv.org/abs/2102.12452
- Gurnee & Tegmark 2023 — https://arxiv.org/abs/2310.02207
## Mechanistic interpretability / SAEs
- Elhage et al. 2022 — https://arxiv.org/abs/2209.10652
- Bricken et al. 2023 — https://transformer-circuits.pub/2023/monosemantic-features/index.html
- Templeton et al. 2024 — https://transformer-circuits.pub/2024/scaling-monosemanticity/index.html
- Cunningham et al. 2023 — https://arxiv.org/abs/2309.08600
- Gao et al. 2024 — https://arxiv.org/abs/2406.04093
- Bills et al. 2023 — https://openaipublic.blob.core.windows.net/neuron-explainer/paper/index.html
- Paulo et al. 2024 — https://arxiv.org/abs/2410.13928
- Dunefsky et al. 2024 NeurIPS — https://arxiv.org/abs/2406.11944
- Bussmann et al. 2025 — Matryoshka SAEs — https://arxiv.org/abs/2503.17547
- Yun et al. 2021 DeeLIO — https://arxiv.org/abs/2103.15949
- Paulo & Belrose 2025 — https://arxiv.org/abs/2501.16615
- Kantamneni et al. 2025 — https://arxiv.org/abs/2502.16681
- Minegishi et al. 2025 ICLR — https://arxiv.org/abs/2501.06254
- Valentin et al. 2025 — DB-KSVD — https://arxiv.org/abs/2505.18441
- Girrbach & Akata 2025 (ICML 2026) — https://arxiv.org/abs/2511.16309
- Lan et al. 2024 — SAE universality — https://arxiv.org/abs/2410.06981
## Interpretable text embeddings
- O'Neill et al. 2024 — https://arxiv.org/abs/2408.00657
- Park et al. 2025 EMNLP — https://arxiv.org/abs/2506.00041
- Jiang et al. 2025 (ICML 2026) — https://arxiv.org/abs/2512.10092
- Shin & Kim 2026 — https://arxiv.org/abs/2607.00023
- Movva et al. 2025 ICML — HypotheSAEs — https://arxiv.org/abs/2502.04382
- Wen et al. 2025 ICML — CSR — https://arxiv.org/abs/2503.01776
- Benara et al. 2024 — QA-Emb — https://arxiv.org/abs/2405.16714
- McInerney et al. 2023 EMNLP Findings — CHiLL — https://arxiv.org/abs/2302.12343
- Sun et al. 2024 — CQG-MBQA — https://arxiv.org/abs/2410.03435
- Wang et al. 2025 ACL Findings — LDIR — https://arxiv.org/abs/2505.10354
- Oda et al. 2026 — hierarchical questions — https://arxiv.org/abs/2611.06402
- Iacus & Qi 2026 — ISBC — https://arxiv.org/abs/2611.00999
- Opitz & Frank 2022 AACL — https://arxiv.org/abs/2206.07023
- Opitz et al. 2025 EMNLP — survey — https://arxiv.org/abs/2502.14862
- Simhi & Markovitch 2022 — conceptualization — https://arxiv.org/abs/2209.00445
- Singh et al. 2023 — SASC — https://arxiv.org/abs/2305.09863

## Venues (official pages, checked Dec 9 2026)
- ARR dates https://aclrollingreview.org/dates : Jan 2027 cycle submission Jan 4 2027 -> ACL 2027 (Kyoto, Aug 17-22 2027), commit Mar 15 2027. NAACL/COLING 2027 final ARR date passed (Oct 12 2026).
- ICML 2027 https://icml.cc/Conferences/2027/Dates : abstract Jan 14 '27 AoE, full paper Jan 22 '27 AoE (Rio de Janeiro).
- CogSci 2027 https://cognitivesciencesociety.org/submissions/ : submissions Nov 20 2026 - Feb 1 2027, Bilbao July 28-31 2027.
- NeurIPS 2027: only "Europe" listed on neurips.cc future meetings; dates not official.
- ICLR 2028, EMNLP 2027, CoNLL 2027, BlackboxNLP 2027: no official dates found.
- TACL: rolling, https://transacl.org/index.php/tacl
