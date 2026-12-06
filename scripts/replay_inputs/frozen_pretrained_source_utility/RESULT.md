# Historical source confidence on a frozen language model

A lexical cache lowers ordinary next-token loss on host-held web text and later Federal Register issues. Adding the historical model's confidence in a stored token produces a small gain over lexical ranking and misses the prespecified improvement margin on every cohort. The matched query-only head leads on web and books. Even perfect allocation of the fixed cache mass to an available correct token leaves a sizable gap to the full-context model.

## Controlled comparison

The locked SmolLM2-135M checkpoint supplies both dense baselines and all features. The dense forwards share the same positions and the same 128 targets per window. The full input spans positions 0–1,022 and the cropped input uses the last 256 positions of that span. This is a comparison of two fixed forward windows, with causal masks throughout. The full and cropped histories grow within the scoring span.

Each cache arm receives identical lexical addresses, depth, age, duplication and cropped-model log probability for the proposed token. The source arm also sees the log probability assigned to that token at its actual historical occurrence and its difference from the cropped-model probability. The query arm instead gets query log probability squared and its interaction with match depth. Both fit six coefficients with the same objective and regularization, on three paired 75% host subsamples. All use the same 0.025 mixture weight selected by held development likelihood for the lexical arm. Where the address list is empty, the distribution stays equal to the cropped model.

The web split has 131,072 training and 49,152 validation targets. Split membership is exclusive by exact host and checked for exact training prefix overlap. Books and later Federal Register issues are separate from fit and calibration. Their document roster was previously used in the project, and individual text membership in SmolLM2 pretraining remains unknown. The Federal Register issues date from October 2025 to May 2026. The primary endpoint is ordinary next-token negative log-likelihood. Bootstrap 95% intervals resample hosts, books or issues, with an additional seed-and-group sensitivity estimate in the aggregate. The eight-group intervals describe these external panels.

## Likelihood and geometry

Each cell gives negative log-likelihood in nats per scored token, followed by perplexity in parentheses. Lower is better.

| Panel | Targets / groups | Local | Lexical | Query | Source | Fixed-dose oracle | Full |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Host-held FineWeb-Edu | 65,536 / 417 | 2.74880 (15.624) | 2.73314 (15.381) | 2.73242 (15.370) | 2.73263 (15.373) | 2.70189 (14.908) | 2.61557 (13.675) |
| Books | 98,304 / 8 | 3.35858 (28.748) | 3.35323 (28.595) | 3.35255 (28.575) | 3.35273 (28.581) | 3.32241 (27.727) | 3.25243 (25.853) |
| Federal Register | 98,304 / 8 | 2.52144 (12.447) | 2.43092 (11.369) | 2.43049 (11.364) | 2.43036 (11.363) | 2.38078 (10.813) | 2.13591 (8.465) |

Positive deltas favor the named improvement. Brackets give the paired 95% group interval.

| Panel | Lexical over local | Source over lexical | Source over query | Full over oracle |
| --- | ---: | ---: | ---: | ---: |
| Host-held FineWeb-Edu | +0.015659 [+0.012111, +0.019539] | +0.000503 [+0.000445, +0.000560] | -0.000217 [-0.000271, -0.000162] | +0.086316 [+0.076444, +0.096794] |
| Books | +0.005354 [-0.000755, +0.013036] | +0.000499 [+0.000449, +0.000549] | -0.000181 [-0.000241, -0.000112] | +0.069988 [+0.049794, +0.091148] |
| Federal Register | +0.090528 [+0.074903, +0.104019] | +0.000551 [+0.000407, +0.000698] | +0.000126 [+0.000036, +0.000215] | +0.244874 [+0.212362, +0.268429] |

The correct token appears among the candidate values on 24.3% of web, 16.1% of book and 43.2% of regulatory targets. On each such target, the oracle puts all 2.5% cache mass on that token. It is an upper bound on the target probability any reweighting of those addresses can attain at that dose. Full context still saves 0.070–0.245 nats/token over the oracle, with positive paired intervals in all three panels. Richer values, additional addresses and a different safe write mechanism could each change this bound.

The source and query score residuals align strongly. After centering scores within each valid candidate set, their pooled cosine ranges from 0.865 to 0.913 across panels and fits. This is a direct high-dimensional calculation over scores. It describes agreement in ranking corrections and supplies no evidence about the topology of the underlying hidden states.

For the frozen value intervention, correct candidate weight is transported to the first available incorrect value on positions with a positive matched transport dose. The source scores and total mixture weight stay fixed. This raises NLL by 0.0931, 0.1008 and 0.1178 nats on the 10,227 web, 11,893 book and 26,167 regulatory intervention targets, respectively. The matched transport dose is the smaller of the correct weight and the weight assigned to incorrect values other than the recipient. Moving the same dose from those other incorrect values to the recipient is an exact true-target loss sham. Returning the transported mass to its original positions checks restoration. This quantifies sensitivity to correct value mass in a probability mixture under a targeted edit.

## Formal guarantee and decision

For the probability mixture `q = (1 − a) p + a r`, each outcome satisfies `q_i ≥ (1 − a) p_i`. Taking logs gives the per-outcome excess loss cap `−log(1 − a)`. Averaging under the original distribution gives the same upper bound on forward KL. At the selected dose the cap is about 0.02532 nats. [Lean](FrozenCacheKLBudget.lean) checks the aggregate result for any finite positive normalized base distribution and nonnegative cache component, using only standard axioms. The bound is relative to the cropped base distribution and applies regardless of learned ranking. The study neither estimates full-to-cropped KL nor formalizes the behavior of the trained backbone.

The source-aware arm passes none of the six required cohort-by-comparator practical margin checks. Its small gains over lexical alone are below 0.002 nats/token everywhere, and its effects versus the query-only arm change sign. This result is specific to the six-feature frozen readout. Other source-aware representations and end-to-end KAM pretraining remain open. No new classic benchmark was scored in this frozen-read experiment.

HiPerGator reproduced the sealed aggregate byte for byte in an isolated scoring job. The feature capture used five RTX PRO 6000 jobs outside Bala.

[Protocol](PROTOCOL.md) · [Sealed aggregate](receipts/run/result.json) · [Data, model, and fit receipts](receipts) · [HiPerGator jobs](hpg-receipts.txt) · [Lean audit](FrozenCacheKLBudget.audit)
