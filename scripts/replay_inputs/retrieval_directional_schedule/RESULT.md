# Directional leverage improved and the ranking gain missed the gate

The weighted schedule reduced the predeclared directional leverage proxy by **2.74%** relative to unweighted logdet. On the actual shifted held contrasts, the exact normalized leverage fell **1.65%**. Strict ranking accuracy moved from **92.78% to 93.02%**, a paired difference of **+0.24 percentage points** with conditional 95% interval **[−1.18, +1.84]**. Complete-query accuracy was 71.67% and 71.25%, respectively. The registered sign-improvement gate missed.

| Schedule | Shifted target pairs | Shifted target complete query | Ordinary target pairs | Ordinary reverse pairs |
| --- | ---: | ---: | ---: | ---: |
| Minimum specified directional leverage | 93.02% | 71.25% | 89.83% | 90.76% |
| Maximum unweighted logdet | 92.78% | 71.67% | 90.35% | 92.15% |
| Mean of four fixed uniform offsets | 93.74% | 73.80% | 91.88% | 93.51% |

For the primary shifted panel, the weighted minus uniform contrast was **−0.72 points** [−2.40, +1.38]. Weighted NLL was 2.950 and logdet NLL was 3.427 within that same shifted panel. The weighted minus logdet difference on ordinary target pairs was **−0.52 points** [−2.40, +1.08]. The descriptive reverse-direction difference was **−1.39 points** [−2.60, −0.28], even though the reverse-direction observations and schedule were identical across arms. The trained low-rank parameters are shared across the two directions.

The pre-label freeze selected distinct weighted and unweighted offsets on three of five seeds. In the other two seeds the models replayed bit-identical from equal schedules. Thus the fixed design allowed at most three favorable seeds for this comparison, below the registered four-seed requirement. The held result had two positive seeds, one negative and two exact-zero differences. Both the sample and numerical thresholds were preserved. The observed pair contrast also fell short of the registered +2-point magnitude.

## Exact directional evidence

| Unit-trace leverage evaluation | Weighted | Logdet | Uniform mean |
| --- | ---: | ---: | ---: |
| Fixed externally supplied contrast prior | 12.39352 | 12.74232 | 13.29410 |
| Realized shifted target feature covariance | 10.34649 | 10.51970 | 11.14359 |
| Realized ordinary target feature covariance | 9.93527 | 9.88088 | 10.37175 |

These are exact rational leverage calculations rounded in the table. The prior is supplied before any codebook or label. The realized contrasts are computed only after the fit seal. The two held target scorecards use the same source edges. One is the ordinary presentation and the other applies the fixed fourfold scaling to the last three local query and key coordinates and recomputes true signs using the unchanged teacher. They form a paired controlled transformation rather than independent datasets.

The equal-trace fixture constructs two rank-two Gram matrices from four nonzero integer rows per arm. For ridge one, `diag(5,5)` has determinant 36 and e₂ leverage 1/6. `diag(1,9)` has determinant 20 and e₂ leverage 1/10. Logdet and directional leverage prefer different arms in this exact fixture.

Full source admitted all fixed ranks and marginals. The 60 registered condition fits and held scoring took 29.13 seconds on one deterministic CPU thread, including exact source reconstruction. The source-only 60 determinant and inverse-or-determinant checks totaled 1.96 seconds in the separately timed bracket. The smaller preregistered toy stopped before training because one key vector repeated. No seed was substituted. The result applies to generated binary64 rank-three label fitting at a fixed budget and the stated known covariance direction.

## Exact receipts

- Protocol `905ef17bd44eb1f3c8fab6fb5f095682e474ee2225a4d140af3ef2cb01f244aa`.
- Pre-label source `b560c9a87f9546bb97902e94a1265178416f54214730d51481a9b7d37d35a778`.
- Exact matrix timing `2365d62fbbac804bf1a77e46b0d81fe1eb6a54e407015b205f44cd2f9669ff9b`.
- 60-cell before-held seal `4e7d208badcb217b6ae9bb33a5db4da2829faa56f68cebfd2df7def0abe6a9c2`.
- Full aggregate `a9ba4bc67b8318236ed41e77794da9f164842868c498f528b0cffdc3adfa4f8a`.
- Original toy source stop and equal-trace fixture `f594ad9ea8729b54c9a88f5bae62266b9cc21be38034e15784b572eb4b9717a6`.
- Independent no-refit exact audit `427682a5707486409563bd5928b462c97c3a3f382308483a96050a91afd9a842`. A second exact inverse method reproduced every prior and empirical leverage. Direct floating scoring and an integer-count bootstrap verified a seven-pair gain over 2,880 gauge/pair trials and two fewer complete queries over 480 gauge/query trials.
