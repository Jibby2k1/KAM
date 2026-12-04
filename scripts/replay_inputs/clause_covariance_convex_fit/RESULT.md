# Certified direct ridge improves early clause-pair accuracy

On generated families with 8, 12, and 16 clauses, fitting the direct covariance matrix to a certified ridge-logistic objective raises strict accuracy by **9.256 percentage points [9.100, 9.411]** over the trained factors, averaged across the first three label budgets. At 8,192 labels, the gain is **0.469 points [0.314, 0.625]**. Both simultaneous 95% lower bounds clear the registered −2-point noninferiority floor. [Frozen protocol](PROTOCOL.md) · [Held aggregate](convex-fit.safe.json.gz)

![Strict paired accuracy, held logistic loss, and the registered ridge-minus-factors contrasts on generated families of unseen lengths.](../../../docs/demo/media/clause-covariance-convex-fit.png)

| Distinct labeled families per fit | Trained factors, AdamW | Direct matrix, AdamW | Certified direct ridge |
| ---: | ---: | ---: | ---: |
| 128 | 73.93% | 70.10% | 98.24% |
| 512 | 97.68% | 87.33% | 99.98% |
| 2,048 | 98.84% | 98.78% | 100.00% |
| 8,192 | 99.53% | 99.96% | 100.00% |

Strict accuracy requires the correct rank in both clause relabelings with the shared stock margin included. Each budget pools 36,864 held families across 12 paired fits and three equally sized unseen lengths. The early ridge-minus-factors effect is positive in all 12 fits. At the final budget it is positive in five and zero in seven. The intervals use 20,000 paired whole-family draws within fixed fit, length, and gap strata. Held logistic loss at the final budget is 0.01163 for ridge, 0.01870 for the trained factors, and 0.07458 for direct AdamW. [Vector figure](../../../docs/demo/media/clause-covariance-convex-fit.pdf)

Every arm sees the same labeled prefixes and has access to the same 4×4 matrix-score family. The direct models use 16 trainable coefficients, and the factorized model uses 270. The two AdamW fits take one pass through the common label order with learning rate 0.045 and weight decay 0.001. Ridge solves a separately regularized objective from zero at each prefix and can revisit that prefix. An independent four-seed development comparison selected $\lambda=0.0001$ with 36,544 of 36,864 correct family-budget evaluations. The held comparison measures the joint effect of the solver and its penalty under the allowed computation. It leaves their separate contributions unresolved. The generated labels follow a rank-one interaction, so the result applies to this controlled learning problem. [Development choice](ridge-choice.safe.json) · [Prior AdamW choice](../clause_covariance_parameterization/selected-rates.safe.json) · [Earlier norm and direction result](../clause_covariance_parameterization/GAIN_DIRECTION_RESULT.md)

## Certificate and reproduction

The ridge objective has strong convexity $\lambda>0$. The squared Frobenius norm of its gradient divided by $2\lambda$ bounds the objective gap. The independent checker recomputed the training objective and gradient for all 48 held-study ridge checkpoints. Its largest bound was **$9.333084262140291\times10^{-9}$** against the $10^{-8}$ threshold. The ridge solver's internally computed maximum was $9.333084262141259\times10^{-9}$, and the maximum difference between the paired bounds was $5.69\times10^{-21}$. Each fit used at most nine Newton updates. The independent development check covered another 48 ridge checkpoints, with largest bound $7.214696810559147\times10^{-9}$. These are objective certificates evaluated in FP64. [Runner](run_convex_fit.py) · [Generated fixture](fixture_convex_fit.py) · [Related checked ridge bound](../retrieval_directional_ridge_certificate_lean/README.md)

Two independent CPU runs on Torch 2.10.0 with one thread reproduced the development and main-fit lock bytes, all 48 development and 144 main checkpoint commitments per run, and both aggregate outputs. The gzip receipt uses zero timestamp and omits the stored filename. The plotting script verifies the uncompressed receipt digest and recomputes equal-length pooling before drawing. [Plotting script](plot_clause_convex.py)

| Replay input or output | SHA-256 |
| --- | --- |
| Protocol | `053289fc555f60030990b65063050ef60cec541391908600d7fa0590b7a18123` |
| Convex fit runner | `c8f1a776801dd67429137cfda74920f63d9c408ac233afe24a327a178c658f4b` |
| Shared generator | `3c0eb6c8a3f80568eb5420c6ab188d8516ea56bc81f462c71a927df258a65110` |
| Prior parameterization runner | `b861196d5edaf10cbbcc255367e7f649dec07956815c67dd3347b23664ae799d` |
| Prior AdamW choice | `165c096272efd6f4c0780191ee3476f4bcc36c50f7929dd7c89568decb5c8fe3` |
| Development fit lock | `de0f754f21da64fea6db2949aa8b27014c0bbf29cee0b8fcdc9b0db53d8934ba` |
| Development ridge choice | `7650a403ea5f2b5ba25842ad0fe7b13e7382293ea4ab5026bd3e34a1e6ba9e5c` |
| Main fit lock | `6a3297302a52525eca06ae2de3badf887786b18847a9554c8930a895b571edf5` |
| Held aggregate, uncompressed | `6a7e765fa1ce488ff6e7f9c17f7ccf08a391ca1871110f724c4c170c3f8901c9` |
| Held aggregate, gzip | `2c2f69035b0481570aa1e984346719729eff85339a27dfd40e1233138b92c62b` |

~~~sh
python -B plot_clause_convex.py --receipt convex-fit.safe.json.gz --output clause-covariance-convex-fit
~~~
