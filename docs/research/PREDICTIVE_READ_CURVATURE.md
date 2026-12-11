# Does a prediction-aware optimizer improve a frozen retrieval head?

A memory can change its preference among older text positions while barely changing the predicted next token. We tested whether measuring curvature after those memory choices reach the prediction gives a better update direction.

Consider two routes that emit the same token. If their probability masses change by (u) and (v), the token's mass changes by (u+v). Equal and opposite changes cancel even if the two routes each move substantially. With initial masses (a,b>0), the Fisher curvature before the merge is (u^2/a+v^2/b), and after the merge it is ((u+v)^2/(a+b)). Their difference is ((bu-av)^2/[ab(a+b)]). Equality holds exactly when the routes change by the same relative amount. [Lean proof](PredictiveCollision.lean)

![The two readers' output and route Fisher spectra have similar shapes at different magnitudes, and held log-loss intervals for tested directions overlap zero.](../demo/predictive-read-curvature.png)

## The comparison

We froze a retention GRU reader and the archived dot-attention reader. For each of three seeds per reader, we divided its score into eight coordinate blocks. One coefficient per block starts at the original score gain, reconstructing the saved per-host likelihood. The dot score still averages its original heads. This exposes a small but nontrivial parameter-space metric.

The directions are one bias-corrected Adam update with zero decay, damped predictive Fisher, damped route Fisher before the token merge, and a coordinate-permuted copy of predictive Fisher. We use 48 hosts to estimate directions, 40 disjoint hosts to choose damping and match exact **predictive KL**, and another 40 to measure log loss. These are separate groups within the already-open development archive. The tested calibration distances are 2, 10 and 50 micro-nats per target. KL is measured on the changed token probabilities, including cancellations where classes emit the same token.

## What the directions achieved

Positive values improve log loss. Intervals are paired 95% host-bootstrap intervals across the three seeds. The table compares predictive Fisher directly with Adam at the same calibration KL.

| Frozen features | Calibration KL (µnats/token) | Predictive Fisher over matched Adam (millibits/byte) |
| --- | ---: | ---: |
| GRU | 2 | −0.011 [−0.034, 0.009] |
| GRU | 10 | −0.017 [−0.074, 0.029] |
| GRU | 50 | −0.011 [−0.172, 0.122] |
| Dot | 2 | −0.019 [−0.040, 0.004] |

The dot head did not reach either larger budget for all three seeds and all four methods under the registered search. Those budgets give no complete paired outcome. At the smallest dot budget, calibration KL was matched, while mean measured evaluation KL was 2.08 for Adam, 3.15 for predictive Fisher, 5.01 for route Fisher, and 2.87 for the permutation, in µnats per token. For GRU at the 10 µnat budget, the mean evaluation distances were 10.66–10.79. A matched calibration distance can transfer unevenly, depending on the state and update.

The predictive Fisher trace is 63–69% of the route Fisher trace across the six evaluation spectra. The spectrum shapes are similar in these eight coordinates, and the two Fisher updates produce nearly identical absolute loss changes for GRU. The observed KL is about 89% of its local quadratic estimate at the smallest GRU budget and about 53% for predictive Fisher at the largest. Exact calibration KL matters once the bounded score map leaves its immediate neighborhood.

The advance rule required predictive Fisher to beat every matched control by at least 0.5 millibits per byte at two budgets, with positive paired intervals and gains in all three seeds. Neither reader advances. The result concerns **one update of a frozen eight-parameter read** on archival text. It gives no evidence about a full-network optimizer or independent-source transfer.

The GRU cells completed in HPG array 55223245. The three dot cells initially stopped before scoring on a head-axis mismatch. The corrected dot-only array 55223352 passed the likelihood reconstruction and completed. These jobs used the RTX partition and made no new Bala reservations. [Aggregate results and spectra](PREDICTIVE_READ_CURVATURE_RESULTS.json) · [Earlier frozen read leverage](RECURRENT_READ_LEVERAGE.md)
