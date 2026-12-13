# How quickly can a decoder learn to trust its state?

On books, updating trust after each observed token beat both predictors individually and their fixed equal blend for both decoder families. Dot perplexity fell from 210.11 with fixed blending to 209.54 with updates. Across nine previously examined sources and two architectures, updating beat fixed blending in 12 of 18 comparisons. Six were unresolved. Neither architecture met the full rule. Reuters and reviews still lost ground to odds alone, and the advantage over fixed blending was uncertain on manuals and reports.

![Weight trajectories and prediction savings by source for dot and radial decoders](posterior.png)

## The first rare token changes the vote

The decoder estimates whether the next token belongs to a group of 208 vocabulary entries that each occurred fewer than ten times as a training target. On 1,535 XSum windows with a rare token, the average vote for the centered state predictor rose from 44.9% just before the first such token to 71.6% on the next prediction for dot. Radial moved from 45.3% to 71.7%. These are averages conditioned on what happened. The weight update is an explicit inference rule applied to frozen models.

On Reuters, none of 153,600 targets belonged to that group. Yet dot still gave the centered predictor 42.0% of the vote on average in the last quarter of each window. Using the centered predictor alone cost 1.680 bits per 1,000 bytes compared with odds alone. Updating weights cut that penalty to 0.744, a 56% reduction. Carrying trust across 32 windows in a retrospective calculation cut it to 0.097, a 94% reduction. Much of that apparent protection required feedback from other windows.

On books, only 504 of 1,024 excerpts contained a rare target. Starting over for every excerpt saved 6.010 bits per 1,000 bytes over odds alone for dot. Sharing trust across 32 excerpts saved 4.765. The sequence reset beat the fixed blend by 1.382 [0.984, 1.801] for dot and 1.346 [0.953, 1.775] for radial. The comparison with shared feedback is descriptive.

## What can we claim?

Updating weights beat odds alone on seven of nine sources for both models. On BillSum even a fixed blend produced a similar result. Against the centered predictor, updating won eight comparisons and lost six. Against delayed feedback it won four and lost three. The one-token timing effect from the earlier centering study concerned the state signal itself. Here the state signal is on time in every blend, and immediately updating its weight has no consistent advantage.

Both architectures passed ten of twelve required gain comparisons and failed both low-exposure tolerances. This experiment isolates a property of combining predictions on observed text. It leaves a KAM-specific advantage, an improvement in training, and transfer to unseen sources unestablished.

## What changes at prediction time?

We froze the [two predictors from the centering study](../causal-centering/README.md). A uses adjusted rare-token odds. C also uses the hidden state’s current advice minus its running average so far. C starts with a zero correction at each new sequence. Both distribute probability in precisely the same way inside the rare and common groups. All differences in token loss therefore come from predicting which group contains the next token.

We compare three ways to combine them. F averages their next-token probabilities equally at every step. P starts at equal weights and updates after observing each actual token. D waits one extra token for the same feedback. All three see the same text prefix. The only difference between P and D is the timing of the weight update. The experiment uses observed text throughout. Free generation can produce different feedback.

If C assigns the observed token three times as much probability as A, multiply the odds in favor of C by three for the next prediction. A weight of 50% becomes 75%. The [derivation and Lean proof](proof.md) show that the total extra cost of this rule over choosing the better of A and C in hindsight is at most one bit per sequence. The guarantee applies to the cumulative loss. It gives no per-token assurance or advantage over F.

## Design and limitations

Each reset clears both the running average and posterior. We use one 150-target window per unit for Reuters, reviews, XSum, arXiv, C4 and BillSum, and full scored excerpts for books, manuals and reports. The decoder has at most 150 tokens of context. The recurrent statistics can outlast this context. A separate retrospective calculation resets the posterior only every 32 units while keeping the centering reset unchanged. Those units can share a source. This calculation uses the exact sequence identity and measures a different feedback regime.

Nine paired starts per decoder, no new fitting, nine previously examined sources. For each contrast we jointly resample starts and blocks of 32 units with replacement, using 180,000 draws and the ratio of total loss saved to total bytes. Two-sided 95% intervals use a Bonferroni correction across 72 comparisons. A win requires a positive lower bound and at least eight favorable starts. Reverse both conditions for a loss. These intervals cover sampling variability under the block design. The sources were selected after earlier results, so these are diagnostics.

For each decoder, the [decision rule](PLAN.md) requires P to beat both A and F on XSum, arXiv, C4, books, manuals and reports. On both Reuters and reviews the lower bound and at least eight starts must exceed −0.25 bits saved per 1,000 bytes versus A. That tolerance allows an extra bit per 4,000 bytes. BillSum and the comparisons against C and D are diagnostic.

[Aggregate scores](summary.csv) · [Intervals](tests.csv) · [Weight trajectories](paths.csv) · [Independent checks](independent.log). Replays require private inputs and prior experiment files.

## Why consistent advice helps

Imagine one token favors the centered predictor by four to one. The next token could either reinforce that evidence or undo it. How costly is that difference? We can answer without inspecting any weights inside the network.

Write $g_t=\log(c_t/a_t)$ for the observed token’s log likelihood ratio and $G=\sum_t g_t$. Define $h(x)=\log\cosh(x/2)$. Relative to A, a fixed equal blend gains $\log((1+\exp(g_t))/2)=g_t/2+h(g_t)$ nats per token. The posterior uses the same formula once for the whole sequence, with $G$ in place of $g_t$, by the [sequence identity](proof.md). Subtracting cancels the linear term exactly.

$$
L_F - L_P = h(G) - \sum_t h(g_t).
$$

The first term measures accumulated evidence favoring either predictor. The second measures how strongly individual tokens favor one or the other. If all ratios point in one direction, the first term wins or ties because $\cosh(u+v)=\cosh(u)\cosh(v)+\sinh(u)\sinh(v)$ and the last product is nonnegative for like signs. If the evidence cancels exactly, the posterior loses unless the predictors assigned the same probability to every observed token.

For two observations the likelihood ratio of P to F is exactly $1+\tanh(g_1/2)\tanh(g_2/2)$. Two four-to-one observations in the same direction yield 1.36. Opposite observations yield 0.64. In the small-signal limit, scaling all log ratios by $s$ at fixed length gives a leading advantage of $s^2\sum_{i<j}g_i g_j/4$ with remainder of order $s^4$. This describes agreement across positions. It is not an estimate of mutual information.

The comparison is unchanged by reordering a fixed list of likelihood ratios. Reordering words can change the list itself. P versus D separately measures the effect of delaying the feedback.

[Agreement.lean](Agreement.lean) verifies the likelihood difference for two observations, all three sign cases and the finite same-direction inequality. Its [audit](agreement.log) covers six statements. The log-cosh reformulation and expansion above are analytic derivations. [Exploratory accounting](coherence.csv) reports the two terms in bits per 1,000 bytes. The individual term is recovered from the fixed blend’s loss and the two expert losses. It was derived after submission and adds no decision tests.

## Perplexity

Lower is better. Compare columns within each row. The rare count is the number of actual rare targets.

| Source | Decoder | Rare / targets | A odds | C centered | F fixed | P posterior | D delayed |
|---|---|---:|---:|---:|---:|---:|---:|
| Reuters | dot | 0 / 153600 | 120.25 | 120.55 | 120.40 | 120.38 | 120.38 |
| Reviews | dot | 36 / 153600 | 193.59 | 193.94 | 193.75 | 193.74 | 193.74 |
| XSum | dot | 4846 / 230400 | 131.32 | 127.88 | 128.41 | 128.29 | 128.29 |
| arXiv | dot | 4279 / 230400 | 126.61 | 125.52 | 125.76 | 125.65 | 125.64 |
| C4 | dot | 4547 / 230400 | 202.99 | 199.58 | 199.93 | 199.80 | 199.79 |
| Books | dot | 2994 / 276359 | 212.03 | 210.04 | 210.11 | 209.54 | 209.54 |
| Manuals | dot | 15722 / 368852 | 620.71 | 612.77 | 610.85 | 611.57 | 611.71 |
| Reports | dot | 1511 / 242889 | 122.47 | 122.11 | 122.02 | 122.01 | 122.01 |
| BillSum | dot | 1121 / 76800 | 81.55 | 81.37 | 81.17 | 81.22 | 81.20 |
| Reuters | radial | 0 / 153600 | 118.38 | 118.64 | 118.51 | 118.50 | 118.50 |
| Reviews | radial | 36 / 153600 | 188.06 | 188.48 | 188.26 | 188.24 | 188.24 |
| XSum | radial | 4846 / 230400 | 128.60 | 125.23 | 125.77 | 125.64 | 125.63 |
| arXiv | radial | 4279 / 230400 | 126.81 | 125.83 | 126.04 | 125.94 | 125.93 |
| C4 | radial | 4547 / 230400 | 200.10 | 196.76 | 197.12 | 196.98 | 196.97 |
| Books | radial | 2994 / 276359 | 208.15 | 206.13 | 206.25 | 205.70 | 205.70 |
| Manuals | radial | 15722 / 368852 | 635.05 | 626.42 | 624.62 | 625.19 | 625.30 |
| Reports | radial | 1511 / 242889 | 119.86 | 119.47 | 119.41 | 119.40 | 119.40 |
| BillSum | radial | 1121 / 76800 | 85.76 | 85.51 | 85.36 | 85.40 | 85.39 |

## Posterior savings

Positive values favor P. Units are bits per 1,000 scored bytes with adjusted intervals.

| Source | Decoder | vs A | vs C | vs F | vs D |
|---|---|---:|---:|---:|---:|
| Reuters | dot | -0.744 [-0.846, -0.623] | 0.935 [0.757, 1.092] | 0.085 [0.059, 0.110] | 0.002 [0.001, 0.002] |
| Reviews | dot | -0.380 [-0.478, -0.278] | 0.505 [0.387, 0.626] | 0.039 [0.025, 0.054] | 0.001 [-0.008, 0.005] |
| XSum | dot | 11.808 [10.867, 12.792] | -1.624 [-1.765, -1.455] | 0.462 [0.281, 0.647] | -0.019 [-0.028, -0.009] |
| arXiv | dot | 3.630 [2.809, 4.620] | -0.465 [-0.744, -0.145] | 0.438 [0.246, 0.695] | -0.014 [-0.037, 0.001] |
| C4 | dot | 7.761 [6.710, 8.949] | -0.534 [-0.797, -0.075] | 0.325 [0.004, 0.585] | -0.024 [-0.059, -0.004] |
| Books | dot | 6.010 [4.211, 8.003] | 1.208 [0.868, 1.579] | 1.382 [0.984, 1.801] | 0.002 [-0.007, 0.009] |
| Manuals | dot | 9.665 [7.251, 12.378] | 1.272 [-0.004, 2.986] | -0.770 [-1.772, 0.133] | 0.142 [0.017, 0.282] |
| Reports | dot | 1.682 [1.204, 2.169] | 0.345 [0.180, 0.523] | 0.026 [-0.043, 0.103] | 0.006 [-0.016, 0.029] |
| BillSum | dot | 2.655 [0.776, 5.267] | 1.238 [-0.413, 3.532] | -0.338 [-0.838, 0.181] | -0.113 [-0.383, 0.101] |
| Reuters | radial | -0.654 [-0.839, -0.488] | 0.810 [0.573, 1.084] | 0.069 [0.036, 0.111] | 0.001 [0.001, 0.002] |
| Reviews | radial | -0.461 [-0.560, -0.365] | 0.637 [0.511, 0.797] | 0.063 [0.040, 0.101] | 0.001 [-0.003, 0.005] |
| XSum | radial | 11.799 [10.810, 12.883] | -1.622 [-1.782, -1.460] | 0.525 [0.331, 0.723] | -0.017 [-0.030, -0.006] |
| arXiv | radial | 3.267 [2.540, 3.983] | -0.418 [-0.676, -0.118] | 0.370 [0.201, 0.559] | -0.010 [-0.031, 0.002] |
| C4 | radial | 7.684 [6.601, 8.885] | -0.557 [-0.826, -0.076] | 0.340 [0.025, 0.603] | -0.022 [-0.055, 0.001] |
| Books | radial | 6.022 [4.254, 8.006] | 1.056 [0.732, 1.429] | 1.346 [0.953, 1.775] | 0.003 [-0.005, 0.010] |
| Manuals | radial | 10.201 [7.292, 14.029] | 1.289 [-0.121, 3.425] | -0.589 [-1.761, 0.649] | 0.118 [0.018, 0.312] |
| Reports | radial | 1.741 [1.257, 2.234] | 0.267 [0.104, 0.437] | 0.035 [-0.032, 0.114] | 0.011 [-0.009, 0.035] |
| BillSum | radial | 2.765 [0.970, 5.075] | 0.862 [-0.403, 2.747] | -0.306 [-0.764, 0.170] | -0.083 [-0.362, 0.113] |
