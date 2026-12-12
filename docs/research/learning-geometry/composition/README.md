# Learning how much to copy and which words to favor

Both improvements survive the combination. Adaptive routing adds 22–25 millinats per token beyond the learned gate. The gate adds 31–43 beyond adaptive routing. Much of the distribution benefit already comes from a constant blend. Only Web shows detectable overlap between the improvements.

![Paired gains and signed interaction](composition.png)

## Matched comparison

Each number is a mean improvement in natural log score times 1,000. Positive means lower cross-entropy. The reference for both individual improvements and the joint gain is the original mass with one-token copy. Brackets give paired 95% intervals.

| Opened panel | Targets | Gate alone | Adaptive alone | Joint | Joint over gate | Joint over adaptive | Interaction |
|---|---:|---:|---:|---:|---:|---:|---:|
| Web | 53,999 | 31.92 | 23.35 | 54.37 | 22.44 [17.77, 27.33] | 31.02 [27.63, 34.52] | −0.905 [−1.508, −0.316] |
| APNIC | 68,510 | 38.01 | 23.32 | 60.91 | 22.90 [18.29, 28.20] | 37.59 [34.00, 41.60] | −0.420 [−1.043, 0.169] |
| DataCite | 36,896 | 42.74 | 25.05 | 67.79 | 25.05 [18.52, 32.37] | 42.74 [37.95, 48.06] | 0.0003 [−0.826, 0.686] |

With the same learned mass, the joint rule also beats each control on every seed and panel. The constant uses one fitted fraction wherever the distributions differ. The routing sham draws a fit-frequency weight within suffix length class using a prefix hash. The slot sham rotates long-match weights within one-token candidates while keeping the adaptive fraction fixed.

| Panel | Over constant | Over routing sham | Over slot sham |
|---|---:|---:|---:|
| Web | 0.83 [0.20, 1.42] | 1.45 [0.80, 2.09] | 39.51 [32.91, 46.34] |
| APNIC | 2.91 [2.22, 3.65] | 3.85 [3.12, 4.63] | 45.30 [38.02, 53.52] |
| DataCite | 3.13 [2.27, 3.92] | 4.74 [3.29, 6.35] | 58.38 [47.49, 70.92] |

## Why the interaction is small

For the realized token let p be the decoder probability, C the empirical one-token continuation probability (bank frequencies if no key matches), and L the analogous longest match up to four tokens. D = C + u(L − C) uses a frozen fraction selected by match length, support and total variation. The gate always sees intact C. Write a for the original mass, m for the learned mass and Q(t,q) = (1 − t)p + tq. For log Q(t,C + u(L − C)), differentiating first by u gives t(L − C)/Q. Differentiating by t gives p(L − C)/Q². Equivalently, expanding the two products gives the exact finite interaction

    I = log [ Q(m,D) Q(a,C) / (Q(m,C) Q(a,D)) ]
      = log [ 1 + p(m − a)(D − C) / (Q(m,C) Q(a,D)) ].

Thus I is positive when both changes move in the same direction for the realized word. It measures how much the gate changes the distribution benefit. The cross-entropy interaction reverses sign. The signed terms below average over all targets, taking zero outside the indicated case.

| Panel | Less mass, word boosted | Less mass, word cut | More mass, word boosted | More mass, word cut |
|---|---:|---:|---:|---:|
| Web | −4.587 | +3.575 | +0.359 | −0.252 |
| APNIC | −3.911 | +2.969 | +0.823 | −0.301 |
| DataCite | −3.424 | +3.012 | +0.704 | −0.291 |

Copying less weakens both the reward for a useful boost and the damage from cutting the realized word. The first effect dominates on Web. On DataCite positive and negative contributions are each about 3.72 in magnitude. Their cancellation masks substantial token-level changes. Intervals crossing zero do not establish exact additivity.

## Conditional costs

For the observed earlier bank B, Q(B) = (1 − t)p(B) + t. Redistributing within B at fixed t leaves that event probability unchanged. Outside B the conditional word law is exactly the decoder's, so the entire excess loss is the event cost −log(1 − t). Inside B the excess loss splits into log[p(B)/Q(B)] plus log[p(y|B)/Q(y|B)]. A present word excluded by C is also excluded by L since its slots are a subset. Such a word pays the same total −log(1 − t), despite being a bank hit. Neither case has any interaction. Average costs below are means of individual penalties. Convexity means a lower mean mass need not reduce mean cost.

| Panel | Absent count | Absent cost, original → learned | Excluded hit count | Excluded cost, original → learned | Joint over adaptive, all hits |
|---|---:|---:|---:|---:|---:|
| Web | 20,372 | 161.26 → 105.94 | 2,531 | 224.78 → 249.25 | 16.30 [9.36, 23.53] |
| APNIC | 26,370 | 152.66 → 114.06 | 3,571 | 221.84 → 273.81 | 36.95 [28.29, 45.32] |
| DataCite | 13,711 | 150.23 → 125.58 | 2,009 | 236.04 → 294.28 | 53.44 [42.42, 62.08] |

The excluded-hit cost increases on average on all three panels. One Web seed reverses that pattern. These outcome-defined strata explain losses and cannot be used to route predictions.

## Scope and data guide

Three fixed step-8832 decoders scored the same targets. The original schedule, constrained full gate, constant and adaptive tables were frozen. Each parent was reproduced exactly using its own arithmetic. Summing slot fractions versus dividing collapsed counts changed common-arm group sums by at most 2.28 × 10⁻¹³ nats. The cross consistently uses summed fractions.

The 24,000 paired bootstrap draws resample 64 Web hosts, 44 APNIC dates or 31 DataCite dates within each panel, preserving all seeds and arms. Each draw divides seed-averaged summed scores by sampled counts. Central percentile intervals condition on fitted models. The decision required positive gains in every seed and lower bounds above zero on every panel against both parents, and separately against all three controls. No multiplicity adjustment. This opened diagnostic cannot establish new-source transfer, independence of mechanisms or a training benefit.

In [scores.csv](scores.csv), o and g prefix original and learned mass. Arm values are gains over the frozen decoder, base is decoder loss, and over_* is joint minus comparator. I, positive and negative are signed interactions. Strata use conditional denominators except the four up/down rows, which contribute per all targets. Counts average over seeds. Mass and fraction are proportions. Other scores are millinats per token. The last three columns report individual seeds.
