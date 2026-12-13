# The gate ranked words better but assigned worse probabilities

A learned gate decides how much of the next-word distribution comes from a network and how much comes from a count table. Before seeing the word, it measures the uncertainty of each distribution and their Jensen–Shannon divergence. The baseline uses one weight for every word. We fit both on the same development data.

![Paired loss effects on RFC and CORDIS](prefix.png)

| Panel | Scorer | Extra loss from gating, ordinary training | Log rank reduction × 1,000 | Loss saved by anchored training with gates |
|---|---|---:|---:|---:|
| RFC | dot | 11.04 [8.73, 13.41] | 4.70 | 8.95 [5.53, 11.95] |
| RFC | radial | 11.95 [9.71, 14.35] | 4.43 | 8.84 [5.93, 12.12] |
| CORDIS | dot | 3.49 [1.32, 5.75] | 3.14 | 6.65 [5.18, 7.88] |
| CORDIS | radial | 4.04 [1.85, 6.33] | 3.15 | 6.34 [4.77, 7.80] |

Loss is in millinats per target. Each rank interval also excludes zero. The gate moved the correct word up the list on geometric average while reducing geometric mean probability assigned to it. For example, a word can move from third to second while its probability falls from 20% to 15% if probability concentrates on the leading word. We have no per-token evidence here about which events drive the aggregate gap.

The registered gate criterion failed. On CORDIS even top-one accuracy fell versus the single weight. With gates on both sides, anchored training beat ordinary and shifted training on both log loss and rank. The fixed equal anchored blend also beat ordinary gating on loss, but its log-rank difference remained unresolved. Gating shifted development features failed to establish that the real features improve both metrics. No comparison selects a superior architecture.

We checked 144 training trajectories and 192 output archives across six starts, four orders and two scorers. Each panel contains 1,024 works of 150 targets each. Paired intervals resample starts, orders and documents or 166 funding calls, with adjustment across 72 tests. Organizations recur across calls. Both sources are opened. The audit reproduced all aggregate decisions. Retained summaries cannot independently refit the gate or identify the per-token mechanism.

[Protocol](PLAN.md) · [Rules](STATS.md) · [RFC metrics](rfc_scores.csv) · [CORDIS metrics](cordis_scores.csv) · [RFC tests](rfc_tests.csv) · [CORDIS tests](cordis_tests.csv) · [Audit](audit.log) · [Worked example](THEORY.md) · [Gate proof](proof/README.md)
