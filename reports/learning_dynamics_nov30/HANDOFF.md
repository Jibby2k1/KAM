# KAM learning-dynamics handoff

November 30, 2026 · HiPerGator · [Experiment registry and raw receipts](../../docs/research/LEARNING_DYNAMICS.md) · [Benchmark scorecard](../../docs/research/BENCHMARKS.md#local-controls-on-full-benchmarks)

## What limited the fixed bank

A trained Llama fixed bank selects four constant values. Inside a region where the selected values stay fixed, its correction has the form

`correction = reference value + weighted sum of three value differences.`

The corresponding local Jacobian has rank at most three. The bound survives a fixed output projection. It applies to the adapter's correction and allows the full residual to carry the original token. The selected set can change at routing boundaries. The median numerical correction rank was three at all four fitted KAM sites and 64 in the parameter-matched linear and SiLU controls. [Lean statement and proof](../../docs/research/LearningDynamics.lean) · [Interactive derivation](https://www.raulv.dev/KAM/supports.html#support-rank) · [Jacobian audit](../../docs/research/LEARNING_DYNAMICS.md#a-linear-map-restores-rank-and-recovers-the-natural-panel-loss)

| Fitted Llama adapter | WikiText 512-token NLL ↓ | Python 512-token NLL ↓ |
|---|---:|---:|
| Fixed top-four bank | 1.78342 | 1.16340 |
| Full dot | 1.74192 | 1.09689 |
| Tokenwise SiLU | 1.73367 | 1.09041 |
| Tokenwise linear | 1.73093 | 1.08932 |

The fitted bank contributed most in early adapter layers. Limiting full dot to the current contextualized token preserved about 73% of its WikiText gain and 88% of its Python gain. The matched linear refit recovered the complete gain on both source panels. In the two hybrids, removing the local map increased loss by 0.163–0.214 nats across these panels. Removing only the bank missed the registered 0.005-nat utility criterion. The frozen Llama backbone supplies context to every adapter. [Causal history intervention](../../docs/research/LEARNING_DYNAMICS.md#most-of-the-gap-survives-a-one-position-read) · [Matched line and hybrid interventions](../../docs/research/LEARNING_DYNAMICS.md#a-linear-map-restores-rank-and-recovers-the-natural-panel-loss)

The best rank-three approximation preserved **74–94%** of squared linear-map norm. KAM's selected spans captured **15–23%**. Rank three also raised held-out WikiText/Python loss by **0.017/0.018 nats**, beyond the registered **0.01** margin. Rank eight used **87.9% fewer adapter weights** and raised loss by **0.0031/0.0033 nats**, within the margin. Both representational rank and the direction of the selected correction mattered. Lean also verifies the lower bound from the part of the correction outside an active span. [Span alignment](../../docs/research/LEARNING_DYNAMICS.md#kams-selected-value-spans-capture-little-of-the-fitted-correction) · [Rank intervention](../../docs/research/LEARNING_DYNAMICS.md#rank-eight-passes-the-short-natural-panel-quality-gate)

A best-case repair confined to observed BF16 routing ties would retain at most **30.16%** of the reference operator's squared norm in any measured cell. [Tie-repair upper bound](../../docs/research/LEARNING_DYNAMICS.md#repairing-observed-routing-ties-leaves-most-of-the-alignment-gap)

Fitting the three directions to model activations recovered **0.010 nats** on WikiText versus the isotropic span. It passed the 512-token WikiText quality margin and missed it on Python. High calibration energy alone gave an unreliable guide to cross-domain loss. [Activation-weighted control](../../docs/research/LEARNING_DYNAMICS.md#activation-weighting-improves-text-and-leaves-the-python-failure)

## Where the effect transferred

| Complete 8K perplexity ↓ | Untouched | Fixed KAM | Full dot | SiLU | Eight-position dot | Linear |
|---|---:|---:|---:|---:|---:|---:|
| WikiText-103 · 289,075 targets | 7.201 | 6.569 | 6.491 | 6.452 | 6.452 | **6.430** |
| GovReport · 2,047,873 targets | 6.859 | 6.101 | 6.140 | 6.112 | 6.103 | **6.097** |

Linear and eight-position dot both cleared the 0.5% improvement threshold versus full dot on both corpora. Compressing the trained linear adapter to rank eight removed **87.9%** of its weights and raised paired NLL by about **0.003 nats** on each full corpus. [Rank-eight full-corpus outcomes](../../docs/research/LEARNING_DYNAMICS.md#rank-eight-preserves-full-corpus-quality-within-the-registered-margin) On marked GSM8K, linear and SiLU gained **2.70** and **3.51 points** over dot. Both tied dot on GPQA Diamond. The HumanEval paired lower bounds of **−3.25** and **−2.44 points** missed the joint two-point guardrail. HellaSwag gave **77.76%** for SiLU, **77.83%** for dot and **77.00%** for fixed KAM. [Benchmark scorecard](../../docs/research/BENCHMARKS.md#local-controls-on-full-benchmarks) · [Full paired HellaSwag](../../docs/research/LEARNING_DYNAMICS.md#full-continuation-ranking-matches-the-dot-reference)

## Algorithmic generalization and adaptation

- Exact posterior supervision brought 64-token prediction KL close to zero. Randomized position origins cut 128-token KL by about 95% under both the learned-bank and the identical decoder-only architecture. With a fixed 256-token history, an in-range final phase restored exact-count response on two cohorts. Both readers missed the count criteria at 512 tokens. [Count interventions and sensitivity](../../docs/research/LEARNING_DYNAMICS.md#a-position-only-intervention-reverses-the-256-token-result) · [Length-transfer course visual](https://www.raulv.dev/KAM/evidence.html#length-transfer)
- An explicit prefix-only mixture reduced expected next-token loss by **0.148 nats** on independent switching episodes with a **0.011-nat** retention cost. Sharing the state of future switch hypotheses lowered CPU time from 216 to 34 ms on the short registered workload. The observed probability difference stayed below **2.15 × 10⁻¹⁴**. [Switching reference](../../docs/research/LEARNING_DYNAMICS.md#an-explicit-online-count-state-handles-the-hidden-switch) · [Compaction](../../docs/research/LEARNING_DYNAMICS.md#compact-cpu-filtering-preserves-the-full-predictive-law)
- At equal trainable count, the bank lost to SiLU by **0.024 nats** at 128 tokens. On 640 fresh episodes at 256 tokens, it led by **0.034 [0.029, 0.038] nats** under in-range phase alignment and trailed by **0.055 [0.051, 0.059] nats** in native coordinates. The late-switch cohort showed no clear 256-token gain under alignment. [Independent phase-controlled adaptation](../../docs/research/LEARNING_DYNAMICS.md#the-256-token-advantage-replicates-only-under-the-position-convention) · [Phase-by-width figure](https://www.raulv.dev/KAM/evidence.html#length-transfer)
- Under the same training row budget, expanding from **1,932** to **3,265–3,281** distinct unordered modular addition pairs recovered strict holdout accuracy from below **0.2%** to **100%** in all three reversal-exposed decoder fits. Repeating orders at high coverage reached 100% twice and 0.46% once. KAM stayed within the range of the two decoder controls. [Pair coverage and ordering experiment](../../docs/research/LEARNING_DYNAMICS.md#coverage-is-necessary-in-this-factorial-and-reversal-exposure-improves-consistency)

- On one small held-out Markov batch, all 18 trained-state and initialization Hessian actions passed a finite-difference check. The learned bank and identical-backbone decoder had nearly equal leading Hessian values after 1,024 updates. The true loss curvature and generalized Gauss–Newton curvature diverged in both. [Curvature measurement and scope](../../docs/research/LEARNING_DYNAMICS.md#the-bank-and-shared-backbone-control-have-similar-leading-hessian-values)

## Verified serving result

Aligned reuse from 4K to 8K matched **2,220,040 token losses per checkpoint** on 32 reserved GovReport sources. Median paired scoring time fell **22.24–23.29%** across the three variants. The shape contract is part of that claim. The earlier arbitrary-shape trace found drift at the MLP down projection. [Aligned contract and paired timings](../../docs/research/GOVREPORT_ALIGNED_PREFILL.md#exact-scoring-on-the-32-reserved-reports) · [Projection diagnosis](../../docs/research/GOVREPORT_MLP_SHAPE.md)

Rank-eight compression changed paired full-model 4K and 8K prefill by under **0.1%** on RTX and L4. [Rank-eight timing and memory](../../docs/research/LEARNING_DYNAMICS.md#rank-eight-weight-savings-leave-full-model-prefill-nearly-unchanged)

The matched 4K and 8K full-model profile found under **0.04%** paired time change from eliminating generated-index validation. Every one of **73,728** checked target losses matched bitwise across the two devices. [Portable measurement](../../docs/research/LEARNING_DYNAMICS.md#exact-generated-indices-have-negligible-full-model-cost)

The next decision is whether an explicit memory update helps on fresh natural evidence whose relevant history a strong matched local adapter cannot otherwise access. A Eurostat feasibility replay constructed **156** same-question pairs with different archived answers, spanning two indicators and ten months. The two independent oracles agreed on all 468 before, after and sham views. Release dates and values come from the archive. Local arrival is simulated. The next comparison holds prompts and trainable budget fixed and measures causal use of the retrieved state. [Natural-update fixture and next test](../../docs/research/RESEARCH_PLAN.md#next-decision-on-learned-updating-with-natural-evidence)

The learning-dynamics agenda remains the basis for work on geometry, training trajectories and longer-run interference. [Current research plan](../../docs/research/RESEARCH_PLAN.md) · [Formal verification index](../../docs/research/FORMAL_VERIFICATION.md)
