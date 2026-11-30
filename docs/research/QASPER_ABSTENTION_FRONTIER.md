# Exact abstention limits for the 32-query Flash window

A shared first-token threshold needs **3.03 supported answer F1 points** to recover at least five percentage points of native abstention on the recorded QASPER test panel. The minimum is exact for the recorded scores and grader outputs. Checkpoint-specific thresholds selected on disjoint development papers recovered **3.92 percentage points** at a **0.81-point F1 cost** in an exploratory replay of the same test panel. [Original frozen comparison](QASPER_ABSTENTION_CALIBRATION.md#fresh-paper-results) · [Exact replay](../../results/general_benchmarks_evidence_loss/qasper-abstention-frontier.json)

![QASPER cutoff trade-offs between extra correct abstention and supported answer F1 loss](../../results/general_benchmarks_evidence_loss/qasper-abstention-frontier.png)

## A cutoff bound with ties

Let $s_i$ be the first-token margin for seed-paper outcome $i$. Let $g_i=1$ for a native unanswerable case that the original decode failed to abstain on, and $g_i=0$ elsewhere. Let $c_i$ be the original publisher F1 on a supported case, and zero on native unanswerable cases. The canonical override has zero F1 on supported cases. For cutoff $\tau$, new abstention and the incurred loss are $G(\tau)=\sum_{s_i\ge\tau}g_i$ and $C(\tau)=\sum_{s_i\ge\tau}c_i$. Divide by the corresponding native and supported outcome counts and multiply by 100 to obtain points.

Sort the scores of recoverable cases descending. The score $b$ of the $k$-th case is the highest feasible cutoff for a target of $k$ new abstentions. There are fewer than $k$ recoverable cases strictly above $b$, and at least $k$ at or above it. Lowering the cutoff can only add cases with nonnegative cost. Thus recovery of $k$ outcomes under a cost budget $B$ is feasible exactly when $C(b)\le B$. Tied scores enter together. Any strictly increasing remapping preserves all attainable decision sets on this finite panel. [Lean proofs](AbstentionFrontier.lean)

On the test panel, $102/20=5.1$ means at least six actual recoveries. The sixth recoverable margin is **−0.875**. Five cases are strictly above it and six meet it. The resulting **6/102 = 5.88 percentage points** cost **3.031151 F1 points**. A two-point F1 budget admits at most four recoveries, or **3.92 percentage points**.

## Which relaxation changes the frontier?

| Policy | Additional correct native abstention | Supported F1 cost |
| --- | ---: | ---: |
| One shared cutoff, minimum cost meeting target on test | +5.88 pp | 3.03 points |
| Shared cutoff mixture, minimum expected cost meeting target on test | +5.00 pp in expectation | 1.51 points in expectation |
| Per-checkpoint cutoffs optimized on test, with gains in at least two seeds | +6.86 pp | 0.90 points |
| Per-checkpoint cutoffs selected on development and replayed on test | +3.92 pp | 0.81 points |

For randomized shared cutoffs, expectation puts all achievable $(G,C)$ pairs in the convex hull of the deterministic points. The optimal edge at the target joins the **−0.25** cutoff with four gains and the **−3.0625** cutoff with 19. In exact integer loss units, the supporting inequality is $15(C-C_4)\ge(C_{19}-C_4)(G-4)$. It holds at every observed decision breakpoint. Taking expectations preserves the inequality. Choosing the 19-recovery action with probability **11/150** and the four-recovery action otherwise attains equality at an expected 5.1 recoveries. Under a two-point F1 budget, this relaxation reaches at most **6.13 expected recovery points** on test. On development, five expected recovery points cost **1.88 F1 points**, and the locked one-point budget permits **2.65 expected recovery points**. These are fixed-panel expected quantities. [Generic mixture proofs](AbstentionFrontier.lean) · [Test-panel Lean certificate](QASPERFrontierCertificate.lean)

For separate checkpoint thresholds, the optimizer keeps the cheapest partial solution for each combination of recovery count and number of improving checkpoints. An independent enumeration over the product of the three threshold tables verifies the minimum. Development selected **−1.125, off, and −0.375** for seeds 731201, 731211, and 731221. These recovered **6/114** native outcomes at a **0.57** F1-point cost on development. On test they recovered **4/102**, split **2, 0, 2** across seeds, with a paired paper bootstrap interval of **[0.98, 7.84] percentage points**. The interval comes from exact coefficient counts of $(30+4z)^{34}$, normalizing by $34^{34}$. Each bootstrap draw resamples an entire paper with all three seed outcomes. This exploratory replay falls short of the five-point target.

The per-checkpoint test optimum quantifies how much a shared cutoff restricts this recorded panel. The dev-only replay shows limited transfer from relaxing that restriction. The next comparison should freeze a separate evidence-sufficiency score on disjoint training and calibration papers, then use the existing first-token margin and per-checkpoint rules as controls on a newly held-out set. The support-replacement intervention can test whether a higher sufficiency score follows actual evidence availability.

## Solver and verification

The shared threshold sweep sorts once and accumulates score buckets in $O(n\log n)$ time. The archive replay checks every bucket against an independent direct scan, whose work is $O(nd)$ for $d$ distinct scores. On one ARM64 host using CPython 3.11, median times across five runs were **0.084 ms versus 3.60 ms** for the 480 recorded test outcomes (214 scores), and **1.06 ms versus 574 ms** for 3,840 synthetic distinct-score rows. These timings cover the shared threshold sweep and exclude loading, verification, and model inference. [Timing receipt](../../results/general_benchmarks_evidence_loss/qasper-abstention-frontier-timing.json)

The replay verifies all 53 input receipt hashes against the published run summary and accumulates the recorded binary64 F1 values as exact scaled integers. The data-specific Lean certificate checks the resulting reduced cost table and its supporting inequality. The generic proofs cover the cutoff and mixture arguments under their stated assumptions. [Complete Lean compiler and axiom audit](../../results/general_benchmarks_evidence_loss/all-lean-verification.txt)

~~~bash
out=results/general_benchmarks_evidence_loss
python3 scripts/analyze_kam_abstention_frontier.py \
  "$out/qasper-abstention-outcomes.json.gz" \
  "$out/qasper-abstention-summary.json" \
  "$out/qasper-abstention-frontier.json" \
  docs/research/QASPERFrontierCertificate.lean
~~~
