# Making complementary retrieval useful for next-token prediction

A learned blend of a frozen adaptive lexical cache and a complementary geometric cache improves next-token likelihood on new web hosts and previously unused Federal Register issues. The predeclared dot variant passes every advancement check in both roles. Fixed recency does little, and neither fixed nonlinear score map leads dot. The full-context frozen model still has lower loss than the learned readers.

## A controlled change to retrieval and writing

Both cache experts use the same cropped SmolLM2-135M predictor and preserve the same lower bound on each vocabulary probability. The geometric candidates are retrieved from earlier causal predictor states. The stored key is the final-layer state immediately before the token it proposes. The query reads the cropped window immediately before the current target. Each second expert has 16 near and eight far positions, with distance 128 as the boundary. The original adaptive lexical expert and its three weights are exactly restored at the zero-mixture checkpoint.

The dot, SiLU and explicit-product alternatives change only the fixed geometric score used to find and rank initial addresses. Each learns six affine rating corrections per candidate and an eight-feature blending gate with an intercept. The widened-suffix control keeps the lexical addresses and fills unused positions with the closest earlier positions under the same capacity. Every learned arm sees matched draw schedules on three paired 75% training-host subsets. Validation alone chooses checkpoint and constant mixture weight. Recency selects the unchanged adaptive baseline in two seeds.

The held web points are 65,536 tokens across 512 newly reserved exact hosts of the pinned shard. The other 65,536 tokens span eight previously unused Federal Register issues from July to October 2026. The tests exclude exact overlapping 32-token target prefixes with the earlier tapes. The receipt verifies dated source identity and hashes. The two panel types are fit-disjoint and reported separately. Only the web host grouping implies same-shard host separation, and the regulatory panel comes from a single publisher. Original SmolLM2 training membership remains unknown. [GovInfo Federal Register XML archive](https://www.govinfo.gov/bulkdata/FR/2026)

## Held outcomes

Each likelihood cell reports nats per token, with perplexity in parentheses. Lower is better.

| Panel | Cropped | Adaptive lexical | Constant dot | Widened suffix | Learned dot | Learned SiLU | Learned product | Full |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Web | 2.78651 (16.224) | 2.76441 (15.870) | 2.75983 (15.797) | 2.76023 (15.803) | 2.74847 (15.619) | 2.75103 (15.659) | 2.74885 (15.625) | 2.64857 (14.134) |
| Federal Register | 2.50712 (12.269) | 2.40383 (11.065) | 2.39307 (10.947) | 2.36977 (10.695) | 2.34991 (10.485) | 2.35639 (10.553) | 2.35148 (10.501) | 2.12916 (8.408) |

Positive deltas favor learned dot fusion. Brackets give paired 95% host or issue intervals.

| Panel | Over adaptive lexical | Over constant dot | Over widened suffix | Novel correct-token support |
| --- | ---: | ---: | ---: | ---: |
| Web | +0.01594 [+0.01377, +0.01824] | +0.01136 [+0.00972, +0.01308] | +0.01176 [+0.01004, +0.01358] | +0.07332 [+0.06797, +0.07904] |
| Federal Register | +0.05392 [+0.04897, +0.05895] | +0.04316 [+0.03866, +0.04793] | +0.01986 [+0.01650, +0.02316] | +0.13020 [+0.12137, +0.13985] |

## From candidate coverage to causal use

- Web. Dot retrieves the true token on 49.84% of positions versus 23.70% for the original lexical bank. Earlier geometric records provide a correct value absent from lexical addresses on 27.33% of positions. Matched correct-value transport raises NLL by +0.10224 [+0.09792, +0.10677] on 32,644 applicable targets.
- Federal Register. Dot retrieves the true token on 64.51% of positions versus 43.42% for the original lexical bank. Earlier geometric records provide a correct value absent from lexical addresses on 22.30% of positions. Matched correct-value transport raises NLL by +0.13442 [+0.12717, +0.14207] on 42,183 applicable targets.

The paired intervention keeps the lexical expert, gate, allocated mass, admitted positions and original scores fixed. The correct-value transport moves some geometric weight to an incorrect value at a dose matched by transport between two different incorrect values. The wrong-value sham gives zero true-target change. Restoring the transported mass recovers the original prediction. This establishes use of correct geometric candidate mass under a targeted edit. The experiment does not identify a semantic concept or a learned nonlinear addressing circuit.

The frozen ablation crosses the learned per-candidate ratings and the learned gate. The constant gate comes from the fitted gate's mean weight on original validation, while rotation keeps each held group's gate histogram and shifts which prefixes get which weights. Positive deltas are the loss incurred by replacing one component.

| Panel | Fix candidate ratings | Use constant mean gate | Rotate gate within group |
| --- | ---: | ---: | ---: |
| Web | +0.01543 [+0.01392, +0.01707] | +0.00445 [+0.00375, +0.00520] | +0.00674 [+0.00581, +0.00773] |
| Federal Register | +0.04874 [+0.04433, +0.05434] | +0.01425 [+0.01207, +0.01649] | +0.01279 [+0.01073, +0.01513] |

The rank replacement changes loss more than either gate replacement in both panels. The gate still contributes, so additional coverage alone does not account for the held likelihood gain. The wider lexical reader controls the number of filled positions and the learned write capacity. It recovers part of the gain, especially on regulatory text.


## Fixed classic capability subsets

The same 512 source rows per task are reused from the earlier frozen comparison. LAMBADA reports teacher-forced greedy final-word exact match and target-token perplexity. Choice tasks report summed and character-normalized continuation accuracy. Learned rows average three seeds. The model and every checkpoint are fixed. The tasks use older public probes and are separate from the new held language-modeling panels.

| Reader | LAMBADA exact | LAMBADA PPL | HellaSwag sum / norm | ARC-Easy sum / norm |
| --- | ---: | ---: | ---: | ---: |
| Cropped | 45.12% | 8.238 | 32.42% / 40.23% | 65.23% / 57.42% |
| Full | 44.73% | 8.242 | 32.42% / 40.04% | 65.23% / 57.42% |
| Adaptive lexical | 45.12% | 8.172 | 31.97% / 40.56% | 65.23% / 57.29% |
| Dot fusion | 46.22% | 7.461 | 32.16% / 40.43% | 65.23% / 57.16% |
| SiLU fusion | 45.25% | 7.692 | 31.84% / 40.43% | 65.23% / 57.10% |
| Product fusion | 46.09% | 7.502 | 32.10% / 40.36% | 65.04% / 57.23% |

[Sealed classic scores](receipts/benchmark/result.json) · [Padding and support protocol](benchmark/PROTOCOL.md)

## A probability bound for the blend

Let (q_0) be the adaptive lexical expert and (q_1) the geometric expert. The deployed blend is (q=(1-g)q_0+gq_1), with (0le gle1). Both experts satisfy (q_j(y)ge e^{-0.15}p(y)) for every token, so the convex blend satisfies the same floor. The proofs also analyze a fixed blend weight within a group of examples. Set (r_i=q_{1,i}(y_i)/q_{0,i}(y_i)) and let the nonnegative weights within the group sum to one. For (0le gle1/2), the mean reduction in log loss (G(g)) satisfies
[
g,mathbb E[r-1] - 2g^2,mathbb E[(r-1)^2] le G(g) le g,mathbb E[r-1].
]
If the mean excess ratio is nonpositive, a fixed positive blend cannot improve group log loss. A positive mean permits a sufficiently small beneficial dose in the finite group. The quadratic term shows why high-variance candidate probabilities can limit how much useful weight a gate can allocate. The theorem is pointwise in the observed prefix groups and does not establish that a fitted gate generalizes. [Lean proof](ComplementaryMixture.lean) · [Axiom audit](ComplementaryMixture.audit)

Learned dot clears all five registered checks in both held panels. The result supports a learned complement to adaptive lexical copying for next-token likelihood at fixed context and a frozen backbone. There is still a gap to full context. It gives no positive evidence for replacing dot with the tested SiLU or product maps, or for an end-to-end pretraining advantage.

Independent HiPerGator replay reproduced the fresh aggregate byte for byte. A first scoring job stopped during the intervention's float32 mass-conservation check. The retry used float64 for that audit and left the fit selection, test tapes, held loss code and thresholds fixed. Both seals remain available. No Bala GPU reservations were used.

[Protocol](PROTOCOL.md) · [Held results](receipts/result.json) · [Gate ablation](receipts/ablation/result.json) · [HPG receipts](hpg-receipts.txt)
