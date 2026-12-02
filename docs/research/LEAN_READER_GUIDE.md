# Reading the KAM Lean proofs

These examples show what the proofs guarantee and what an experiment must supply. Each example links to its exact statement. The full index gives the scope and axiom audit for every module. [Formal verification index](FORMAL_VERIFICATION.md)

## 1. Why an interaction can beat an affine ranker

Let two independent cues be $x,y \in \{-1,+1\}$. A binder must rank key A above key B when the cues agree, and reverse that ranking when they disagree. The desired sign is $xy$. With two fixed keys and an additive cue representation, the difference of affine scores has the form $g(x,y)=ax+by+c$.

If $g(1,1)>0$ and $g(-1,-1)>0$, their sum gives $2c>0$. If $g(1,-1)<0$ and $g(-1,1)<0$, their sum gives $2c<0$. Four strict successes are impossible. The score $g(x,y)=x+y-1$ gets three right. The score $xy$ gets all four right.

A second proof verifies a bias-free SiLU construction at arbitrary real cue strengths. Set $\psi(t)=\operatorname{SiLU}(t)+\operatorname{SiLU}(-t)$. This is an even function that strictly increases with $|t|$. Since $(x+y)^2-(x-y)^2=4xy$, the difference $\psi(x+y)-\psi(x-y)$ has the sign of $xy$. This construction uses four SiLU units. The result applies to the stated cue representation. A pretrained encoder that already exposes the product as a feature can make the same binding affine in that feature space. [Sharp affine bound](EvidenceBinding.lean) · [SiLU witness and margin](SiLUBinding.lean)

## 2. When a second read adds capability

Suppose a pointer identifies one of four memory addresses, and the addressed value is an independent fair bit. A fixed mask can read one of those four payload addresses. On a hit, it can recover the bit. On a miss, the specified observations are indistinguishable between payloads zero and one. The best expected accuracy is therefore $1/4+(3/4)(1/2)=62.5\%$. Lean proves the corresponding sharp bound for arbitrary hit probability and equally likely payload labels.

An adaptive second read can follow the pointer to the payload. This result applies to a fixed partial mask and the specified memory observations. The data-dependent protected reader must be measured for its actual hit distribution and what it can infer from the retained representations. [Two-read separation](RoutingDepth.lean) · [Expected accuracy bound](FixedMaskRisk.lean)

## 3. What exact cached reading preserves

A 16-token projected key group becomes eligible only when the entire group lies in the causal prefix. The actual protected policy uses the first query in each 32-token tile. It can reuse the group's completed proxy and the current tile's deterministic route. Lean proves the cache invariant by induction over one-token updates, including initialization partway through a tile. The invariant gives the same active route and causal output as full prefill for common projected inputs and exact reads.

The HPG controlled probe supplied the same projected BF16 tensors to both paths. Protected attention matched all 67,108,864 checked values. The integrated reader independently formed its projected tensors, changed some block selections and missed the token fidelity gate. These measurements isolate different assumptions in the proof. [Exact cache invariant](CachedRouting.lean) · [Controlled GPU result](DECODE_LAYER_ATTRIBUTION.md#hpg-attribution)

## 4. How a conditional result can support generalization or convergence

A logit-order claim can transfer when the original winning score has enough margin. For example, if its lead is 0.30 logits and the change in every score lies within an interval of width 0.15, the winner remains unique. The same interval bounds the change in per-token loss by 0.15. Averaging per-token error budgets gives a multiplicative perplexity bound. HPG has to estimate or certify the error intervals for the target execution. A separate theorem makes the same point for hard route selection. [Token and perplexity stability](SoftmaxStability.lean) · [Hard-route margin](HardRouterStability.lean)

In the scalar training model, every signed strength is fixed and positive and the optimizer updates only their common scalar with exact gradient descent. The derivative has a fixed improving sign and the scalar eventually reaches any finite requested margin. The proof also supplies an inverse-step loss bound for direct scalar logistic optimization. The vector-head proof allows every coefficient of a linear readout to train on frozen signed features. A step below the proved curvature limit yields a comparator loss gap bounded by $\|w_0-z\|^2/(2\eta n)$ after $n$ full-batch steps. If a fixed vector gives every training feature positive signed margin, every trained margin ultimately exceeds any specified finite level. The HPG adapter jointly changes its features with AdamW, so its trajectory and transfer to new examples remain empirical. [Scalar convergence](EvidenceLoss.lean) · [Vector-head convergence](FrozenHeadConvergence.lean)

## 5. When changing the abstention cutoff can help

The tested decoder emits its canonical abstention when the first abstention token leads the best alternative by at least the threshold $t$. Otherwise it uses a separately decoded answer. Suppose the intact example's lead is 1, the incomplete example's is 3, and the alternate decoder answers the intact example correctly. If the incomplete alternate does not abstain, joint success requires $1<t\leq 3$. If the intact alternate is wrong, every threshold fails the pair.

Lean proves this characterization including the case where the alternate decoder can itself abstain. It also proves that every threshold's decisions on a finite panel can be replayed at an observed score or above every score. That gives an exact retrospective ceiling for this gate. A deployed threshold must be chosen on separate development data. [Threshold proof](AbstentionThreshold.lean) · [Experiment protocol](ABSTENTION_THRESHOLD_DECODING.md)

## 6. What embedding width can and cannot express

For a finite table of strictly positive attention probabilities $P_{ij}$, choose a reference key $r$ and form the matrix $L_{ij}=\log(P_{ij}/P_{ir})$. Row softmax of $L$ recovers $P$. If queries and keys are free embeddings of width $d$, then $L_{ij}=q_i\cdot(k_j-k_r)$ gives $\operatorname{rank}(L)\le d$. In the other direction, choosing a basis for the column space of $L$ gives a factorization at exactly $\operatorname{rank}(L)$ dimensions. Lean proves both directions and independence of the chosen reference key.

For example, the probability rows $(1/4,1/2,1/4)$ and $(1/4,1/4,1/2)$ give log-odds rows $(0,\log 2,0)$ and $(0,0,\log 2)$ relative to the first key. They require width two. The proof allows free embeddings for the finite table. A fixed encoder and learned projection must produce those embeddings, which is where the additive binding limitation in the first example can arise. [Exact width theorem](AttentionGeometry.lean)

## 7. How a complete evidence chain can resolve an ambiguous alias

Suppose the first relation leaves possible entities $\{A,B\}$. The next required relation is available only for $B$ and gives answer $C$. Keeping both candidates until the second relation leaves the unique endpoint $C$. A local read cannot certify one alias from its candidate set, and choosing $A$ loses the path.

Lean proves that propagating whole candidate sets through finite ordered relations returns exactly the endpoints with a complete path. If the reference graph has one endpoint, removing edges can preserve that answer or force abstention. The answer survives precisely when a complete path survives. These guarantees start from supplied relations. Whether a text model extracts sound edges and captures real ambiguity needs separate measurement. [Composition and ambiguity proofs](EvidenceComposition.lean)

## 8. How a locked validation grid can generalize

For each of $m$ predeclared policies, suppose the validation loss is in $[0,1]$ on each of $n$ independent family draws, with a common mean per policy. Lean proves a two-sided Hoeffding bound and a union bound. With probability at least $1-2m e^{-2n\epsilon^2}$, a policy that beats a fixed comparator on validation has target expected loss at most $2(\epsilon+\delta)$ above that comparator. Here $\delta$ bounds the change in each policy's expected loss between validation and target populations. The policies may all use the same families, and one family loss can average its paired contexts and fixed seeds.

If eight policies were compared on 48 independent families under zero shift, the 95% bound allows about 49 points of regret. It illustrates why a small calibration grid can give weak evidence even with a genuinely independent sample. The curated MuSiQue split does not establish that sampling premise or the population shift bound. [Finite-grid generalization proof](ValidationSelection.lean)

## 9. How certified layer errors compose

Let $b$ bound the difference between two inputs to a layer. If the reference layer changes by at most $L b$ locally and the alternative implementation differs from the reference by at most $e$ on that neighborhood, the next bound is $L b+e$. A residual path can increase the total gain to $1+L$. Lean proves this recurrence for a complete stack and requires each input budget to fit its layer's local radius. A strict shortlist score gap can supply a radius for staying on one hard route.

For example, an input difference of 0.01 followed by gains 1.5 and 0.8 with additive errors 0.002 and 0.001 gives budgets 0.017 and 0.0146. With vocabulary margin sensitivity at most 3, every original winner margin above 0.0438 is preserved. This certificate still needs valid layer gains, neighborhoods and implementation errors. [Layer recurrence and stable decision](LayerErrorCertificate.lean)

## 10. When evidence supervision can preserve task-loss descent

For task gradient $g$, remove any component of the auxiliary update that opposes $g$. Clip the result to a norm of at most $C\|g\|$. In the exact gradient step, the resulting auxiliary direction has nonnegative inner product with $g$ and the total step direction has norm at most $(1+C)\|g\|$. If the task loss admits a local quadratic upper bound with curvature $L$ and the step size obeys $L\eta(1+C)^2\leq1$, Lean verifies a task-loss decrease of at least $\eta\|g\|^2/2$. With a fixed positive step size and a lower-bounded loss, the smallest squared gradient in the first $T$ steps is at most $2(f_0-f_{\min})/(\eta T)$, and the squared gradients converge to zero.

This describes a deterministic full-gradient update with that curvature bound. It provides a training rule to test and a reason to log gradient alignment and scale. Generalization, training-time behavior of AdamW and the suitability of the auxiliary objective still need experiment. [Compatible clipped update and convergence](AuxiliaryGradient.lean)

## 11. What changing just the final query rows preserves

For a fixed boundary, each exact causal layer can use sparse attention before the boundary and a dense read for subsequent queries. Lean proves by induction that the earlier hidden states are the same as those from the entirely sparse stack. The changed suffix will then read the earlier states produced by the sparse stack. It need not match a model that used dense attention in every earlier query.

With $p$ earlier rows and $w$ dense rows at the end, the dense work counts $p+1$ through $p+w$ allowable keys per row, so the sum is $w(2p+w+1)/2$. At 8,192 tokens and 32 dense query rows, this is 261,648 query-key pairs per head. The response query positions used by the 24-token limit all fit in the window. The pair count is exact and omits launch and memory overhead. [Window causality and work](ResponseTailWindow.lean) · [HPG comparison](RESPONSE_TAIL_FLASH.md)

## 12. Why extra tokens can reduce attention on unchanged evidence

If all original logits stay fixed, add a group of new keys that absorbs a fraction $d$ of the extended softmax row. Each original probability is multiplied by $1-d$, so removing and renormalizing the added keys returns the same original distribution. If the model also changes the original keys' or query's scores, compare the old distribution with the new distribution conditioned on original keys. Lean verifies that the total support-mass change equals that redistribution plus the mass lost to added-key normalization.

This separates two one-row accounting terms. Observing either term in adapted Llama states does not identify the cause of a generation change. The HPG analysis applies the decomposition to a uniform mixture of the sampled heads for each query and layer. [Exact mass decomposition](SoftmaxStability.lean) · [Measured decomposition](COMPACT_PREFIX_MASS.md#normalization-and-redistribution)

## 13. How much F1 does a recovery target cost?

Suppose a cutoff can add correct abstentions but each override may discard some F1 on an answerable question. To recover $k$ missed cases, find the $k$-th largest score among those cases. This is the highest feasible cutoff. Every lower cutoff includes its selected outcomes, and tied scores enter as a group. With nonnegative override costs, this gives the least F1 loss for the target. Lean also verifies that a strictly increasing score remapping preserves threshold decisions.

On recorded QASPER test outcomes, five percentage points means recovering at least six of 102 outcomes. The sixth enters at a cutoff of −0.875 with a 3.03-point total mean F1 loss. To study randomized decisions, average an affine lower bound that holds at every deterministic point. Two scores attain the bound at the desired expected recovery. The numerical certificate checks the exact integer costs derived from the stored grader outputs. [General Lean proofs](AbstentionFrontier.lean) · [Recorded-panel certificate](QASPERFrontierCertificate.lean) · [Derivation and replay](QASPER_ABSTENTION_FRONTIER.md)

## 14. When a small gradient certifies a good fit

For the QASPER score, the model state is frozen and only a linear probe is fitted. Logistic loss contributes a monotone derivative along each fixed feature direction. The positive ridge supplies at least $\lambda\|a-b\|^2$ to the inner product of the gradient difference with any parameter displacement. This gives the residual certificate $\|\hat\theta-\theta_\star\|\le\|\nabla L(\hat\theta)\|/\lambda$. It bounds fit error for the assumed objective. Transfer to fresh questions depends on the representation and supervision.

The same proof file verifies that the intercept cancels in a controlled edit pair and that the projection and final probe can be fused in exact arithmetic. It also checks the integer comparison underlying the bootstrap boundary on sixteen native papers. [Lean proofs](SufficiencyProbe.lean) · [QASPER worked derivation](QASPER_EVIDENCE_SUFFICIENCY.md#mathematical-checks)

## 15. Can a fixed dictionary extend a reader's context?

Suppose a layer can look at its current token and the seven previous tokens. After two such layers, a final prediction can depend on at most the fourteen previous input tokens. A fixed learned dictionary can transform a query state and choose a different read for every query. For the same query state it still gives the same read, so it adds zero to the dependency radius. If two sequences agree on the final fifteen positions and have different targets, a deterministic reader of this form must miss at least one.

The proof covers the sum of arbitrary fixed per-layer lookbacks. Full attention and independently updated memory streams can carry information from earlier positions through separate paths. The 112-token rotary copy panel retains a delay of at most nineteen tokens before the endpoint and uses full attention. [Lean dependency proof](LocalCausalRadius.lean) · [Measured positional comparison](LEARNING_DYNAMICS.md#rotary-transfer-is-strong-in-both-readers)

## 16. What an exact key check certifies after a deletion

Consider an append-only record stream. At time 1 it stores version A at key K. At time 3 it deletes K. At time 4 it writes another key. A proposal for the time-1 record passes the test `record.key == K` and can still return version A. The exact reference selects the latest matching record at time 3 and returns absence. If K was never observed, the identity check rejects every possible proposal. If the selected record is verified to be the latest K under an injective event order, the result is the unique reference value.

A score that adds recency can break a tie between records with the same key score. Let `r = key_score + λ × time`. For equal key scores, positive λ gives the newer record a larger score. Against a later different-key distractor with gap Δ in key score and at most S extra time, the total score gap is at least Δ − λS. Thus the correct key stays first when Δ > λS. Lexicographic tie-breaking by time preserves every strict key-score gap and resolves equal scores by recency. [Identity and deletion proof](RevisionExactGuard.lean) · [Recency score proof](RevisionRecencyMargin.lean) · [Generated exact-lookup comparison](LEARNING_DYNAMICS.md#ld06ld12-e037--check-whether-identity-verification-avoids-false-presence)

## 17. Why the same solver residual can give two different guarantees

Let x be a unit approximate eigenvector with estimated eigenvalue α and residual r = Ax − αx. In an orthonormal eigenbasis of A, its residual coordinate is `rⱼ = (λⱼ − α)xⱼ`. If every unwanted eigenvalue is at least δ from α, the unwanted coordinates satisfy `Σ |xⱼ|² ≤ ‖r‖²/δ²`. Sum this bound over the returned vectors to control the squared subspace mass outside the wanted span.

If the residual norm is 0.002 and the certified separation is 0.1, the unwanted component has norm at most 0.02. If the separation falls to 0.001, the same residual only bounds that component by 2 and cannot distinguish a good unit vector from a poor one. An adaptive solver can accept the first certificate and fall back to an exact factor solve in the second case. The Lean result assumes the stated spectral separation and exact residual identity. The numerical study measures how often its separate complement-bound procedure can establish that separation. [Spectral-residual proof](SpectralGapResidual.lean) · [Adaptive solver comparison](LEARNING_DYNAMICS.md#ld08-e005--confirm-an-adaptive-residual-and-separation-gate)

## 18. When can an ordered gradient sum skip zero rows?

Start each FP32 accumulator at positive zero. Every finite binary32 value is an integer multiple of the smallest positive subnormal, $2^{-149}$. A nonzero exact sum of two such values has at least that magnitude. Under nearest finite rounding, a same-sign smallest subnormal is closer to this sum than zero. Exact cancellation gives positive zero. Together these facts keep negative zero unreachable from the given starting point under the modeled sum.

Each signed zero then leaves the accumulator's bits unchanged. Mapping a row of signed zeros to a sentinel keeps the order of all retained rows. Starting at negative zero can change the result when a positive-zero row is removed. Erasing even one nonzero smallest subnormal can also change it. The Lean proof covers the finite signed model with gradual underflow. Runtime conformance comes from independent signed-zero, subnormal and ordering controls plus exact optimizer replays. [23 checked statements and fixtures](../../scripts/replay_inputs/expert_zero_cotangent_lean/README.md) · [L4 optimizer measurements](../../scripts/replay_inputs/expert_zero_cotangent_graph/README.md)

## 19. How much does finer information improve a prediction?

Within each fine class, subtract the conditional mean from the outcome. That residual has zero weighted mean. Expanding squared loss for any coarser prediction cancels its cross term with the residual. The extra risk equals the weighted square of the difference between the two predictions. This gain describes one population and requires positive mass to assign a unique optimal prediction to a class.

If an unseen teacher sign equals +1 with probability ¾, the optimal multiplier for the observed sign is ½ and the risk is ¾. Flip the positive probability to ¼ and that fixed multiplier now has risk 1¾. A zero prediction keeps risk 1 under both laws. The target-law multiplier is −½ and restores risk ¾. The two-law example separates available information from distribution shift. [Exact risk decomposition and counterexamples](../../scripts/replay_inputs/finite_prefix_prediction_risk_lean/README.md) · [Worked transfer lab](https://www.raulv.dev/KAM/supports.html#adaptive-transfer-risk)
