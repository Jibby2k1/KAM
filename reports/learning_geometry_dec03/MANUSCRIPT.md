# Learning the Geometry of Retrieval

## Abstract

An attention head can preserve every ranking while changing the vector it writes. Conversely, a probability change can disappear in the value map. We characterize these alternatives for a fixed-key dot head and a radial score. In an exact four-key example, the radial score preserves all dot rankings and ties but produces a write at least 0.0684 away in \(L^1\) from any same-key dot write. A forward-KL refit matches key moments exactly. The part of the value map outside the affine key span bounds how much of the probability mismatch can reach the write. A quantitative local theorem also identifies conditions under which a dot query can reproduce a changed write. In three matched trained KAM checkpoints, 1,022 of 3,072 first-block head-by-input views meet both geometric floors, while zero of 3,072 final-block views do. A held final-head intervention misses its geometry admission rule. A fresh early-head test qualifies in all seeds, then excludes a +0.10-logit practical benefit against both the same-key refit and dose-matched sham. A separate matched training experiment shows how these capacity results differ from learning. Changing comparison partners at identical marginal exposure raises strict held recombination accuracy from 50.00% to 98.02%, while a connected rank-one problem with a perfect sign oracle still defeats the tested random-start optimizer.

## 1. The object of explanation

Let a head see keys \(k_i\), values \(v_i\), and a fixed visible mask. The score row \(s\) induces an order, a probability row \(p_i\propto e^{s_i}\), and a write \(U(p)=\sum_i p_i v_i\). The remainder of the model takes the resulting state to an answer margin. Even perfect agreement at one stage can leave the next stage unconstrained. We distinguish five questions.

| Level | Test |
| --- | --- |
| Observation | Which strict comparisons do the available labels force? |
| Score | Which orders and log odds can the declared score family express? |
| Write | Which weighted value vectors can that family attain on these keys? |
| Frozen downstream computation | Does replacing a realized write alter the held answer contrast? |
| Learning | Do train-only fits discover the relevant contrasts on independent inputs? |

The score and write comparison keeps keys, values, mask and known score bias fixed unless a theorem explicitly permits re-embedding. The trained KAM studies concern three archived checkpoint pairs. The recombination results are a different experiment on a generated teacher.

## 2. From score geometry to the head's write

### A sharp fixed-key obstruction

For a symmetric positive-definite metric \(M\), the negative half-distance score reduces to \(q^\mathsf T M k_i-\tfrac12 k_i^\mathsf T M k_i\) after dropping a query constant. With fixed bandwidth and known bias removed, anchored radial log odds reach rank \(d+1\) exactly when queries affinely span dimension \(d\), centered keys span dimension \(d\), and the keys lie on no common \(M\)-sphere. A width-\(d\) dot scorer can nevertheless realize every rank and tie in the unit two-dimensional example. A width-\(d+1\) dot scorer with an extra key-energy feature recovers its probability table. This is an exact statement about that factorization and common visible key bank. [Checked rank and order](../../scripts/replay_inputs/radial_probability_width/RESULT.md)

Now fix the original keys \(+e_1,-e_1,+e_2,-e_2\), with zero known bias. Let the values record whether a key is on the horizontal axis and the signed vertical coordinate. A positive row writes horizontal mass \(s\) and signed vertical mean \(b\). A dot row gives equal products to the two opposite-key pairs. The horizontal signed mean \(a\) must therefore satisfy \(a^2=2s-1+b^2\). This gives the complete attainable region
\[
  0<s,\qquad |b|<1-s,\qquad 2s-1+b^2\ge0 .
\]
For sufficiency take \(a=\sqrt{2s-1+b^2}\). The strict bound on \(b\) ensures \(a<s\), so all four reconstructed masses are positive. Equal opposing products provide their common normalizer under a dot query. The radial witness writes outside this region with slack \(-0.136798\) and retains all dot orders and ties. Its nearest attainable \(L^1\) error is 0.068399, and its Euclidean error is 0.059642 in the stated coordinates. Encoding two affine coordinates of the values directly as new keys restores width-two write universality for positive rows. This last construction changes the original keys. [Exact write region and distance](../../scripts/replay_inputs/fixed_key_functional_reach/RESULT.md) · [Free-key write width](../../scripts/replay_inputs/value_span_moment/README.md)

### A finite bound for transmission

For a positive native row \(p\), let \(r\) be the forward-KL-optimal query refit with the same keys, same mask and same known finite bias. Differentiating the dot log partition gives exact moment matching, \(\sum_i(p_i-r_i)k_i=0\). Since both rows have unit mass, for any affine value fit \(c+Ck_i\),
\[
  U(p)-U(r)=\sum_i (p_i-r_i)y_i,\qquad y_i=v_i-c-Ck_i .
\]
The positive and negative parts of \(p-r\) both have mass \(\mathrm{TV}(p,r)\). Their normalized averages of the residual values are in the same convex hull. Its diameter is \(\operatorname{diam}\{y_i\}\), giving
\[
  \|U(p)-U(r)\|
  \le \operatorname{diam}\{y_i\}\,\mathrm{TV}(p,r)
  \le \operatorname{diam}\{y_i\}\sqrt{D_{\mathrm{KL}}(p\|r)/2}.
\]
The first inequality holds for any norm, and one can minimize the diameter over affine fits. Affine values give identical writes at any dose. In the four-key example, replacing the values with the signed key coordinates does exactly this even though the best dot KL is 0.041789 nats. [Exact moment refit](../../scripts/replay_inputs/antipodal_attention_fit/README.md) · [Finite exponential-family moments](https://people.eecs.berkeley.edu/~jordan/sail/readings/wainwright-jordan-fnt.pdf)

For a small score perturbation \(t h_i\) about a dot row \(p\), let \(w\) be the residual of \(h\) after weighted projection onto the constant and key features. The probability gap derivative is \(p_i w_i\). Its first-order write effect is \(\sum_i p_i w_i v_i\), while the quadratic coefficient of forward KL is \(\tfrac12\sum_i p_i w_i^2\). Thus the part of the score that the query cannot absorb and its alignment with the values are separately measurable. A first-order null can still have a higher-order effect. [Checked tangent identities](../../scripts/replay_inputs/radial_refit_tangent/RESULT.md)

### When a dot query can recover the write

For \(U(q)=\mathbb E_{p(q)}[V]\), its Jacobian is \(J=\operatorname{Cov}_{p(q)}(V,K)\). The Hessian is a third centered moment, with operator norm at most \(D_VD_K^2\) for value and key diameters \(D_V,D_K\). At a fixed query with right inverse \(R\) for \(J\), choose \(L>0\) with \(L\ge D_VD_K^2\|R\|^2\). Every write displacement of norm at most \(3/(8L)\) is attained by a query \(q+Rx\) with \(\|x\|\le1/(2L)\). To see this, express the write displacement as \(x+e(x)\). The remainder is \(1/2\)-Lipschitz on this ball and has magnitude at most \(L\|x\|^2/2\). The map \(x\mapsto u-e(x)\) takes the ball into itself and is a contraction. A rank-zero example with cubic response still attains a neighborhood. A missing local certificate therefore leaves global feasibility open. [Checked derivative, contraction and examples](../../scripts/replay_inputs/fixed_key_local_write/README.md)

## 3. When the score difference reaches a trained computation

The first held physical test uses one fixed final-block head across three archived radial/dot training pairs and 128 fresh generated mirrored families. It holds the prepared keys and all other head probabilities fixed at the intervention, then continues the native suffix. The radial mean forward refit KL by seed is \(2.77\times10^{-6},1.08\times10^{-4},2.78\times10^{-5}\) nats. All-roster native-minus-refit and native-minus-sham contrasts are \(-1.55\times10^{-5}\) and \(-1.33\times10^{-5}\) logits. These are descriptive. Zero families pass the registered common geometry gate and one radial seed misses stock competence. The practical downstream effect remains unestimated. [Frozen test and matched controls](../../scripts/replay_inputs/trained_radial_write/RESULT.md)

A label-free layer audit reuses those carriers and completes 6,144 trained head-by-input views. The KL floor is 0.001 nats and the analytical write-dose floor is 1% of commissioning stock RMS. First-block counts are 2,290/3,072 at the KL floor and 1,022/3,072 at the write floor, all of which also clear the KL floor. The corresponding final-block counts are zero. The audited final head's median key-energy RMS spans 0.035 to 0.064 logits. Its residual/raw energy shares are 2.9%, 20.2% and 9.0%, and the three normalized value couplings are 0.035, 0.064 and 0.061. These reused inputs and heads make the counts descriptive. They locate a stronger earlier candidate without assuming that a wider local probability difference changes the answer. [Layerwise geometry and selected-site audit](../../scripts/replay_inputs/radial_head_geometry/RESULT.md)

The early-head physical comparison freezes one site per model from separate commissioning geometry and tests on 128 fresh paired generated families. The actual write and sham checks admit 96, 87 and 58 families in the three seeds, above the prespecified floor of 48 in each. Twenty-two families qualify in all three models. Native minus the same-key KL refit is **+0.00318 [0.00048, 0.00715] logits**, and native minus the matched sham is **+0.00179 [−0.00135, 0.00592]**. The bounds resample all families together and use each seed's own conditional denominator. Both exclude the prespecified +0.10-logit benefit. Native, refit and sham give the same mirrored strict accuracy counts. A same-dose positive control tests whether the suffix can use a stronger direction at the original cut. A direct write refit tests functional reach even when the closest probability row changes the write. [Held early-head causal result](../../scripts/replay_inputs/early_radial_write/RESULT.md)

## 4. Which comparisons does a learner recover?

Given frozen query and key features, write an observed oriented comparison as \(d_i=q_i(k_i^+-k_i^-)^\mathsf T\). Assume the observed strict inequalities are feasible under an unrestricted bilinear score. Every such fit forces a nonzero held margin \(z\) to be positive exactly when \(z\) lies in the cone generated by the observed \(d_i\). A positive combination proves sufficiency. Outside the cone a separating direction has nonnegative observed margins and a negative held margin. Adding enough of it reverses the held sign while preserving strict training feasibility. Low-rank hypotheses impose additional restrictions on the set of fits. [Checked sign-cone geometry](../../scripts/replay_inputs/retrieval_ranking_cone_lean/README.md)

With five matched generated rank-three seeds and 1,152 train exposures per arm, blocked and covered schedules have identical query and key marginals. Two blocked teachers agree on all fit labels and reverse every target cross order. Covered training raises strict two-presentation recombination accuracy from 50.00% to 98.02%, with paired gain +48.02 [47.19, 48.75] points. Complete held queries rise from 9.48% to 88.75%. On 60 preselected covered comparisons, exact sign certificates classify 20 as forced and 40 as reversible in the unrestricted family. The trained low-rank scorer gets 40/40 mirrored presentations correct on the forced set and 76/80 on the reversible set. These are unseen pairings of familiar items. [Matched schedule](../../scripts/replay_inputs/retrieval_pair_coverage/CPU_RESULT.md) · [Exact forced and reversible cases](../../scripts/replay_inputs/retrieval_sign_certificates/README.md)

Identifiability can coexist with poor learning. In a rank-one signed graph, products of observed edge labels determine a held sign along any path. A degree-preserving swap connects the graph, and exact propagation achieves 100% on the held cross-group signs. The matched rank-one Adam fit changes only +0.79 [−1.46, +3.17] points across 12 paired seeds. Exact local certificates locate suboptimal minima near all 24 connected endpoints. On 24 fresh paired seeds, an equal-displacement initialization comparison improves final connected accuracy by +34.61 [30.59, 38.82] points when its direction is aligned with the train-observed chart. The result concerns that objective, graph and initialization. [Connected fit](../../scripts/replay_inputs/paired_connectivity/RESULT_E524.md) · [Certified endpoints](../../scripts/replay_inputs/paired_connectivity_curvature/README.md) · [Equal-displacement test](../../scripts/replay_inputs/paired_connectivity_equal_displacement/README.md)

A natural check narrows the transfer claim. On original-test Mandarin IM-TQA with common features and fixed training scale, the matched rival-learning interaction is −1.01 [−4.92, +1.81] points, below its registered +10-point target. The source-component interval describes that population. Native retrieval capacity, supervision and full evidence delivery remain separate measurements. [Held native comparison](../../scripts/replay_inputs/imtqa_matched_observation_learning/RESULT.md)

## 5. Relationship to prior work and limits

Attention-width restrictions inform the log-odds comparison. Work on attention identifiability already characterizes value-null space and key realizability, and analysis of transformed values establishes why probability magnitude alone is an incomplete interpretation. The specific theoretical contribution here is a sharp attainable-write region and separation for a radial witness on unchanged keys. The physical comparison asks whether this distinction survives the value map and native suffix in the measured model. [Bhojanapalli et al.](https://proceedings.mlr.press/v119/bhojanapalli20a.html) · [Brunner et al.](https://openreview.net/forum?id=BJg1f6EFDB) · [Bhardwaj et al.](https://aclanthology.org/2021.acl-long.94/) · [Kobayashi et al.](https://aclanthology.org/2020.emnlp-main.574/) · [Geiger et al.](https://arxiv.org/abs/2106.02997)

Low-rank completion and synchronization already make observation patterns consequential, and factorized matrix completion can have bad local minima even under uniqueness. The controlled retrieval comparisons exhibit these distinctions for ordinal query–key supervision with matched marginal exposure and common held keys. [Király, Theran and Tomioka](https://jmlr.org/papers/v16/kiraly15a.html) · [Singer](https://pmc.ncbi.nlm.nih.gov/articles/PMC3003935/) · [Yalçın et al.](https://proceedings.mlr.press/v151/yalcin22a.html)

The fixed-key proofs concern their declared masks, biases and value banks. The interventions concern selected sites, generated task families and a restricted payload readout in three checkpoint pairs. The sign-cone result is unrestricted and the generated recombination result uses familiar features. The native results show how much remains to establish about novel item generalization. The evidence supports a theory of when a retrieval score distinction can matter and where it appears in the measured models. Architecture-wide accuracy and serving performance are separate questions.

[Extended evidence and supplementary Llama experiments](EXTENDED_EVIDENCE.md) · [Proof and experiment ledger](PAPER_ARGUMENT.md) · [Worked examples](https://www.raulv.dev/KAM/radial.html#functional-reach)
