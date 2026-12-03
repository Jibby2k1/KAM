# Learning the Geometry of Retrieval

December 3, 2026 research handoff

[Working manuscript](MANUSCRIPT.md) · [Confirmatory study](CONFIRMATORY_PLAN.md) · [Extended evidence](EXTENDED_EVIDENCE.md) · [Benchmark scorecard](../../docs/research/BENCHMARKS.md) · [Lean proof index](../../docs/research/FORMAL_VERIFICATION.md) · [Interactive course](https://www.raulv.dev/KAM/radial.html#functional-reach)

## Paper claim

With the original keys and values fixed, a radial score can preserve every order and tie while producing a write no dot query produces. In the exact four-key construction, the gap is **0.068399 in \(L^1\)**. A probability refit matches key moments, so affine value dependence cancels the difference exactly. Residual value variation controls transmission. Trained models exhibit each step of this mechanism, with finite score constraints and downstream sensitivity deciding which differences matter.

The theory also gives exact pooling gaps. Each scalar projection can fill its entire interval while the joint write misses a boundary point. In the same antipodal bank, \(k\) independently queried equal-weight heads leave a worst edge gap of **\(1/(2k)\)**. Fixed unequal weights produce signed subset sums along the face, and weighting two heads adaptively fills it in closure. The conclusion is for a shared value basis and scalar pooling. [Derivation, checked finite examples and weighted optimization](../../scripts/replay_inputs/weighted_head_write_face/ENVELOPE.md) · [Vector figure](fixed-head-write-envelope.pdf)

For a fixed metric \(M\), the radial score is \(q^\mathsf T Mk-\frac12 k^\mathsf T Mk\) up to a common query term. The optional extra degree is a key-energy feature. A dot scorer with one added coordinate can represent the same probability table in the stated construction. The scientific question is when the original fixed representation lacks the required write, when the values expose a score difference, and whether training finds a direction aligned with useful predictions. [Exact fixed-key region](../../scripts/replay_inputs/fixed_key_functional_reach/RESULT.md) · [Probability-width theorem](../../scripts/replay_inputs/radial_probability_width/RESULT.md) · [Finite value transmission](../../scripts/replay_inputs/finite_moment_write_bound/README.md)

## Where the difference goes

| Question | Result |
| --- | --- |
| Can the trained write be reached directly? | Direct same-key fitting recovers the write and all 192 logits within FP32 tolerance in **452/768** fresh views versus zero for probability refitting. The other **316** remain unresolved. |
| Does a finite score budget make a provable difference? | In the distinct archived cohort, **167/768** writes are impossible within **0.125 nats** of score oscillation. Explicit same-key queries match **343/768** within **4 nats**. |
| Can the frozen decoder use the direction? | At the original dose, a label-assisted gradient direction changes the fixed-rival margin by **0.05082** logits versus **0.00138** for the observed radial direction. At four times the dose the respective values are **0.21462** and **0.01892**. |
| Does the effect survive coherent text? | Across six TinyStories decoders, **667/768** clear the score-change floor, **640/768** also clear the write floor, and **222/768** clear all three including terminal logits. Independent affine-value controls are bitwise equal. |
| Can a stronger affine tangent control reproduce the finite write? | In 384 existing label-free views, the unrestricted retained tangent fits numerically throughout. The matched budget certifies a greater than 10% tangent miss on **143**. Physical joint reproduction reaches **83/384** at +1/16 and **3/384** at the original selected dose. |

[Original-FP32 recovery](../../scripts/replay_inputs/represented_direct_write/RESULT.md) · [Finite score certificate](../../scripts/replay_inputs/fixed_key_logit_budget/RESULT.md) · [Equal-dose positive control](../../scripts/replay_inputs/suffix_write_response/RESULT.md) · [Signed dose curve](../../scripts/replay_inputs/suffix_dose_response/RESULT.md) · [Coherent-text crossover](../../scripts/replay_inputs/coherent_text_write_geometry/RESULT.md) · [Matched affine tangent replay](../../scripts/replay_inputs/affine_write_shadow/RESULT.md)

Direct finite matching at the original score budget recovers **10/384** TinyStories validation views and **26/768** WikiText views. At four times the score RMS budget it recovers **273/384** and **504/768** with the original keys. Both full-write and terminal tolerances are applied after physical issue. This shows that many of the observed mismatches are conditional on the score budget and the chosen fit. Remaining failed searches cannot decide global reach. [Finite fits and pooled receipts](../../scripts/replay_inputs/finite_affine_write_shadow/RESULT.md) · [Vector budget figure](finite-affine-write-budgets.pdf)

The fourfold-budget result **replicates** on 128 additional human-written articles. It gives **513/768** matches, **66.80% [63.28%, 70.31%]**, compared with **25/768** at the original budget. The fourfold advantage is **63.54 [60.16, 66.93] points**, above both registered replication thresholds. This cohort is disjoint at the exact article-component and input-byte checks, within the same named WikiText corpus. [Independent native replication](../../scripts/replay_inputs/fresh_wikitext_write_geometry/RESULT.md)

## Why the nonlinear effect can look larger at a finite dose

| Check | Outcome |
| --- | --- |
| Near-stock scope | The energy residual uses about **37%** of the principal non-affine write tangent on both WikiText and TinyStories. At RMS 1/16, the principal non-affine direction moves terminal logits **3.07×** as much on WikiText and **2.80×** on TinyStories. The principal affine direction moves them further. |
| Fitted-dose routing | Keeping downstream memory membership fixed preserves the large responses. The energy-minus-principal mean odd terminal slope is **+0.313 [0.021, 0.759]** under the stock membership lock. Five views make up **42.1%** of the locked energy response. |
| Matched RMS clipping | The stock-weighted cosine with the original direction is **0.9702**, and the local tangent changes from **0.1201** to **0.1249**. Mean odd terminal motion falls from **0.7925** to **0.1565**. |
| Rare-group mass intervention | Keeping the edited conditional probabilities while holding the rare group's total mass lowers mean odd terminal motion to **0.1670**, a **78.93% [66.63%, 86.76%]** reduction. |
| Equal-stock-mass comparator | Holding the same amount of initial mass from high-probability keys changes the odd slope **0.79250 → 0.79162**. It stays **0.625 [0.328, 1.095]** above the rare-group hold. |
| Terminal prediction distribution | The rare hold reduces mean forward KL from **0.00399755** to **0.00000894** nats, **99.78% [96.80%, 99.93%]**. Five views supply **95.5%** of the original KL. [Predictive motion](../../scripts/replay_inputs/rare_group_predictive_motion/RESULT.md) |

Mean-zero score edits can have vanishing stock-weighted RMS and still move almost all attention to a rare slot across changing stock rows. The checked two-slot counterexample predicts strong even and odd responses together. The native mass intervention uses that distinction to isolate what moves through the finite model. The fixed input cohort, score sites, and model roster bound this mechanistic claim. [WikiText operator](../../scripts/replay_inputs/native_score_operator_geometry/RESULT.md) · [TinyStories replication](../../scripts/replay_inputs/tiny_score_operator_replication/RESULT.md) · [Checked rare-key theorem](../../scripts/replay_inputs/rare_key_score_tail/README.md) · [Group intervention](../../scripts/replay_inputs/rare_group_mass_mechanism/RESULT.md) · [Equal-mass control](../../scripts/replay_inputs/equal_stock_mass_control/RESULT.md) · [Vector figure](rare-key-motion.pdf)

## Does supervision turn the extra direction into better predictions?

One coefficient was fitted on 256 TinyStories adaptation stories for each score direction and checkpoint. The validation check preserved the coefficients. Each held input contributes one next-byte target, with 128 source groups per corpus and six fixed models weighted equally.

| Held role | Stock NLL | Affine NLL | Residual NLL | Residual gain over affine | Residual gain over stock |
| --- | ---: | ---: | ---: | ---: | ---: |
| TinyStories | 0.600305 | 0.600058 | 0.600150 | −0.000092 [−0.001954, +0.001896] | +0.000155 [−0.000789, +0.001117] |
| WikiText | 2.871107 | 2.873134 | 2.876682 | −0.003549 [−0.014162, +0.005539] | −0.005576 [−0.015215, +0.001923] |

All modeled components pass the physical coverage criterion. Neither role passes the joint +0.001 nats-per-byte practical gate. WikiText uses a **project-held, human-written role from the publisher training split**. The official test contained only 62 articles and all were already scored in the project. Stock WikiText meets the registered competence checks. [TinyStories](../../scripts/replay_inputs/learned_text_score_direction/RESULT.md) · [WikiText source and controlled results](../../scripts/replay_inputs/frozen_wikitext_score_transfer/RESULT.md) · [Vector figure](learned-score-transfer.pdf)

The exact output identity expresses NLL gain as target correction minus the cost of moving the predictive distribution. The nonlinear edit's correction and cost are **+0.000458 and 0.000303** nats on TinyStories and **−0.002514 and 0.003061** on WikiText. Both correction intervals include zero. This distinguishes a measurable prediction change from alignment with held targets. [Loss decomposition and paired uncertainty](../../scripts/replay_inputs/finite_output_loss/RESULT.md)

In three routed checkpoints, retaining the stock top four supports on WikiText reduces the nonlinear edit's NLL by **0.002814 [0.000423, 0.005613]**. The affine edit improves **0.002506** descriptively. Their membership-effect difference is **0.000308 [−0.004027, +0.004782]**. The joint mechanism gate is unmet. Same-membership and no-memory controls are bitwise exact. This controlled effect concerns the original held articles and a fixed routing intervention. [Paired membership replay](../../scripts/replay_inputs/native_membership_likelihood/RESULT.md)

## Formal and empirical boundaries

- The observed limitation is relative to prepared keys, declared masks, values and budget. Changing the key table can restore write capacity. [Free-key value-span result](../../scripts/replay_inputs/value_span_moment/README.md)
- Exact tangent agreement can hide finite differences. In a four-slot construction with equal score RMS, both write tangents are \(1/4\). The finite gap is positive at every nonzero common dose and is asymptotic to \(\beta^2/2\). [Lean tangent and trust-ball replay](../../scripts/replay_inputs/affine_write_shadow/formal/README.md)
- The best uniform scalar witness for a write measures distance to the closed convex hull. A witness can therefore miss a joint exclusion. The independent-box and coupled finite tests certify zero exclusions on the **384** TinyStories and **768** WikiText views they reuse. The per-view joint distances remain unresolved. [Lean convex-hull result](../../scripts/replay_inputs/scalar_witness_hull/README.md) · [Native certificate audit](../../scripts/replay_inputs/coupled_finite_write_certificate/RESULT.md)
- Route changes have a threshold and a value effect. A strict pairwise score-gap bound protects membership. At a one-support tie swap, the write jump is the tied support's normalized mass times the payload difference. One native replay localizes a large numerical gap to one membership switch, with the maximum logit error dropping from 0.105968 to about \(1.05\times10^{-5}\) upon restoring that route. [Hard-route proofs and replay](../../scripts/replay_inputs/native_route_rounding/RESULT.md)
- The paper's current empirical claim concerns fixed sites in these checkpoint families and the two declared text roles. An architecture-wide generalization or perplexity improvement would require matched end-to-end training and independent evaluation. The fixed-score experiments test whether the particular non-affine direction survives and helps through the original suffix.

## Confirmatory sequence

Test the score geometry in a larger independently trained decoder with an explicit dot-plus-key-energy control. The highest-priority learned comparison is a matched affine direction versus a non-affine direction at the same local score budget and a measured finite cap. Use a fresh external holdout, route locks where applicable, and target correction as well as overall NLL. [Confirmatory design and claim decisions](CONFIRMATORY_PLAN.md)

The learning-dynamics tracker links this milestone most directly to LD02 representation geometry, LD05 Q/K geometry and LD08 information geometry. The new work gives exact local geometry, finite causal interventions and an independent text-source comparison on the same checkpoints. Broader training trajectories, generalization across independently fitted backbones and end-to-end quality remain open. [Prior work-package status](../learning_dynamics_dec02/HANDOFF.md) · [Active research plan](../../docs/research/RESEARCH_PLAN.md)

The public artifact set includes exact prerequisites, checked proofs and owner-side aggregate commitments. The new GPU experiments used Joel allocations with no Bala GPUs. HiPerGator labels, raw score tapes and model weights remained local. Earlier launcher corrections covered output modes, a source path and a read-only array interface. The linked results identify the successful reruns. Automatic approval review declined one optional private score export. Completed owner-local diagnostics and shareable results are recorded above.
