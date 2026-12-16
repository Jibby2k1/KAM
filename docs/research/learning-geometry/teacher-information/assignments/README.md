# What does a teacher say about the other labels?

A teacher puts 60% on the correct outcome, 30% on A and 10% on B. Another teacher reverses A and B. They report exactly the same confidence and entropy. A student that scores A and B equally pays **the same loss** under both. Yet their learning signals push the student in opposite directions.

![Two teachers exchange probabilities on A and B while keeping 60% on the correct outcome. At a tie the losses agree but their slopes are opposite.](assignment.png)

## A worked example

Let the student's scores be 1 for the correct outcome, g/2 for A and −g/2 for B. Its probabilities are proportional to the exponentials of these scores. With natural logarithms, the original and swapped cross-entropies are

    L_original = log(exp(1) + exp(g/2) + exp(−g/2)) − 0.6 − 0.1 g
    L_swapped  = log(exp(1) + exp(g/2) + exp(−g/2)) − 0.6 + 0.1 g

At g = 0, the slopes are −0.1 and +0.1. A gradient descent step on g increases the gap under the first teacher and decreases it under the second. At g = 2 the swapped loss is 0.4 nats higher. At g = −2 it is 0.4 nats lower. The average teacher assigns 20% to each alternative and gives the middle curve.

## The information discarded by smoothing

For one example with a known correct label, let m be the total mass on the n alternatives. Write p for the **conditional** probabilities among those alternatives. The full teacher T has probabilities (1−m, m p₁, …, m pₙ). The smoothed target U retains 1−m and distributes m uniformly. Assume n ≥ 1, 0 < m < 1 and strictly positive normalized p. For entropy H in nats,

    KL(T ∥ U) = H(U) − H(T) = m [log n − H(p)].

The correct-label term cancels. In every other term, the ratio m pᵢ / (m/n) reduces to n pᵢ. Summing gives the identity. The cost is positive whenever p is nonuniform. In the example it is 0.0523 nats. This measures the cost of predicting U when T is the reference distribution. Whether T helps against real outcomes remains an empirical question.

## Why the assignment matters

Let zᵢ be the student logit for alternative i, with all logits fixed. Reassign pᵢ to obtain qᵢ while keeping the total mass m. In the cross-entropy difference the softmax normalizer and true-class term cancel exactly.

    L(q) − L(p) = m Σᵢ (pᵢ − qᵢ) zᵢ
    L(swap i,j) − L(p) = m (pᵢ − pⱼ)(zᵢ − zⱼ)

Any permutation preserves the teacher entropy. Changing just zᵢ by t moves the loss gap by exactly t m (pᵢ − qᵢ). These formulas hold for any finite move in that logit. They also show how an assignment can be invisible to a loss measurement at one point but visible to the next optimization step.

## When a shuffle acts like smoothing

Average over a balanced family of permutations at the **same student**. Each coordinate must receive mean conditional mass 1/n. The full set of cyclic shifts, including the identity, suffices. With Tπ denoting each shuffled teacher and S the student,

    meanπ CE(Tπ, S) = CE(U, S)
    meanπ KL(Tπ ∥ S) = KL(U ∥ S) + KL(T ∥ U).

The loss slopes differ even though the first average agrees. For every permutation, the sum of squared differences between the shuffled and smoothed logit slopes is

    m² (Σᵢ pᵢ² − 1/n).

This measures the size of the assignment-dependent signal in score space. The signs of those differences specify which outcomes are favored. A single frozen shuffle need not be balanced. Excluding the identity from the cyclic family generally breaks balance too. If the student changes between draws, early assignments can affect later predictions and optimizer state. The equal-loss identity makes no assertion of equal trained models.

## What an experiment can distinguish

Compare a student trained on T with one trained on a permutation to preserve the confidence and entropy while changing assignments. Compare the permutation with U to test the effect of keeping uneven probabilities under disrupted assignments. Constructing both controls uses the correct training label. A benefit over either control should be checked on separate examples and sources. These identities alone give no guarantee of lower held loss, a mechanism inside a trained network, or an advantage for any particular architecture.

## Verification

[Lean source](Teacher.lean) · [Compiler record](run.log) · [Axiom audit](proof.log) · [Independent check](check.py) · [Check results](check.log)

Lean and Mathlib 4.23.0 compiled 25 results with warnings treated as errors. The axiom audit lists only propext, Classical.choice and Quot.sound. The formal statements include fixed-mass KL, strictness, entropy, finite slope differences, the exact swap cost, balanced averages and the squared slope formula. The worked example and the training interpretation follow from these formulas.

Run `lean -DwarningAsError=true Teacher.lean` in a matching Mathlib environment and `python3 check.py`. The independent check evaluated 1,000 randomized examples with 1–31 alternatives at selected sizes and 54,397 balanced assignments. It recomputed cross-entropy from full probability vectors, varied individual logits directly and enumerated every permutation on selected cases through eight alternatives. Maximum absolute discrepancy across checks was below 2 × 10⁻¹⁴.
