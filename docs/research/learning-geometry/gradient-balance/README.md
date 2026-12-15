# Reconstructing a discarded gradient

Can we train the same model while always evaluating the bends in their original directions? In a short controlled replay, yes. **The direction gradient was recoverable from the gradients of the other maps.** Dropping it without compensation changed the training path.

![Across sixteen CPU runs, reconstruction tracks the ordinary training path while simply freezing the directions diverges](balance.png)

## Where the information went

In one plane, let Q and K include the biases in their last column. For a query input x and a key input y, append 1 for the bias. The query q is Qx and the key k is Ky. The final query is

    z = q + W (|Vq + b| − μ).

The [coordinate experiment](../bend-coordinates/) showed how an invertible change of directions can disappear from all attention scores. The same symmetry constrains the gradients. Write G for a gradient of the loss with respect to a matrix, before clipping and weight decay. In these untied heads,

    Vᵀ G_V = G_Q Qᵀ − K G_Kᵀ + G_W Wᵀ.

If V is invertible, solve this equation for G_V. Do not divide entries one by one. This is a matrix solve.

## A derivation for one score

For the unscaled score zᵀk, write r = z − q. Let h be the gradient reaching q through the bend alone. The total query gradient is k + h. Look at row i and column j of the balance above.

| Contribution | Value |
|---|---|
| Query | (kᵢ + hᵢ) qⱼ |
| Key, subtracted | −kᵢ (qⱼ + rⱼ) |
| Output | kᵢ rⱼ |
| Sum | hᵢ qⱼ |

The terms involving k cancel, leaving the contribution to Vᵀ G_V. For example, take kᵢ = 2, qⱼ = 3, rⱼ = 1 and hᵢ = 0.5. The three contributions are 7.5, −8 and 2. They sum to 1.5. Multiplying all four terms by the same upstream score derivative preserves equality. Sum over query and key pairs and incorporate the score scale in that derivative.

[Lean proofs](Balance.lean) cover scalar cancellation, finite accumulation and inversion given the equality. They do not verify automatic differentiation or AdamW. [Axiom check](Balance.log) · [Standalone numerical check](independent.py). An independent NumPy implementation tested 128 central differences away from kinks. Maximum absolute error divided by the larger of one and the maximum absolute numerical gradient was below 1.5 × 10⁻⁹.

## How to replay the trajectory

At each step choose the original directions V₀ and set A = V₀⁻¹V. Evaluate the model using Q′ = A Q, K′ = A⁻ᵀ K, W′ = A W, V′ = V₀. Keep offsets and center unchanged. Erase the V′ gradient using a hook. Pull back the other gradients with A held fixed.

    G_Q = Aᵀ G_Q′
    G_K = A⁻¹ G_K′
    G_W = Aᵀ G_W′

Now reconstruct G_V from the balance, clip the full gradient and update the original parameters and moments. The next step uses a fresh A. The replay retains virtual V and AdamW state. The hook discards an already computed gradient. There is no demonstrated reduction in training cost or memory.

We ran four starts for each combination of random perpendicular or diagonal directions and original or centered training. Each run used 12 double-precision CPU updates on four training windows per update with a constant learning rate of 0.002. This is a numerical fixture with its own schedule, separate from the [512-step HPG comparison](../plasticity/).

| Largest absolute discrepancy across 192 steps | Value |
|---|---:|
| Direction gradient | 4.25 × 10⁻¹⁸ |
| Any gradient | 3.83 × 10⁻¹⁶ |
| Logits | 6.61 × 10⁻¹⁴ |
| Updated parameters | 1.89 × 10⁻¹³ |

Values rounded upward. With V fixed and no compensating update, the maximum logit discrepancy reached 0.000434. This measures departure from the baseline path, not a loss of predictive accuracy. Fixed-direction training can still find another good solution. Extra losses on the individual parameters, tied projections or a change in the score formula require a fresh derivation.

[Trace](trace.csv) · [Plot](plot.py)
