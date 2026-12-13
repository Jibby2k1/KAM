# Full gradient correction recovers ordinary log loss

Smoothing both predictions and labels changes how strongly different tokens affect learning. With positive probabilities, the transformation is reversible if we keep the model and reference distributions. **Applying the exact inverse to each token's logit gradient gives ordinary cross-entropy training again.** This rules out a distinct optimizer based solely on applying that full correction before backpropagation.

## From the score to the gradient

Fix a finite vocabulary, strictly positive distributions p and c with total one, and an observed token y. Let q be its one-hot vector and v=p−q. The components of v sum to zero. This zero-sum plane is the tangent space of the simplex. Ordinary negative log likelihood has logit gradient v.

The [protocol](../PLAN.md) uses twice the cross entropy of (q+c)/2 against (p+c)/2. Keep c fixed. Define rᵢ=vᵢ/(pᵢ+cᵢ) and μ=Σᵢ pᵢ rᵢ. For any logit displacement d, probabilities along the displacement are

$$
 p_i(t)=\frac{p_i e^{td_i}}{\sum_j p_j e^{td_j}},
 \qquad p_i'(0)=p_i\left(d_i-\sum_j p_jd_j\right).
$$

The score derivative with respect to probability i is −(qᵢ+cᵢ)/(pᵢ+cᵢ)=rᵢ−1. The constant term vanishes because the probabilities sum to one along the path. Applying the chain rule gives

$$
 S'(0)=\sum_i g_i d_i,\qquad
 g_i=p_i(r_i-\mu).
$$

Lean verifies this directional derivative for arbitrary d and the derivative of ordinary log loss. The factor of two matters. Using unscaled cross entropy would halve g.

## Why centering is reversible here

The weighted mean subtraction makes g sum to zero. To reverse it, gᵢ/pᵢ gives rᵢ up to a common shift. The condition Σᵢ vᵢ=0 fixes that missing number. Since Σᵢ(pᵢ+cᵢ)=2,

$$
 \sum_i (p_i+c_i)g_i/p_i
 =\sum_i v_i-2\mu=-2\mu.
$$

The inverse thus returns

$$
 v_j=(p_j+c_j)\left(\frac{g_j}{p_j}
       -\frac12\sum_i(p_i+c_i)\frac{g_i}{p_i}\right).
$$

This also sums to zero. The reverse composition follows by exchanging the weighting vectors p and p+c and their totals 1 and 2. The theorems `recover` and `restore` check both orders on every zero-sum input. The observed-token instance is `observed_deriv` and `corrected_ordinary`. Outside the plane an input proportional to p+c maps to zero, so the same inversion claim would fail.

## A map can be reversible and still shrink every update

Measure squared size by E(v)=Σᵢ vᵢ²/pᵢ. Expanding the centered square yields

$$
 E(g)=\sum_i p_i r_i^2-\mu^2
 =\sum_i \frac{v_i^2}{p_i}\left(\frac{p_i}{p_i+c_i}\right)^2-\mu^2.
$$

Every nonzero vector shrinks strictly in this weighted norm. This claim concerns the whole vector in the stated metric. Individual components and Euclidean angles can behave differently.

For a worked example take c uniform on three tokens, p=(1/297,1/297,295/297) and v=(1,−1,0). The first two reference probabilities are 99 times the corresponding model probabilities. The weighted mean μ vanishes, giving g=v/100. The inverse multiplies both the desired signal and any error in this direction by 100. Lean proves the general version in `ratio_mode` for any tangent contrast supported where cᵢ=k pᵢ. The example is a tangent direction, separate from the one-hot derivative result.

## Scope and verification

The algebra acts **per prediction**, with the original p and c, in exact arithmetic. For the same logits and parameter Jacobian, pulling the corrected vector back to model parameters therefore gives the same gradient as ordinary log loss. The usual chain rule gives this implication. It does not license inverting a sum of parameter gradients, changing existing Adam state, or commuting correction with clipping or other nonlinear operations. Zero probabilities, underflow, a reference differentiated through model parameters, partial correction and finite-precision training need distinct analyses. The numerical [diagnostic](../geometry.py) uses a probability-table surrogate. This proof establishes no model quality or transfer result.

[Gradient.lean](Gradient.lean) compiles with Lean and Mathlib 4.23.0. Run `sh proof.sh` with the dependencies available. The [audit](audit.log) records 20 theorems under warnings-as-errors and only propext, Classical.choice and Quot.sound.
