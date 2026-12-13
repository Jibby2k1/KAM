# What can a temperature change reproduce?

A head uses one temperature for many queries. Even when each query can individually imitate a change in the key penalty by adjusting its temperature, **the required adjustments may disagree**. The residual D measures how much of that penalty direction remains after fitting the best single temperature direction.

[Lean proof](Fisher.lean) · [Compiler and axiom audit](audit.log) · [Reproduction script](proof.sh)

## From probabilities to geometry

Fix one head and its queries and keys. For each row r, let p be its raw attention law over a finite padded set of keys. Masked keys have probability zero. Row weights aᵣ are strictly positive and can sum to one for averaging. Write z for the logits, λ for penalty strength and τ for log inverse temperature. At a fixed model state,

    z = exp(τ) (q · k − λ ‖k‖² / 2) / √d
    v = ∂z/∂λ = −exp(τ) ‖k‖² / (2√d)
    w = ∂z/∂τ = z.

Differentiating log softmax in a score direction x gives x minus its probability-weighted row mean. The expected product of two such derivatives is therefore a covariance. This motivates the Fisher inner product used here. The Lean argument starts from the finite sums defining that covariance and does not formalize this differentiation.

For each row,

    Covₚ(v,w) = ½ Σᵢⱼ pᵢ pⱼ (vᵢ − vⱼ)(wᵢ − wⱼ).

Theorems pair_covariance and pooled verify this identity and its weighted sum over rows. A row with one visible key contributes zero. Adding a row-specific constant to either direction has no effect. In the remaining algebra, each index means a row and a pair of keys, with weight aᵣ pᵢ pⱼ / 2. The pair differences are x and y. For the associated weighted products write A = ⟨x,x⟩, B = ⟨y,y⟩ and C = ⟨x,y⟩.

## Exact test for a shared temperature

For B positive, set t★ = C/B and D = A − C²/B. The orthogonal and projection theorems give

    ⟨x − t★y, y⟩ = 0
    ‖x − ty‖² = D + B(t − t★)².

Consequently D is nonnegative, attained and minimal. The minimizing t is unique when B is positive. If B = 0, all supported temperature differences vanish, C = 0, and every t has residual A. The Lean definitions use division by zero equal to zero, so t★ = 0 and D = A in this case. The proof handles both branches. Squared correlation C²/(AB) is undefined when A or B vanishes.

Theorem shared_rule gives the exact condition

    D = 0  ⇔  there exists one t such that for every row r
               there exists a constant cᵣ with vᵣᵢ = t wᵣᵢ + cᵣ
               for every key i with pᵣᵢ > 0.

The order of the quantifiers matters. A different offset is free for each query. All rows must share the same slope. A tied pair of logits can only match if the penalty direction also ties on those keys.

## Two keys can be enough

For binary rows, write xᵣ and yᵣ for the two key differences and mᵣ = aᵣ pᵣ₁ pᵣ₂. If each row can match individually, xᵣ = sᵣ yᵣ for some local slope sᵣ. Put bᵣ = mᵣ yᵣ² and B = Σ bᵣ > 0. Theorem pooled_disagreement proves

    D = Σᵣₛ bᵣ bₛ (sᵣ − sₛ)² / (2B).

This is total sensitivity B times the weighted variance of the requested slopes. The binary_conflict witness takes two equally weighted rows with unit temperature gap, common probability product b > 0, and penalty gaps −1 and −3. Each row can be fit exactly on its own. The pooled squared error is b + b(t + 2)². Choosing t = −2 still costs b. For unit logit gaps, b = exp(1)/(1 + exp(1))² ≈ 0.196612.

## Why the size of D depends on coordinates

The earlier [reciprocal score identity](../key-penalty/Gauge.lean) holds for every nonzero scale r. With λ > 0, rescale q to q/√λ and k to √λ k, and use penalty 1. The dot term and penalized score stay unchanged. This applies even above λ = 1 when queries and keys have untied, freely scalable affine projections, including their biases. The mapping is singular at λ = 0. Tied projections, normalization constraints or other consumers of Q and K require separate analysis.

At the corresponding states, the unit-penalty derivative scales to λv while w and the attention law stay fixed. Theorem rescale_D proves that multiplying the first direction by c multiplies D by c². Thus the equivalent unit-penalty representation gives D′ = λ² D. The zero condition and, where defined, D/A are invariant under this positive change of units. For positive λ, λ² D is the residual in log-penalty coordinates. Reversing the inward direction at the radial endpoint also preserves D.

A large D can reflect parameter units. Positive D identifies a first-order difference from temperature at fixed representations. It does not establish extra capacity relative to retuning query and key projections, identify a unique penalty, predict held loss, account for the downstream self clamp or establish a finite-step optimum.

## Verification

Run `bash proof.sh` with Lean 4.23.0 and Mathlib v4.23.0 available. The script treats warnings as errors and verifies the axiom list for all 18 theorems. Each depends only on propext, Classical.choice and Quot.sound. The earlier reciprocal identity is a separate proof. This package makes no claims about numerical training runs.

## What happened in the trained heads?

![Two conflicting query preferences and the measured residual fraction during training](penalty-geometry.png)

The left panel plots the two-query example above. The right panel is a descriptive follow-up to the [matched learning test](../learned-rule/README.md). For each head, fit and checkpoint we used the first 64 training windows from that fit's initial permutation. For each of the 150 query positions we centered the two score directions under the raw attention probabilities. We averaged their covariances, then formed D/A before averaging ratios over the 16 fits and six heads. Each faint line tracks a head index averaged across fits. The horizontal axis spaces checkpoints equally.

At step 512 the fraction of squared penalty sensitivity left after the best temperature adjustment was 98.3% from dot and 81.0% from radial. All denominators were positive. We reconstructed the residual from the covariances and checked the normalized ratio under three positive rescalings. The earlier fixed rule controls remained competitive in predictive loss. This is a measurement of local score geometry on training inputs. It is neither a fraction of predictions changed nor a measure of information gained.

[Head means](invariant.csv) include the mean fraction and separate means of D and A. A ratio of those two means generally differs from the reported fraction. Run `python chart.py` to reconstruct the graphic.
