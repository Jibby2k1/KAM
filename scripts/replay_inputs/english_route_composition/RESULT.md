# The interaction moves with the evidence

With the same two learned evidence scores as inputs, an affine query recovered 0% of complete held families, and a SiLU query reached 100%. Giving the instruction score to the candidate keys also reached 100% with an ordinary dot product and reached that score by step 8 instead of step 128. This separates the difficulty of encoding evidence from the difficulty of combining it. [Protocol](PROTOCOL.md) · [Learning curves and score fields](../../../docs/demo/media/english-route-composition.png)

## Holdout comparisons

The head sees the learned article-assignment margin and the signed keep-or-switch margin from frozen, separately supervised readers. A family passes if the head answers all cue combinations in both clause orders on held ordinal wording. The eight seed-paired fits used the same 16 stored scalars, labels, update schedule and nominal feature computations. The product and split heads have fewer effective degrees of freedom because their input coordinates are tied or fixed. Across 512 held article pairs, the preregistered SiLU improvement over affine in log-update accuracy area was **+41.48 percentage points [32.81, 50.85]**. Every paired seed favored SiLU. Across the separate 102 pairs the improvement was **+41.57 points [32.81, 50.95]**. These intervals are conditional on the fixed article rosters.

| Readout | Terminal strict accuracy | First saved step at 100% across eight fits | Normalized article-swap score residual |
| --- | ---: | ---: | ---: |
| Affine query | 0% | — | 1.746 |
| SiLU query | 100% | 128 | 0.408 |
| Quadratic query | 100% | 32 | 0.102 |
| Learned explicit product | 100% | 8 | 0.0000015 |
| Dot, rule in candidate key | 100% | 8 | 0.070 |
| Unfitted product of observed scores | 100% | Before training | 0 |

The residual is the RMS of the sum of the original score and the score after exchanging the two candidate slots, divided by original score RMS. Exactly antisymmetric scores have a zero residual. The learned SiLU still made every mirrored held decision correctly despite unequal score magnitudes.

## What the model learned

An affine score adds two weighted inputs. On the four corners formed by taking two article scores and two instruction scores, each diagonal has the same total. The requested decision needs one diagonal to be positive and the other negative. The [Lean proof](RouteComposition.lean) checks this contradiction even when the article scores have unequal magnitudes. It also checks that placing the two opposite instruction signs in the keys gives dot-score difference equal to twice the desired product.

Removing the even component of every SiLU unit in the frozen head dropped complete held recovery from **100% to 0%**. Keeping only the even component recovered **12.5%** across the matched fits. Curvature was necessary within this fit, and the full decision also used its affine terms. The two instructions appear on the horizontal dashed lines in the plot. Success on them leaves much of the intervening plane unconstrained.

On a 65 × 65 sampled score plane at threshold 0.05 times the field RMS, correctly separated opposite-sign quadrants occurred in **3/8 SiLU**, **7/8 quadratic** and **8/8** in each product-based fit. The count requires two components per sign, correct signs at the four fixed anchors and separation between the same-sign anchors. At the strict sign threshold the learned key-dot retained this count in all eight fits. The learned explicit product retained 0/8 at that threshold because small residual terms affected the neighborhoods of the zero axes. Held accuracy and field topology therefore answer different questions. These are grid components on a specified two-dimensional input plane.

## Scope and verification

This is an intervention on a learned composition head after the evidence has been identified. The source reader relied on literal title spans, an ordinal dictionary and structured training notes. The instruction decoder supports the two known phrasings. This result does not establish that end-to-end KAM recovers these factors from unrestricted text. In the separate [frozen English-embedding experiment](../natural_e5_three_factor_binding/RESULT.md), neither the affine nor nonlinear heads solved complete families.

The [generated checks](fixture_composition.py) verify equality of the split and product routes, the candidate exchange diagnostic, sampled quadrant recovery and exact SiLU decomposition. Two independent fits and two held runs reproduced the fit lock SHA-256 `3abda0b9ace2b867b5ba3522df6e548e839d8158ce3a1746da5496c8dbe5a4c9` and the decompressed [held aggregate](held.safe.json.gz) SHA-256 `d8e02c60a5bdcf348261a70be624b50640a7eb97f2a86767ace42b415f047b44`. The aggregate includes score grids and summaries of held groups, without article strings, per-example vectors or private model weights. All four Lean statements compiled in Lean 4.23.0 and Mathlib with warnings treated as errors. [Axiom audit](lean-axioms.txt)
