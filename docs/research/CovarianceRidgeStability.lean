import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
## Whole-family replacement at a fixed ridge objective

The abstract stationarity and strong-monotonicity formulation below applies to
the real Frobenius space by flattening a finite matrix. The logistic derivatives
and the statistical scope of the resulting margin certificate are separate.
-/

namespace KAM.CovarianceRidgeStability

open scoped RealInnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- A whole family can contain several layouts without multiplying the
replacement sensitivity, provided the within-family weights sum to one. -/
theorem family_gradient_norm {I : Type*} [Fintype I] (weight : I → ℝ) (gradient : I → E)
    {B : ℝ} (hWeight : ∀ i, 0 ≤ weight i) (hMass : ∑ i, weight i = 1)
    (hBound : ∀ i, ‖gradient i‖ ≤ B) :
    ‖∑ i, weight i • gradient i‖ ≤ B := by
  calc
    ‖∑ i, weight i • gradient i‖ ≤ ∑ i, weight i * B := by
      apply norm_sum_le_of_le
      intro i _
      rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (hWeight i)]
      exact mul_le_mul_of_nonneg_left (hBound i) (hWeight i)
    _ = B := by rw [← Finset.sum_mul, hMass, one_mul]

/-- Strong monotonicity converts a gradient change at the two endpoints into
    a norm bound. The gradient assumptions are local to the displayed points. -/
theorem distance_le_gradient_displacement (g : E → E) (x y : E)
    {ridge bound : ℝ} (hridge : 0 < ridge)
    (hstrong : ridge * ‖x - y‖ ^ 2 ≤ ⟪g x - g y, x - y⟫)
    (hgradient : ‖g x - g y‖ ≤ bound) :
    ‖x - y‖ ≤ bound / ridge := by
  by_cases hz : ‖x - y‖ = 0
  · rw [hz]
    exact div_nonneg ((norm_nonneg _).trans hgradient) hridge.le
  have hpos : 0 < ‖x - y‖ := lt_of_le_of_ne (norm_nonneg _) (fun h => hz h.symm)
  have upper : ⟪g x - g y, x - y⟫ ≤ bound * ‖x - y‖ :=
    ((le_abs_self _).trans (abs_real_inner_le_norm _ _)).trans
      (mul_le_mul_of_nonneg_right hgradient hpos.le)
  apply (le_div_iff₀ hridge).2
  by_contra! flip
  have strict := mul_lt_mul_of_pos_right flip hpos
  nlinarith only [hstrong.trans upper, strict]

/-- The old and incoming gradients can have unequal bounds. Whole-family
    replacement leaves the common regularizer and the other gradients fixed. -/
theorem replace_family_bound (g g' : E → E) (x y old incoming : E)
    {ridge n oldBound incomingBound : ℝ}
    (hridge : 0 < ridge) (hn : 0 < n)
    (hx : g x = 0) (hy : g' y = 0)
    (hstrong : ridge * ‖x - y‖ ^ 2 ≤ ⟪g x - g y, x - y⟫)
    (hreplace : g y - g' y = (1 / n) • (old - incoming))
    (hOld : ‖old‖ ≤ oldBound) (hIncoming : ‖incoming‖ ≤ incomingBound) :
    ‖x - y‖ ≤ (oldBound + incomingBound) / (ridge * n) := by
  have scale0 : 0 ≤ 1 / n := by positivity
  have hgradient : ‖g x - g y‖ ≤ (oldBound + incomingBound) / n := by
    calc
      ‖g x - g y‖ = ‖g y - g' y‖ := by simp [hx, hy]
      _ = (1 / n) * ‖old - incoming‖ := by
        rw [hreplace, norm_smul, Real.norm_eq_abs, abs_of_nonneg scale0]
      _ ≤ (1 / n) * (oldBound + incomingBound) :=
        mul_le_mul_of_nonneg_left ((norm_sub_le old incoming).trans
          (add_le_add hOld hIncoming)) scale0
      _ = (oldBound + incomingBound) / n := by ring
  calc
    ‖x - y‖ ≤ ((oldBound + incomingBound) / n) / ridge :=
      distance_le_gradient_displacement g x y hridge hstrong hgradient
    _ = (oldBound + incomingBound) / (ridge * n) := by
      rw [div_div, mul_comm n ridge]

/-- A common bound on both family gradients yields the factor two. -/
theorem replace_family_uniform_bound (g g' : E → E) (x y old incoming : E)
    {ridge n B : ℝ} (hridge : 0 < ridge) (hn : 0 < n)
    (hx : g x = 0) (hy : g' y = 0)
    (hstrong : ridge * ‖x - y‖ ^ 2 ≤ ⟪g x - g y, x - y⟫)
    (hreplace : g y - g' y = (1 / n) • (old - incoming))
    (hOld : ‖old‖ ≤ B) (hIncoming : ‖incoming‖ ≤ B) :
    ‖x - y‖ ≤ 2 * B / (ridge * n) := by
  rw [show 2 * B = B + B by ring]
  exact replace_family_bound g g' x y old incoming hridge hn hx hy hstrong
    hreplace hOld hIncoming

/-- If the replacement fit is only approximately stationary, its gradient
    residual enters additively along with the original fit residual. -/
theorem approximate_replace_radius (g g' : E → E) (x y : E)
    {ridge residualX residualY shift : ℝ} (hridge : 0 < ridge)
    (hstrong : ridge * ‖x - y‖ ^ 2 ≤ ⟪g x - g y, x - y⟫)
    (hx : ‖g x‖ ≤ residualX) (hy : ‖g' y‖ ≤ residualY)
    (hchange : ‖g y - g' y‖ ≤ shift) :
    ‖x - y‖ ≤ (residualX + residualY + shift) / ridge := by
  apply distance_le_gradient_displacement g x y hridge hstrong
  have direction : g x - g y = (g x - g' y) - (g y - g' y) := by
    abel
  rw [direction]
  exact (norm_sub_le _ _).trans
    (add_le_add ((norm_sub_le _ _).trans (add_le_add hx hy)) hchange)

noncomputable def signedMargin (x feature : E) (signedStock : ℝ) : ℝ :=
  signedStock + ⟪x, feature⟫

/-- A shared signed stock offset cancels exactly in the fixed-feature
    perturbation. The estimated feature and stock may differ across layouts. -/
theorem fixed_stock_margin_displacement (x y feature : E) (signedStock : ℝ)
    {radius : ℝ} (hRadius : ‖x - y‖ ≤ radius) :
    |signedMargin x feature signedStock - signedMargin y feature signedStock| ≤
      radius * ‖feature‖ := by
  have cancel : signedMargin x feature signedStock -
      signedMargin y feature signedStock = ⟪x - y, feature⟫ := by
    rw [signedMargin, signedMargin, inner_sub_left]
    ring
  rw [cancel]
  exact (abs_real_inner_le_norm _ _).trans
    (mul_le_mul_of_nonneg_right hRadius (norm_nonneg _))

/-- The strict threshold uses the absolute margin change. Equality at the
    threshold can produce an exact tie. -/
theorem positive_margin_of_strict_radius (x y feature : E) (signedStock : ℝ)
    {radius : ℝ} (hRadius : ‖x - y‖ ≤ radius)
    (hMargin : radius * ‖feature‖ < signedMargin x feature signedStock) :
    0 < signedMargin y feature signedStock := by
  have displacement := (le_abs_self _).trans
    (fixed_stock_margin_displacement x y feature signedStock hRadius)
  linarith only [hMargin, displacement]

/-- A symmetric certificate preserves a negative layout and thus certifies
    that a given robustly failing pair cannot become strict success. -/
theorem negative_margin_of_strict_radius (x y feature : E) (signedStock : ℝ)
    {radius : ℝ} (hRadius : ‖x - y‖ ≤ radius)
    (hMargin : signedMargin x feature signedStock < -(radius * ‖feature‖)) :
    signedMargin y feature signedStock < 0 := by
  have displacement := neg_le_of_abs_le
    (fixed_stock_margin_displacement x y feature signedStock hRadius)
  linarith only [hMargin, displacement]

/-- Apply the same replacement radius to two fixed layouts. -/
theorem strict_pair_of_uniform_radius (x y first second : E) (stock₁ stock₂ : ℝ)
    {radius : ℝ} (hRadius : ‖x - y‖ ≤ radius)
    (firstMargin : radius * max ‖first‖ ‖second‖ < signedMargin x first stock₁)
    (secondMargin : radius * max ‖first‖ ‖second‖ < signedMargin x second stock₂) :
    0 < signedMargin y first stock₁ ∧ 0 < signedMargin y second stock₂ := by
  have hr : 0 ≤ radius := (norm_nonneg _).trans hRadius
  exact ⟨positive_margin_of_strict_radius x y first stock₁ hRadius
      ((mul_le_mul_of_nonneg_left (le_max_left _ _) hr).trans_lt firstMargin),
    positive_margin_of_strict_radius x y second stock₂ hRadius
      ((mul_le_mul_of_nonneg_left (le_max_right _ _) hr).trans_lt secondMargin)⟩

/-- Combine the replacement bound with both strict fixed-stock margins. -/
theorem replace_family_preserves_strict_pair
    (g g' : E → E) (x y old incoming first second : E) (stock₁ stock₂ : ℝ)
    {ridge n B : ℝ} (hridge : 0 < ridge) (hn : 0 < n)
    (hx : g x = 0) (hy : g' y = 0)
    (hstrong : ridge * ‖x - y‖ ^ 2 ≤ ⟪g x - g y, x - y⟫)
    (hreplace : g y - g' y = (1 / n) • (old - incoming))
    (hOld : ‖old‖ ≤ B) (hIncoming : ‖incoming‖ ≤ B)
    (firstMargin : (2 * B / (ridge * n)) * max ‖first‖ ‖second‖ < signedMargin x first stock₁)
    (secondMargin : (2 * B / (ridge * n)) * max ‖first‖ ‖second‖ < signedMargin x second stock₂) :
    0 < signedMargin y first stock₁ ∧ 0 < signedMargin y second stock₂ := by
  exact strict_pair_of_uniform_radius x y first second stock₁ stock₂
    (replace_family_uniform_bound g g' x y old incoming hridge hn hx hy hstrong hreplace
      hOld hIncoming) firstMargin secondMargin

/-- A margin equal to the radius times the feature norm can move to zero. -/
theorem equality_threshold_can_tie :
    ‖(1 : ℝ) - 0‖ = 1 ∧
      signedMargin (1 : ℝ) 1 0 = 1 * ‖(1 : ℝ)‖ ∧
      signedMargin (0 : ℝ) 1 0 = 0 := by
  simp [signedMargin]

#print axioms family_gradient_norm
#print axioms distance_le_gradient_displacement
#print axioms replace_family_bound
#print axioms replace_family_uniform_bound
#print axioms approximate_replace_radius
#print axioms fixed_stock_margin_displacement
#print axioms positive_margin_of_strict_radius
#print axioms negative_margin_of_strict_radius
#print axioms strict_pair_of_uniform_radius
#print axioms replace_family_preserves_strict_pair
#print axioms equality_threshold_can_tie

end KAM.CovarianceRidgeStability
