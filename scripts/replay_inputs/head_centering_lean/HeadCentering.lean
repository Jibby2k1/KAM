import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
# Centering a linear output-head coordinate

All features, cotangents and the center are fixed at the state of interest.
The coordinate calculation applies to each row and column of a linear head.
-/

namespace KAM.HeadCentering

open scoped BigOperators
noncomputable section

variable {ι : Type*}

def contraction (s : Finset ι) (e h : ι → ℝ) : ℝ :=
  ∑ i ∈ s, e i * h i

def errorSum (s : Finset ι) (e : ι → ℝ) : ℝ :=
  ∑ i ∈ s, e i

def centered (s : Finset ι) (e h : ι → ℝ) (μ : ℝ) : ℝ :=
  contraction s e (fun i => h i - μ)

def common (s : Finset ι) (e : ι → ℝ) (μ : ℝ) : ℝ :=
  errorSum s e * μ

/-- Exact fixed-state common and centered decomposition, for any center. -/
theorem contraction_split (s : Finset ι) (e h : ι → ℝ) (μ : ℝ) :
    contraction s e h = common s e μ + centered s e h μ := by
  unfold contraction common centered errorSum
  simp only [contraction, mul_sub, Finset.sum_sub_distrib, Finset.sum_mul]
  ring

theorem centered_shift_invariant (s : Finset ι) (e h : ι → ℝ) (μ a : ℝ) :
    centered s e (fun i => h i + a) (μ + a) = centered s e h μ := by
  unfold centered contraction
  apply Finset.sum_congr rfl
  intro i _
  ring

theorem centered_equals_raw_iff (s : Finset ι) (e h : ι → ℝ) (μ : ℝ) :
    centered s e h μ = contraction s e h ↔ common s e μ = 0 := by
  rw [show contraction s e h = common s e μ + centered s e h μ from contraction_split s e h μ]
  constructor
  · intro q
    linarith
  · intro q
    rw [q,zero_add]

def rawHead (w b h : ℝ) : ℝ := w*h+b

def centeredHead (w c μ h : ℝ) : ℝ := w*(h-μ)+c

/-- With a free intercept, the coordinate change is a bijection. -/
def affineCoordinates (μ : ℝ) : ℝ × ℝ ≃ ℝ × ℝ where
  toFun p := (p.1, p.2 + p.1*μ)
  invFun p := (p.1, p.2 - p.1*μ)
  left_inv := by
    rintro ⟨w,b⟩
    change (w,b + w*μ - w*μ) = (w,b)
    simp
  right_inv := by
    rintro ⟨w,c⟩
    change (w,c - w*μ + w*μ) = (w,c)
    simp

theorem affine_coordinates_preserve_logits (w b μ h : ℝ) :
    centeredHead (affineCoordinates μ (w,b)).1 (affineCoordinates μ (w,b)).2 μ h =
      rawHead w b h := by
  change w*(h-μ)+(b+w*μ) = w*h+b
  ring

theorem tied_intercept_preserves_bias_free_logits (w μ h : ℝ) :
    centeredHead w (w*μ) μ h = rawHead w 0 h := by
  simpa [affineCoordinates] using affine_coordinates_preserve_logits w 0 μ h

/-- For the same physical perturbation, transform the intercept displacement too. -/
theorem gradient_pairing_in_affine_coordinates (s : Finset ι) (e h : ι → ℝ)
    (μ dw db : ℝ) :
    contraction s e h * dw + errorSum s e * db =
      centered s e h μ * dw + errorSum s e * (db + μ*dw) := by
  rw [contraction_split s e h μ,common]
  ring

theorem weighted_affine_head (s : Finset ι) (e h : ι → ℝ) (w c μ : ℝ) :
    contraction s e (fun i => centeredHead w c μ (h i)) =
      w * centered s e h μ + c * errorSum s e := by
  unfold centered centeredHead contraction errorSum
  rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro i _
  ring

/-- Actual partial derivative of the fixed-cotangent scalar linearization. -/
theorem fixed_intercept_centered_derivative (s : Finset ι) (e h : ι → ℝ) (c μ w : ℝ) :
    HasDerivAt (fun x => contraction s e (fun i => centeredHead x c μ (h i)))
      (centered s e h μ) w := by
  simp_rw [weighted_affine_head]
  simpa using (((hasDerivAt_id' w).mul_const (centered s e h μ)).add_const (c * errorSum s e))

/-- Following the bias-free tie recovers the full gradient, including the common term. -/
theorem tied_intercept_raw_derivative (s : Finset ι) (e h : ι → ℝ) (μ w : ℝ) :
    HasDerivAt (fun x => contraction s e (fun i => centeredHead x (x*μ) μ (h i)))
      (contraction s e h) w := by
  simp_rw [weighted_affine_head, contraction_split s e h μ, common]
  have a := (hasDerivAt_id' w).mul_const (centered s e h μ)
  have b := ((hasDerivAt_id' w).mul_const μ).mul_const (errorSum s e)
  simpa [mul_comm,add_comm] using a.add b

/-- Holding the intercept at the matched starting value changes the subsequent logits. -/
theorem fixed_intercept_bias_free_displacement (w d μ h : ℝ) :
    rawHead (w+d) 0 h - centeredHead (w+d) (w*μ) μ h = d*μ := by
  unfold rawHead centeredHead
  ring

theorem fixed_intercept_differs_iff (w d μ h : ℝ) :
    rawHead (w+d) 0 h ≠ centeredHead (w+d) (w*μ) μ h ↔ d*μ ≠ 0 := by
  rw [← sub_ne_zero, fixed_intercept_bias_free_displacement]

def twoFeatures (i : Fin 2) : ℝ := if i = 0 then 0 else 2

def lastError (i : Fin 2) : ℝ := if i = 0 then 0 else 1

def firstError (i : Fin 2) : ℝ := if i = 0 then 1 else 0

/-- Even at the empirical mean, the two components need not be orthogonal. -/
theorem true_mean_components_can_align :
    ((∑ i : Fin 2, twoFeatures i)/2 = 1) ∧
    (common Finset.univ lastError 1 * centered Finset.univ lastError twoFeatures 1 = 1) := by
  norm_num [centered,common,contraction,errorSum,lastError,twoFeatures,Fin.sum_univ_two]

/-- At the empirical mean, a centered-only direction can be nonzero while the
native derivative vanishes. -/
theorem centered_proxy_can_break_exact_cancellation :
    contraction Finset.univ firstError twoFeatures = 0 ∧
      common Finset.univ firstError 1 = 1 ∧ centered Finset.univ firstError twoFeatures 1 = -1 := by
  norm_num [centered,common,contraction,errorSum,firstError,twoFeatures,Fin.sum_univ_two]

end

end KAM.HeadCentering
