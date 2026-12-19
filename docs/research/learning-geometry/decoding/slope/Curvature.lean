import Calculus
import Quadratic

noncomputable section
namespace Broad
open Finset
variable {X F : Type} [Fintype X] [Fintype F]

theorem slope_zero_iff (w m : X → ℝ) (φ : X → F → ℝ)
    (hc : ∑ x, w x * m x = 0) (hw : mass w ≠ 0) :
    deriv (logScore w m φ) 0 = 0 ↔ ∀ f, moment (w * m) φ f = 0 := by
  rw [(log_slope w m φ hc hw).deriv, div_eq_zero_iff, or_iff_left (pow_ne_zero _ hw),
    mul_eq_zero, or_iff_right (by norm_num : (2 : ℝ) ≠ 0), energy_zero]

theorem slope_nonnegative (w m : X → ℝ) (φ : X → F → ℝ)
    (hc : ∑ x, w x * m x = 0) (hw : mass w ≠ 0) :
    0 ≤ deriv (logScore w m φ) 0 := by
  rw [(log_slope w m φ hc hw).deriv]
  exact div_nonneg (mul_nonneg (by norm_num) (sum_nonneg fun _ _ => sq_nonneg _)) (sq_nonneg _)

theorem log_curvature (w m : X → ℝ) (φ : X → F → ℝ)
    (hc : ∑ x, w x * m x = 0) (hw : mass w ≠ 0)
    (hm : ∀ f, moment (w * m) φ f = 0) :
    HasDerivAt (deriv (logScore w m φ)) (curvature (w * m) φ / mass w ^ 2) 0 := by
  have hz : mass (w * m) = 0 := hc
  have hn : kernelSum (w * m) φ 0 = 0 := by rw [kernel_zero, hz]; norm_num
  have hd : kernelSum w φ 0 ≠ 0 := by rw [kernel_zero]; exact pow_ne_zero _ hw
  have hs := (slope_at (w * m) φ 0).unique (numerator_slope w m φ hc)
  rw [(energy_zero _ _).mpr hm, mul_zero] at hs
  have he := normalized_second _ _ _ _ _ _ (slope_at (w * m) φ) (slope_at w φ)
    (second_at_zero (w * m) φ) (second_at_zero w φ) hn hs hd
  rw [distance_square (w * m) φ hz hm, kernel_zero] at he
  exact he

theorem curvature_zero (v : X → ℝ) (φ : X → F → ℝ) :
    curvature v φ = 0 ↔ ∀ f g, mixed v φ f g = 0 := by
  constructor
  · intro h
    unfold curvature at h
    have hn : 0 ≤ ∑ f, ∑ g, mixed v φ f g ^ 2 :=
      sum_nonneg fun _ _ => sum_nonneg fun _ _ => sq_nonneg _
    have hz : ∑ f, ∑ g, mixed v φ f g ^ 2 = 0 := by
      linarith [sq_nonneg (∑ f, mixed v φ f f)]
    rw [sum_eq_zero_iff_of_nonneg (fun _ _ => sum_nonneg fun _ _ => sq_nonneg _)] at hz
    intro f g
    have hr := hz f (mem_univ _)
    rw [sum_eq_zero_iff_of_nonneg (fun _ _ => sq_nonneg _)] at hr
    exact sq_eq_zero_iff.mp (hr g (mem_univ _))
  · intro h
    simp [curvature, h]

theorem second_zero_iff (w m : X → ℝ) (φ : X → F → ℝ)
    (hc : ∑ x, w x * m x = 0) (hw : mass w ≠ 0)
    (hm : ∀ f, moment (w * m) φ f = 0) :
    deriv (deriv (logScore w m φ)) 0 = 0 ↔ ∀ f g, mixed (w * m) φ f g = 0 := by
  rw [(log_curvature w m φ hc hw hm).deriv, div_eq_zero_iff,
    or_iff_left (pow_ne_zero _ hw), curvature_zero]

#print axioms slope_zero_iff
#print axioms slope_nonnegative
#print axioms log_curvature
#print axioms curvature_zero
#print axioms second_zero_iff

end Broad
