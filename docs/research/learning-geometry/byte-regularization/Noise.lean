import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Ring

namespace MarginalNoise
open Finset
variable {ι : Type} [Fintype ι]

-- Focus on one token coordinate. q is its conditional probability within
-- its byte. s is the probability of drawing that byte.
theorem mean (p q s : ℝ) :
    s*(p-q) + (1-s)*p = p-s*q := by ring

theorem variance (p q s : ℝ) :
    s*((p-q)-(p-s*q))^2 + (1-s)*(p-(p-s*q))^2 = s*(1-s)*q^2 := by ring

-- A fixed linear projection of a random update has an exact variance cost.
-- u indexes the projected gradients by byte, r the sampling law.
theorem quadratic (r u : ι → ℝ) (a η m : ℝ)
    (hr : ∑ i, r i = 1) (hm : ∑ i, r i * u i = m) :
    ∑ i, r i * (a-η*u i)^2 =
      (a-η*m)^2 + η^2 * ∑ i, r i * (u i-m)^2 := by
  calc
    _ = ∑ i, (r i*(a-η*m)^2 + η^2*(r i*(u i-m)^2) -
          (2*η*(a-η*m))*(r i*u i-r i*m)) := by
      apply sum_congr rfl
      intro i _
      ring
    _ = _ := by
      rw [sum_sub_distrib, sum_add_distrib, ← sum_mul, ← mul_sum, ← mul_sum,
          sum_sub_distrib, ← sum_mul, hr, hm]
      ring

theorem nonnegative (r u : ι → ℝ) (η m : ℝ) (h : ∀ i, 0 ≤ r i) :
    0 ≤ η^2 * ∑ i, r i * (u i - m)^2 :=
  mul_nonneg (sq_nonneg _) (sum_nonneg fun i _ => mul_nonneg (h i) (sq_nonneg _))
end MarginalNoise
#print axioms MarginalNoise.mean
#print axioms MarginalNoise.variance
#print axioms MarginalNoise.quadratic
#print axioms MarginalNoise.nonnegative
