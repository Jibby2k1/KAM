import Mathlib.Algebra.BigOperators.Field
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

open scoped BigOperators
open Finset

namespace VocabularyRidge

variable {V : Type*} [Fintype V]

/-- A positive ridge and an unregularized convex tangent bound give a
    quadratic tangent bound for the penalized objective. -/
theorem add_ridge_tangent (f : (V → ℝ) → ℝ) (x y g : V → ℝ) (lam : ℝ)
    (h : f x + ∑ i, g i * (y i - x i) ≤ f y) :
    (f x + lam / 2 * ∑ i, (x i)^2) + (∑ i, (g i + lam * x i) * (y i - x i))
       + lam / 2 * ∑ i, (y i - x i)^2 ≤ f y + lam / 2 * ∑ i, (y i)^2 := by
  have hquad : (lam / 2 * ∑ i, (x i)^2) +
        (∑ i, (g i + lam * x i) * (y i - x i)) + lam / 2 * ∑ i, (y i - x i)^2 =
        (∑ i, g i * (y i - x i)) + lam / 2 * ∑ i, (y i)^2 := by
    simp_rw [Finset.mul_sum, ← Finset.sum_add_distrib]
    exact sum_congr rfl fun i _ => by ring
  linarith only [h, hquad]

/-- A checked gradient residual certifies objective suboptimality given
    the global quadratic tangent bound. Every comparison point is allowed. -/
theorem residual_certificate (g d : V → ℝ) (fx fy lam : ℝ) (hlam : 0 < lam)
    (h : fx + ∑ i, (g i * d i + lam / 2 * (d i)^2) ≤ fy) :
    fx - fy ≤ (∑ i, (g i)^2) / (2 * lam) := by
  have hterm (i : V) : -((g i)^2 / (2 * lam)) ≤ g i * d i + lam / 2 * (d i)^2 := by
    have hid : (g i)^2 / (2 * lam) + (g i * d i + lam / 2 * (d i)^2) =
        lam / 2 * (d i + g i / lam)^2 := by
      field_simp [hlam.ne']
      ring
    have hn := mul_nonneg (by positivity : 0 ≤ lam / 2) (sq_nonneg (d i + g i / lam))
    linarith only [hid, hn]
  have hs := sum_le_sum fun i (_ : i ∈ (univ : Finset V)) => hterm i
  rw [sum_neg_distrib, ← sum_div] at hs
  linarith only [hs, h]

end VocabularyRidge

#print axioms VocabularyRidge.add_ridge_tangent
#print axioms VocabularyRidge.residual_certificate
