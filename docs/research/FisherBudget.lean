import Mathlib.Algebra.Module.LinearMap.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith

namespace FisherBudget

variable {E : Type*} [AddCommGroup E] [Module ℝ E]

/-- With a positive semidefinite symmetric prediction metric, the
    metric-raised descent direction gives the best first-order
    improvement among directions using no more quadratic budget. -/
theorem raised_direction_optimal
    (b : E →ₗ[ℝ] E →ₗ[ℝ] ℝ) (g : E →ₗ[ℝ] ℝ) (u v : E)
    (symmetric : ∀ x y, b x y = b y x)
    (nonnegative : ∀ x, 0 ≤ b x x)
    (raises : ∀ x, g x = -b u x)
    (budget : b v v ≤ b u u) :
    g u ≤ g v := by
  have expanded := nonnegative (u - v)
  simp only [map_sub, LinearMap.sub_apply] at expanded
  rw [symmetric v u] at expanded
  rw [raises u, raises v]
  linarith

/-- Strict positivity makes that first-order optimum unique. -/
theorem raised_direction_unique
    (b : E →ₗ[ℝ] E →ₗ[ℝ] ℝ) (g : E →ₗ[ℝ] ℝ) (u v : E)
    (symmetric : ∀ x y, b x y = b y x)
    (positive : ∀ x, x ≠ 0 → 0 < b x x)
    (raises : ∀ x, g x = -b u x)
    (budget : b v v ≤ b u u)
    (tie : g u = g v) :
    u = v := by
  by_contra unequal
  have expanded := positive (u - v) (sub_ne_zero.mpr unequal)
  simp only [map_sub, LinearMap.sub_apply] at expanded
  rw [symmetric v u] at expanded
  rw [raises u, raises v] at tie
  linarith

end FisherBudget

#print axioms FisherBudget.raised_direction_optimal
#print axioms FisherBudget.raised_direction_unique
