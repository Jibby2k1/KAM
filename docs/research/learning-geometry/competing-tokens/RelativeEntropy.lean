import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.Ring
namespace RelativeEntropy
open Finset
variable {ι : Type} [Fintype ι]
noncomputable def term (a b : ℝ) : ℝ := a * Real.log (a / b)

theorem expand (x y p q : ℝ) (hx : 0 < x) (hy : 0 < y) (hp : 0 < p) (hq : 0 < q) :
    term (x*p) (y*q) = p * term x y + x * term p q := by
  unfold term
  rw [mul_div_mul_comm, Real.log_mul (div_pos hx hy).ne' (div_pos hp hq).ne']
  ring

theorem group (x y : ℝ) (p q : ι → ℝ) (hx : 0 < x) (hy : 0 < y)
    (hp : ∀ i, 0 < p i) (hq : ∀ i, 0 < q i) (mass : ∑ i, p i = 1) :
    (∑ i, term (x * p i) (y * q i)) = term x y + x * ∑ i, term (p i) (q i) := by
  simp_rw [expand x y _ _ hx hy (hp _) (hq _)]
  rw [sum_add_distrib, ← sum_mul, mass, one_mul, ← mul_sum]

theorem residual (s t : ℝ) (p q : ι → ℝ) (hs : s < 1) (ht : t < 1)
    (hp : ∀ i, 0 < p i) (hq : ∀ i, 0 < q i) (mass : ∑ i, p i = 1) :
    term s t + (∑ i, term ((1-s)*p i) ((1-t)*q i)) =
      (term s t + term (1-s) (1-t)) + (1-s) * ∑ i, term (p i) (q i) := by
  rw [group _ _ _ _ (sub_pos.mpr hs) (sub_pos.mpr ht) hp hq mass, add_assoc]
end RelativeEntropy
#print axioms RelativeEntropy.expand
#print axioms RelativeEntropy.group
#print axioms RelativeEntropy.residual
