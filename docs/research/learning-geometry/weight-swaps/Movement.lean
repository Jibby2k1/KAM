import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
namespace Movement
open Real
variable {V : Type} [Fintype V]

-- d is the logit displacement and c is the log normalizer displacement.
theorem decompose (p q d : V → ℝ) (c : ℝ) (y : V)
    (hp : ∑ i, p i = 1)
    (h : ∀ i, log (p i) - log (q i) = c - d i) :
    log (p y) - log (q y) =
      ∑ i, p i * (log (p i) - log (q i)) + ((∑ i, p i * d i) - d y) := by
  simp_rw [h, mul_sub]
  rw [Finset.sum_sub_distrib, ← Finset.sum_mul, hp]
  ring

theorem centered (p d : V → ℝ) (hp : ∑ i, p i = 1) :
    ∑ y, p y * ((∑ i, p i * d i) - d y) = 0 := by
  simp_rw [mul_sub]
  rw [Finset.sum_sub_distrib, ← Finset.sum_mul, hp]
  ring

theorem shifted (p d : V → ℝ) (b : ℝ) (y : V) (hp : ∑ i, p i = 1) :
    (∑ i, p i * (d i + b)) - (d y + b) = (∑ i, p i * d i) - d y := by
  simp_rw [mul_add]
  rw [Finset.sum_add_distrib, ← Finset.sum_mul, hp]
  ring

-- Measured on the same distribution, two exact distance matches cancel.
theorem matched (k r s : ℝ) : (k+r)-(k+s) = r-s := by ring
end Movement
#print axioms Movement.decompose
#print axioms Movement.centered
#print axioms Movement.shifted
#print axioms Movement.matched
