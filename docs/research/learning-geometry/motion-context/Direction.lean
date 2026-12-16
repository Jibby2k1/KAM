import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
open Real
namespace Direction

theorem tangent {n : ℕ} (p d : Fin n → ℝ) (hp : ∀ i, 0 ≤ p i)
    (one : ∑ i, p i = 1) (a : ℝ) :
    a * (∑ i, p i * d i) ≤ log (∑ i, p i * exp (a * d i)) := by
  let m := a * (∑ i, p i * d i)
  have low : 1 ≤ ∑ i, p i * exp (a * d i - m) := by
    calc
      1 = ∑ i, p i * (a * d i - m + 1) := by
        simp_rw [mul_add, mul_one, mul_sub, mul_left_comm (p _) a]
        rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum,
          ← Finset.sum_mul, one]
        dsimp [m]
        ring
      _ ≤ _ := Finset.sum_le_sum fun i _ =>
        mul_le_mul_of_nonneg_left (add_one_le_exp _) (hp i)
  simp_rw [exp_sub, ← mul_div_assoc] at low
  simp_rw [div_eq_mul_inv] at low
  rw [← Finset.sum_mul, ← div_eq_mul_inv, le_div_iff₀ (exp_pos m), one_mul] at low
  exact (le_log_iff_exp_le (lt_of_lt_of_le (exp_pos m) low)).2 low

theorem noGain {n : ℕ} (p d : Fin n → ℝ) (hp : ∀ i, 0 ≤ p i)
    (one : ∑ i, p i = 1) (a target : ℝ) (ha : 0 ≤ a)
    (bad : 0 ≤ (∑ i, p i * d i) - target) :
    0 ≤ log (∑ i, p i * exp (a * d i)) - a * target := by
  nlinarith [tangent p d hp one a]
theorem aggregate {k n : ℕ} (p d : Fin k → Fin n → ℝ) (w y : Fin k → ℝ)
    (hp : ∀ j i, 0 ≤ p j i) (one : ∀ j, ∑ i, p j i = 1) (hw : ∀ j, 0 ≤ w j)
    (a : ℝ) (ha : 0 ≤ a)
    (bad : 0 ≤ ∑ j, w j * ((∑ i, p j i * d j i) - y j)) :
    0 ≤ ∑ j, w j * (log (∑ i, p j i * exp (a * d j i)) - a * y j) := by
  have h := mul_nonneg ha bad
  rw [Finset.mul_sum] at h
  apply le_trans h
  apply Finset.sum_le_sum
  intro j _
  rw [mul_left_comm, mul_sub]
  exact mul_le_mul_of_nonneg_left (sub_le_sub (tangent (p j) (d j) (hp j) (one j) a) (le_refl _)) (hw j)
#print axioms tangent
#print axioms noGain
#print axioms aggregate
end Direction
