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

theorem pooled {n : ℕ} (w p : Fin n → ℝ) (hw : ∀ i, 0 ≤ w i)
    (hp : ∀ i, 0 < p i) (one : ∑ i, w i = 1) :
    ∑ i, w i * log (p i) ≤ log (∑ i, w i * p i) := by
  simpa only [one_mul, exp_log (hp _)] using tangent w (fun i => log (p i)) hw one 1

-- Two observed targets i and j with normalizers for their own histories.
theorem swap (ai aj bi bj normA normB biasI biasJ scale : ℝ) :
    (normA - (scale*aj+biasJ)) + (normB - (scale*bi+biasI)) -
    ((normA - (scale*ai+biasI)) + (normB - (scale*bj+biasJ))) =
    scale*((ai-aj)-(bi-bj)) := by ring
#print axioms tangent
#print axioms pooled
#print axioms swap
end Direction
