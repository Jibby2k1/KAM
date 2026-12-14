import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
open Finset Real
namespace EditCredit
noncomputable section
variable {ι κ : Type*} [Fintype ι] [Nonempty ι]
def Z (z : ι → ℝ) := ∑ i, exp (z i)
def prob (z : ι → ℝ) (i : ι) := exp (z i) / Z z
def KL (z w : ι → ℝ) := ∑ i, prob z i * log (prob z i / prob w i)
def avgShift (z w : ι → ℝ) := ∑ i, prob z i * (w i - z i)
def align (z w : ι → ℝ) (y : ι) := (w y - z y) - avgShift z w
def saving (z w : ι → ℝ) (y : ι) := log (prob w y) - log (prob z y)

theorem zPos (z : ι → ℝ) : 0 < Z z :=
  sum_pos (fun i _ => exp_pos (z i)) univ_nonempty

theorem pPos (z : ι → ℝ) (i : ι) : 0 < prob z i :=
  div_pos (exp_pos _) (zPos _)

theorem pSum (z : ι → ℝ) : ∑ i, prob z i = 1 := by
  unfold prob
  simp_rw [div_eq_mul_inv]
  rw [← sum_mul, ← div_eq_mul_inv]
  exact div_self (zPos _).ne'

theorem logP (z : ι → ℝ) (i : ι) : log (prob z i) = z i - log (Z z) := by
  rw [prob, log_div (exp_pos _).ne' (zPos _).ne', log_exp]

theorem klNonneg (z w : ι → ℝ) : 0 ≤ KL z w := by
  have h : ∀ i, prob z i - prob w i ≤ prob z i * log (prob z i / prob w i) := by
    intro i
    have g := mul_le_mul_of_nonneg_left
      (log_le_sub_one_of_pos (div_pos (pPos w i) (pPos z i))) (pPos z i).le
    rw [mul_sub, mul_div_cancel₀ _ (pPos z i).ne',
      log_div (pPos w i).ne' (pPos z i).ne'] at g
    rw [log_div (pPos z i).ne' (pPos w i).ne']
    linarith
  have a := sum_le_sum (s := univ) (fun i _ => h i)
  rw [sum_sub_distrib, pSum, pSum, sub_self] at a
  exact a

theorem klCost (z w : ι → ℝ) : KL z w = log (Z w) - log (Z z) - avgShift z w := by
  calc
    KL z w = ∑ i, prob z i * (log (Z w) - log (Z z)) - ∑ i, prob z i * (w i - z i) := by
      rw [← sum_sub_distrib]
      apply sum_congr rfl
      intro i _
      rw [log_div (pPos z i).ne' (pPos w i).ne', logP, logP]
      ring
    _ = _ := by rw [← sum_mul, pSum, one_mul]; rfl

theorem credit (z w : ι → ℝ) (y : ι) : saving z w y = align z w y - KL z w := by
  rw [saving, logP, logP, align, klCost]
  ring

theorem necessary (z w : ι → ℝ) (y : ι) (h : 0 < saving z w y) :
    0 < align z w y := by
  rw [credit] at h
  linarith [klNonneg z w]

variable [Fintype κ]
theorem averageGap (w : κ → ι → ℝ) (a : κ → ℝ) (ha : ∑ k, a k = 1)
    (m : ι → ℝ) (hm : ∀ i, ∑ k, a k * w k i = m i) (y : ι) :
    log (prob m y) - ∑ k, a k * log (prob (w k) y) = ∑ k, a k * KL m (w k) := by
  have h (i : ι) : ∑ k, a k * (w k i - m i) = 0 := by
    simp_rw [mul_sub]
    rw [sum_sub_distrib, hm, ← sum_mul, ha, one_mul, sub_self]
  have hs : ∑ k, a k * avgShift m (w k) = 0 := by
    unfold avgShift
    simp_rw [mul_sum]
    rw [sum_comm]
    apply sum_eq_zero
    intro i _
    simp_rw [mul_left_comm (a _) (prob m i)]
    rw [← mul_sum, h, mul_zero]
  have hc (k : κ) : a k * KL m (w k) =
      a k * log (prob m y) - a k * log (prob (w k) y) +
      a k * (w k y - m y) - a k * avgShift m (w k) := by
    have b := credit m (w k) y
    unfold saving align at b
    rw [show KL m (w k) = w k y - m y - avgShift m (w k) -
        (log (prob (w k) y) - log (prob m y)) by linarith]
    ring
  simp_rw [hc]
  rw [sum_sub_distrib, sum_add_distrib, sum_sub_distrib, hs, h, ← sum_mul, ha, one_mul,
    add_zero, sub_zero]

theorem averageBound (w : κ → ι → ℝ) (a : κ → ℝ) (ha : ∑ k, a k = 1)
    (hn : ∀ k, 0 ≤ a k) (m : ι → ℝ) (hm : ∀ i, ∑ k, a k * w k i = m i) (y : ι) :
    ∑ k, a k * log (prob (w k) y) ≤ log (prob m y) := by
  apply sub_nonneg.mp
  rw [averageGap w a ha m hm y]
  exact sum_nonneg (fun k _ => mul_nonneg (hn k) (klNonneg m (w k)))

end
end EditCredit
#print axioms EditCredit.zPos
#print axioms EditCredit.pPos
#print axioms EditCredit.pSum
#print axioms EditCredit.logP
#print axioms EditCredit.klNonneg
#print axioms EditCredit.klCost
#print axioms EditCredit.credit
#print axioms EditCredit.necessary
#print axioms EditCredit.averageGap
#print axioms EditCredit.averageBound
