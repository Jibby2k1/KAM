import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
namespace QuoteTilt
open Finset Real
noncomputable section
variable {I : Type*} [Fintype I]
def partition (p d : I → ℝ) : ℝ := ∑ i, p i * exp (d i)
def tilt (p d : I → ℝ) (i : I) : ℝ := p i * exp (d i) / partition p d

theorem normalized (p d : I → ℝ) (hz : 0 < partition p d) :
    ∑ i, tilt p d i = 1 := by
  unfold tilt
  simp_rw [div_eq_mul_inv]
  rw [← sum_mul, ← div_eq_mul_inv]
  exact div_self hz.ne'

theorem saving (p d : I → ℝ) (hz : 0 < partition p d)
    (i : I) (hp : 0 < p i) :
    log (tilt p d i) - log (p i) = d i - log (partition p d) := by
  unfold tilt
  rw [log_div (mul_pos hp (exp_pos _)).ne' hz.ne',
      log_mul hp.ne' (exp_pos _).ne', log_exp]
  ring

theorem expected (p d q : I → ℝ) (hp : ∀ i, 0 < p i)
    (hz : 0 < partition p d) (hq : ∑ i, q i = 1) :
    ∑ i, q i * (log (tilt p d i) - log (p i)) =
    (∑ i, q i * d i) - log (partition p d) := by
  simp_rw [fun i => saving p d hz i (hp i), mul_sub]
  rw [sum_sub_distrib, ← sum_mul, hq, one_mul]

theorem no_gain_on_self (p d : I → ℝ) (hp : ∀ i, 0 < p i)
    (hz : 0 < partition p d) (hs : ∑ i, p i = 1) :
    (∑ i, p i * d i) ≤ log (partition p d) := by
  have h : ∀ i, p i * (log (tilt p d i) - log (p i)) ≤ tilt p d i - p i := by
    intro i
    have ht : 0 < tilt p d i := div_pos (mul_pos (hp i) (exp_pos _)) hz
    have e := mul_le_mul_of_nonneg_left
      (log_le_sub_one_of_pos (div_pos ht (hp i))) (hp i).le
    rw [log_div ht.ne' (hp i).ne', mul_sub (p i) (tilt p d i / p i),
      mul_div_cancel₀ _ (hp i).ne', mul_one] at e
    exact e
  have bound := sum_le_sum (s := univ) (fun i _ => h i)
  rw [expected p d p hp hz hs, sum_sub_distrib, normalized p d hz, hs] at bound
  linarith

theorem necessary_shift (p d q : I → ℝ) (hp : ∀ i, 0 < p i)
    (hz : 0 < partition p d) (hs : ∑ i, p i = 1) (hq : ∑ i, q i = 1)
    (gain : 0 < ∑ i, q i * (log (tilt p d i) - log (p i))) :
    (∑ i, p i * d i) < ∑ i, q i * d i := by
  rw [expected p d q hp hz hq] at gain
  exact lt_of_le_of_lt (no_gain_on_self p d hp hz hs) (sub_pos.mp gain)
theorem transfer_balance (p d q : I → ℝ) (hp : ∀ i, 0 < p i)
    (hz : 0 < partition p d) (hs : ∑ i, p i = 1) (hq : ∑ i, q i = 1) :
    (∑ i, q i * (log (tilt p d i) - log (p i))) =
    (∑ i, (q i - p i) * d i) -
    (∑ i, p i * (log (p i) - log (tilt p d i))) := by
  have rev : (∑ i, p i * (log (p i) - log (tilt p d i))) =
      - (∑ i, p i * (log (tilt p d i) - log (p i))) := by
    rw [← sum_neg_distrib]
    exact sum_congr rfl (fun i _ => by ring)
  rw [rev, expected p d q hp hz hq, expected p d p hp hz hs]
  simp_rw [sub_mul]
  rw [sum_sub_distrib]
  ring
end
end QuoteTilt
#print axioms QuoteTilt.normalized
#print axioms QuoteTilt.saving
#print axioms QuoteTilt.expected
#print axioms QuoteTilt.no_gain_on_self
#print axioms QuoteTilt.necessary_shift
#print axioms QuoteTilt.transfer_balance
