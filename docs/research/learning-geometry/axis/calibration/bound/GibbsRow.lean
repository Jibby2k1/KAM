import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

open Real Finset
noncomputable section
namespace Coupled
variable {V : Type*} [Fintype V]

def normalizer (x : V → ℝ) := ∑ v, exp (x v)
def soft (x : V → ℝ) (v : V) := exp (x v) / normalizer x
def weighted (r x : V → ℝ) := ∑ v, r v * x v
def entropy (r : V → ℝ) := ∑ v, -(r v * log (r v))
def kl (r q : V → ℝ) := ∑ v, r v * log (r v / q v)
def slack (a b : ℝ) := a * log (a / b) - a + b

theorem slack_diag {a : ℝ} (ha : 0 < a) : slack a a = 0 := by
  rw [slack, div_self ha.ne', log_one, mul_zero, zero_sub, neg_add_cancel]

theorem slack_strict {a b : ℝ} (ha : 0 ≤ a) (hb : 0 < b) (hn : a ≠ b) :
    0 < slack a b := by
  rcases ha.eq_or_lt with h | h
  · subst a
    simpa only [slack, zero_mul, sub_zero, zero_add] using hb
  · have hr : b / a ≠ 1 := fun he => hn ((div_eq_one_iff_eq h.ne').mp he).symm
    have he : slack a b = a * (b / a - 1 - log (b / a)) := by
      rw [slack, log_div h.ne' hb.ne', log_div hb.ne' h.ne']
      field_simp
      ring
    rw [he]
    exact mul_pos h (sub_pos.mpr (log_lt_sub_one_of_pos (div_pos hb h) hr))

theorem slack_nonneg {a b : ℝ} (ha : 0 ≤ a) (hb : 0 < b) : 0 ≤ slack a b := by
  by_cases h : a = b
  · subst a
    exact (slack_diag hb).symm.le
  · exact (slack_strict ha hb h).le

theorem weighted_log_ratio (a : ℝ) {b : ℝ} (hb : 0 < b) :
    a * log (a / b) = a * log a - a * log b := by
  by_cases h : a = 0
  · simp [h]
  · rw [log_div h hb.ne', mul_sub]

theorem kl_slack {r q : V → ℝ} (hr : ∑ v, r v = 1) (hq : ∑ v, q v = 1) :
    kl r q = ∑ v, slack (r v) (q v) := by
  simp only [kl, slack, sum_add_distrib, sum_sub_distrib, hr, hq]
  ring

variable [Nonempty V]

theorem normalizer_pos (x : V → ℝ) : 0 < normalizer x :=
  sum_pos (fun _ _ => exp_pos _) univ_nonempty

theorem soft_pos (x : V → ℝ) (v : V) : 0 < soft x v :=
  div_pos (exp_pos _) (normalizer_pos x)

theorem soft_sum (x : V → ℝ) : ∑ v, soft x v = 1 := by
  simp only [soft, div_eq_mul_inv, ← sum_mul]
  exact mul_inv_cancel₀ (normalizer_pos x).ne'

theorem soft_log (x : V → ℝ) (v : V) :
    log (soft x v) = x v - log (normalizer x) := by
  rw [soft, log_div (exp_pos _).ne' (normalizer_pos _).ne', log_exp]

theorem kl_nonneg {r : V → ℝ} (hr : ∀ v, 0 ≤ r v) (hs : ∑ v, r v = 1)
    (x : V → ℝ) : 0 ≤ kl r (soft x) := by
  rw [kl_slack hs (soft_sum x)]
  exact sum_nonneg (fun v _ => slack_nonneg (hr v) (soft_pos x v))

theorem kl_zero {r : V → ℝ} (hr : ∀ v, 0 ≤ r v) (hs : ∑ v, r v = 1)
    (x : V → ℝ) : kl r (soft x) = 0 ↔ r = soft x := by
  rw [kl_slack hs (soft_sum x),
    sum_eq_zero_iff_of_nonneg (fun v _ => slack_nonneg (hr v) (soft_pos x v))]
  constructor
  · intro he
    funext v
    by_contra hn
    exact (slack_strict (hr v) (soft_pos x v) hn).ne' (he v (mem_univ v))
  · rintro rfl v _
    exact slack_diag (soft_pos x v)

theorem row_identity {r : V → ℝ} (hs : ∑ v, r v = 1) (x : V → ℝ) :
    log (normalizer x) = entropy r + weighted r x + kl r (soft x) := by
  simp only [kl, weighted_log_ratio _ (soft_pos _ _), soft_log, mul_sub, sum_sub_distrib,
    ← Finset.sum_mul, hs, one_mul, entropy, sum_neg_distrib, weighted]
  ring

end Coupled
#print axioms Coupled.slack_diag
#print axioms Coupled.slack_strict
#print axioms Coupled.slack_nonneg
#print axioms Coupled.weighted_log_ratio
#print axioms Coupled.kl_slack
#print axioms Coupled.normalizer_pos
#print axioms Coupled.soft_pos
#print axioms Coupled.soft_sum
#print axioms Coupled.soft_log
#print axioms Coupled.kl_nonneg
#print axioms Coupled.kl_zero
#print axioms Coupled.row_identity
