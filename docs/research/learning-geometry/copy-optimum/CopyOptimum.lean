import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace CopyOptimum
noncomputable section

def score (r x : ℝ) := r * Real.log x + (1-r) * Real.log (1-x)
def vote (b m : ℝ) := b + m * (1-b)
def weight (r b : ℝ) := max 0 ((r-b)/(1-b))

theorem contact (r b : ℝ) (hb : b < 1) :
    vote b (weight r b) = max b r := by
  have hp : 0 < 1-b := by linarith
  unfold vote weight
  rcases le_total r b with h|h
  · rw [max_eq_left (div_nonpos_of_nonpos_of_nonneg (sub_nonpos.mpr h) hp.le), max_eq_left h]
    ring
  · rw [max_eq_right (div_nonneg (sub_nonneg.mpr h) hp.le), max_eq_right h,
      div_mul_cancel₀ _ hp.ne']
    ring

theorem tangent (r q x : ℝ) (hr : 0 ≤ r) (hr' : r ≤ 1)
    (hq : 0 < q) (hq' : q < 1) (hx : 0 < x) (hx' : x < 1) :
    score r x - score r q ≤ (r-q)*(x-q)/(q*(1-q)) := by
  have aq : 0 < 1-q := by linarith
  have ax : 0 < 1-x := by linarith
  have h := Real.log_le_sub_one_of_pos (div_pos hx hq)
  have g := Real.log_le_sub_one_of_pos (div_pos ax aq)
  rw [Real.log_div hx.ne' hq.ne'] at h
  rw [Real.log_div ax.ne' aq.ne'] at g
  have eq : (r-q)*(x-q)/(q*(1-q)) =
      r*(x/q-1)+(1-r)*((1-x)/(1-q)-1) := by
    field_simp
    ring
  rw [eq]
  unfold score
  linarith [mul_le_mul_of_nonneg_left h hr, mul_le_mul_of_nonneg_left g (sub_nonneg.mpr hr')]

theorem feasible (r b : ℝ) (hr : r ≤ 1) (hb : b < 1) :
    0 ≤ weight r b ∧ weight r b ≤ 1 := by
  unfold weight
  exact ⟨le_max_left _ _,max_le zero_le_one ((div_le_iff₀ (by linarith : 0 < 1-b)).mpr (by linarith))⟩

theorem optimal (r b m : ℝ) (hr : 0 ≤ r) (hr' : r < 1)
    (hb : 0 < b) (hb' : b < 1) (hm : 0 ≤ m) (hm' : m < 1) :
    score r (vote b m) ≤ score r (vote b (weight r b)) := by
  rw [contact r b hb']
  have a : 0 < 1-b := by linarith
  have h : b ≤ vote b m := le_add_of_nonneg_right (mul_nonneg hm a.le)
  have u : vote b m < 1 := by
    unfold vote
    linarith [mul_lt_mul_of_pos_right hm' a]
  have s := tangent r (max b r) (vote b m) hr hr'.le
    (lt_of_lt_of_le hb (le_max_left _ _)) (max_lt hb' hr') (lt_of_lt_of_le hb h) u
  rcases le_total r b with k|k
  · rw [max_eq_left k] at s ⊢
    exact sub_nonpos.mp (s.trans (div_nonpos_of_nonpos_of_nonneg
      (mul_nonpos_of_nonpos_of_nonneg (sub_nonpos.mpr k) (sub_nonneg.mpr h))
      (mul_nonneg hb.le a.le)))
  · rw [max_eq_right k] at s ⊢
    simpa only [sub_self, zero_mul, zero_div, sub_nonpos] using s
end
end CopyOptimum
#print axioms CopyOptimum.contact
#print axioms CopyOptimum.tangent
#print axioms CopyOptimum.feasible
#print axioms CopyOptimum.optimal
