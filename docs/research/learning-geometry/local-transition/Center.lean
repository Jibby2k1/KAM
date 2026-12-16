import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Work in one latest-symbol group, in a single score coordinate or pairwise
log odds. A constant normalization over output classes cancels in log odds. -/
noncomputable section
namespace ConditionalCenter
variable {n : ℕ}
abbrev V (n : ℕ) := Fin n → ℝ
def avg (w z : V n) := ∑ i, w i * z i
def replace (w z : V n) (b t : ℝ) (x : ℝ) := b + t * (x - avg w z)
def risk (w z : V n) (a : ℝ) := ∑ i, w i * (z i - a)^2

theorem avg_affine (w z : V n) (hw : ∑ i, w i = 1) (a t : ℝ) :
    avg w (fun i => a + t * z i) = a + t * avg w z := by
  unfold avg
  simp_rw [mul_add, mul_left_comm (w _) t]
  rw [Finset.sum_add_distrib, ← Finset.sum_mul, hw, one_mul, ← Finset.mul_sum]

theorem shift_invariance (w z : V n) (hw : ∑ i, w i = 1) (b t x c : ℝ) :
    replace w (fun i => c + z i) b t (c + x) = replace w z b t x := by
  have h := avg_affine w z hw c 1
  simp only [one_mul] at h
  unfold replace
  rw [h]
  ring

theorem mean_log_odds (w z : V n) (hw : ∑ i, w i = 1) (b t : ℝ) :
    avg w (fun i => replace w z b t (z i)) = b := by
  have h : (fun i => replace w z b t (z i)) =
      (fun i => (b - t * avg w z) + t * z i) := by
    funext i
    unfold replace
    ring
  rw [h, avg_affine w z hw]
  ring

theorem preserves_contrast (w z : V n) (b t x y : ℝ) :
    replace w z b t x - replace w z b t y = t * (x-y) := by
  unfold replace
  ring

theorem offset_unique (w z : V n) (hw : ∑ i, w i = 1) (a b t : ℝ)
    (h : avg w (fun i => a + t * z i) = b) (x : ℝ) :
    a + t * x = replace w z b t x := by
  rw [avg_affine w z hw] at h
  unfold replace
  rw [← h]
  ring

theorem risk_split (w z : V n) (hw : ∑ i, w i = 1) (a : ℝ) :
    risk w z a = risk w z (avg w z) + (avg w z - a)^2 := by
  have zero : (∑ i, w i * (z i - avg w z)) = 0 := by
    change avg w (fun i => z i - avg w z) = 0
    have h := avg_affine w z hw (-(avg w z)) 1
    simp only [one_mul, neg_add_cancel, neg_add_eq_sub] at h
    exact h
  unfold risk
  have aux (i : Fin n) :
      w i * (z i - a)^2 = w i * (z i - avg w z)^2 +
        (w i * (z i - avg w z)) * (2 * (avg w z - a)) + w i * (avg w z - a)^2 := by ring
  simp_rw [aux, Finset.sum_add_distrib]
  rw [← Finset.sum_mul, zero, zero_mul, add_zero, ← Finset.sum_mul, hw, one_mul]

theorem minimum_risk (w z : V n) (hw : ∑ i, w i = 1) (a : ℝ) :
    risk w z (avg w z) ≤ risk w z a := by
  rw [risk_split w z hw a]
  exact le_add_of_nonneg_right (sq_nonneg _)

#print axioms avg_affine
#print axioms shift_invariance
#print axioms mean_log_odds
#print axioms preserves_contrast
#print axioms offset_unique
#print axioms risk_split
#print axioms minimum_risk
end ConditionalCenter
