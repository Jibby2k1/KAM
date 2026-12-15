import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
namespace Crossing
noncomputable def gap (u v : ℝ) := (|u|+|v|)/2 - |(u+v)/2|
theorem straight (u v : ℝ) (h : (0 ≤ u ∧ 0 ≤ v) ∨ (u ≤ 0 ∧ v ≤ 0)) :
    gap u v = 0 := by
  unfold gap
  rcases h with ⟨a,b⟩ | ⟨a,b⟩
  · rw [abs_of_nonneg a,abs_of_nonneg b,abs_of_nonneg (by linarith : 0 ≤ (u+v)/2)]
    ring
  · rw [abs_of_nonpos a,abs_of_nonpos b,abs_of_nonpos (by linarith : (u+v)/2 ≤ 0)]
    ring
theorem forward (u v : ℝ) (a : u ≤ 0) (b : 0 ≤ v) :
    gap u v = min |u| |v| := by
  unfold gap
  rw [abs_of_nonpos a,abs_of_nonneg b]
  rcases le_total (-u) v with h | h
  · rw [min_eq_left h,abs_of_nonneg (by linarith : 0 ≤ (u+v)/2)]
    ring
  · rw [min_eq_right h,abs_of_nonpos (by linarith : (u+v)/2 ≤ 0)]
    ring
theorem reverse (u v : ℝ) (a : 0 ≤ u) (b : v ≤ 0) :
    gap u v = min |u| |v| := by
  have h := forward v u b a
  unfold gap at *
  rwa [add_comm |v| |u|,add_comm v u,min_comm] at h
theorem bounded (u v : ℝ) : 0 ≤ gap u v ∧ gap u v ≤ |v-u|/2 := by
  rcases le_total 0 u with a | a <;> rcases le_total 0 v with b | b
  · rw [straight u v (Or.inl ⟨a,b⟩)]
    constructor <;> linarith [abs_nonneg (v-u)]
  · rw [reverse u v a b,abs_of_nonneg a,abs_of_nonpos b,abs_of_nonpos (by linarith : v-u ≤ 0)]
    rcases le_total u (-v) with h | h
    · rw [min_eq_left h]; constructor <;> linarith
    · rw [min_eq_right h]; constructor <;> linarith
  · rw [forward u v a b,abs_of_nonpos a,abs_of_nonneg b,abs_of_nonneg (by linarith : 0 ≤ v-u)]
    rcases le_total (-u) v with h | h
    · rw [min_eq_left h]; constructor <;> linarith
    · rw [min_eq_right h]; constructor <;> linarith
  · rw [straight u v (Or.inr ⟨a,b⟩)]
    constructor <;> linarith [abs_nonneg (v-u)]
end Crossing
#print axioms Crossing.straight
#print axioms Crossing.forward
#print axioms Crossing.reverse
#print axioms Crossing.bounded
