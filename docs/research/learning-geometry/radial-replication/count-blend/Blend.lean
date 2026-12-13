import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

namespace Blend
noncomputable section

theorem saving (a b w : ℝ) (ha : 0 < a) (hb : 0 < b)
    (hw : 0 ≤ w) (hw' : w ≤ 1) :
    Real.log ((1-w)*a+w*b) - Real.log a = Real.log (1+w*(b/a-1)) := by
  have h : 0 < (1-w)*a+w*b := by
    rcases eq_or_lt_of_le hw with eq | pos
    · rw [← eq]; simpa using ha
    exact add_pos_of_nonneg_of_pos (mul_nonneg (sub_nonneg.mpr hw') ha.le) (mul_pos pos hb)
  rw [← Real.log_div h.ne' ha.ne']
  congr 1
  field_simp
  ring

theorem point (x : ℝ) (hx : -(1/2) ≤ x) :
    x - 2*x^2 ≤ Real.log (1+x) ∧ Real.log (1+x) ≤ x := by
  have hp : 0 < 1+x := by linarith
  have l := Real.log_le_sub_one_of_pos (inv_pos.mpr hp)
  rw [Real.log_inv] at l
  constructor
  · have h : 1-Real.log (1+x) ≤ (1+x)⁻¹ := by linarith
    have k := mul_le_mul_of_nonneg_right h hp.le
    rw [inv_mul_cancel₀ hp.ne'] at k
    apply le_of_mul_le_mul_left _ hp
    nlinarith [mul_nonneg (sq_nonneg x) (show 0 ≤ 1+2*x by linarith)]
  · linarith [Real.log_le_sub_one_of_pos hp]

variable {ι : Type} (s : Finset ι) (d : ι → ℝ)
theorem sandwich (w : ℝ) (hw : 0 ≤ w) (h : w ≤ 1/2) (hd : ∀ i ∈ s, -1 ≤ d i) :
    w*(∑ i ∈ s, d i) - 2*w^2*(∑ i ∈ s, d i^2) ≤ ∑ i ∈ s, Real.log (1+w*d i) ∧
    (∑ i ∈ s, Real.log (1+w*d i)) ≤ w*(∑ i ∈ s, d i) := by
  have b (i : ι) (hi : i ∈ s) := point (w*d i) (by nlinarith [mul_le_mul_of_nonneg_left (hd i hi) hw])
  simp only [Finset.mul_sum, ← Finset.sum_sub_distrib]
  constructor
  · apply Finset.sum_le_sum
    intro i hi
    nlinarith [(b i hi).1]
  · exact Finset.sum_le_sum fun i hi => (b i hi).2

theorem veto (w : ℝ) (hw : 0 ≤ w) (h : ∀ i ∈ s, 0 < 1+w*d i)
    (hd : ∑ i ∈ s, d i ≤ 0) : ∑ i ∈ s, Real.log (1+w*d i) ≤ 0 := by
  apply le_trans _ (mul_nonpos_of_nonneg_of_nonpos hw hd)
  rw [Finset.mul_sum]
  apply Finset.sum_le_sum
  intro i hi
  linarith [Real.log_le_sub_one_of_pos (h i hi)]

theorem criterion (hd : ∀ i ∈ s, -1 ≤ d i) :
    (0 < ∑ i ∈ s, d i) ↔
    ∃ w : ℝ, 0 < w ∧ w ≤ 1/2 ∧ 0 < ∑ i ∈ s, Real.log (1+w*d i) := by
  constructor
  · intro h
    let A := ∑ i ∈ s, d i
    let B := ∑ i ∈ s, d i^2
    have hb : 0 ≤ B := Finset.sum_nonneg fun i _ => sq_nonneg (d i)
    have ha : 0 < A := h
    have hp : 0 < 2*B+1 := by linarith
    let w := min (1/2 : ℝ) (A/(2*B+1))
    have hw : 0 < w := lt_min (by norm_num) (div_pos ha hp)
    have hl : w ≤ 1/2 := min_le_left _ _
    have hq : w * (2*B+1) ≤ A := (le_div_iff₀ hp).mp (min_le_right _ _)
    have hi : 0 < w*A-2*w^2*B := by
      nlinarith [mul_le_mul_of_nonneg_left hq hw.le, sq_pos_of_pos hw]
    exact ⟨w,hw,hl,lt_of_lt_of_le hi (sandwich s d w hw.le hl hd).1⟩
  · rintro ⟨w,hw,hl,h⟩
    exact pos_of_mul_pos_right (lt_of_lt_of_le h (sandwich s d w hw.le hl hd).2) hw.le

#print axioms criterion
#print axioms saving
#print axioms point
#print axioms sandwich
#print axioms veto
end
end Blend
