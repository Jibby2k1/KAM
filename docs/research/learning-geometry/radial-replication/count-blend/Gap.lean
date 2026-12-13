import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
namespace Gap
noncomputable section

theorem relative (a b : ℝ) (ha : 0 < a) (hb : 0 < b) :
    1 - ((a-b)/(a+b))^2 = (a*b) / ((a+b)/2)^2 := by
  field_simp
  ring

theorem identity (a b : ℝ) (ha : 0 < a) (hb : 0 < b) :
    2 * Real.log ((a+b)/2) - Real.log a - Real.log b =
    -Real.log (1 - ((a-b)/(a+b))^2) := by
  rw [relative a b ha hb, Real.log_div (show a*b ≠ 0 by positivity) (by positivity),
      Real.log_mul ha.ne' hb.ne', Real.log_pow]
  norm_num
  ring

theorem lower (a b : ℝ) (ha : 0 < a) (hb : 0 < b) :
    ((a-b)/(a+b))^2 ≤ 2 * Real.log ((a+b)/2) - Real.log a - Real.log b := by
  rw [identity a b ha hb]
  have h : 0 < 1 - ((a-b)/(a+b))^2 := by
    rw [relative a b ha hb]
    positivity
  linarith [Real.log_le_sub_one_of_pos h]

theorem beatsBoth (A B M : ℝ) :
    (M < A ∧ M < B) ↔ |A - B| < A+B-2*M := by
  rw [abs_lt]
  constructor <;> rintro ⟨h,k⟩ <;> constructor <;> linarith

variable {ι : Type} (s : Finset ι) (a b : ι → ℝ)
theorem criterion (ha : ∀ i ∈ s, 0 < a i) (hb : ∀ i ∈ s, 0 < b i) :
    let A := ∑ i ∈ s, -Real.log (a i)
    let B := ∑ i ∈ s, -Real.log (b i)
    let M := ∑ i ∈ s, -Real.log ((a i+b i)/2)
    (M < A ∧ M < B) ↔ |A-B| < ∑ i ∈ s, -Real.log (1-((a i-b i)/(a i+b i))^2) := by
  intro A B M
  rw [beatsBoth]
  have h : A+B-2*M = ∑ i ∈ s, -Real.log (1-((a i-b i)/(a i+b i))^2) := by
    unfold A B M
    rw [Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl
    intro i hi
    rw [← identity (a i) (b i) (ha i hi) (hb i hi)]
    ring
  rw [h]
#print axioms relative
#print axioms identity
#print axioms lower
#print axioms beatsBoth
#print axioms criterion
end
end Gap
