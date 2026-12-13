import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp

/-! Selecting one of three physical heads while fixing the suppression cost table. -/
namespace Selection
noncomputable section
abbrev Head := Fin 3
def mean (x : Head → ℝ) := (∑ i, x i)/3
def contrast (x : Head → ℝ) (i : Head) :=
  x i - (∑ j ∈ Finset.univ.erase i, x j)/2
def hit (i j : Head) : ℝ := if i = j then 1 else 0

theorem three_sum (x : Head → ℝ) : ∑ i, x i = x 0 + x 1 + x 2 := by
  rw [show (Finset.univ : Finset Head) = {0,1,2} by decide]
  simp
  ring

theorem centered (x : Head → ℝ) (i : Head) : contrast x i = 3/2 * (x i - mean x) := by
  have h := Finset.sum_erase_add Finset.univ x (Finset.mem_univ i)
  unfold contrast mean
  linarith

theorem random_score (x : Head → ℝ) : mean (contrast x) = 0 := by
  simp only [mean, centered, three_sum]
  ring

theorem random_hit (j : Head) : mean (fun i => hit i j) = 1/3 := by
  unfold mean hit
  rw [Finset.sum_ite_eq']
  simp

theorem affine (x : Head → ℝ) (i : Head) (a b : ℝ) :
    contrast (fun j => a*x j + b) i = a * contrast x i := by
  simp only [centered, mean, three_sum]
  ring

theorem rerank (x : Head → ℝ) (i j : Head) :
    contrast x i - contrast x j = 3/2 * (x i - x j) := by
  rw [centered, centered]
  ring

theorem range_bound {x : Head → ℝ} {l u : ℝ}
    (h : ∀ j, l ≤ x j ∧ x j ≤ u) (i : Head) : |contrast x i| ≤ u-l := by
  have lo := Finset.sum_le_sum (s := Finset.univ.erase i) (fun j _ => (h j).1)
  have hi := Finset.sum_le_sum (s := Finset.univ.erase i) (fun j _ => (h j).2)
  have card : (Finset.univ.erase i).card = 2 := by
    rw [Finset.card_erase_of_mem (Finset.mem_univ i)]
    simp [Head]
  simp only [Finset.sum_const, card, nsmul_eq_mul, Nat.cast_ofNat] at lo hi
  rw [contrast, abs_le]
  constructor <;> linarith [(h i).1, (h i).2]

theorem point_difference {x : Head → ℝ} {R : ℝ}
    (h : ∀ i j, |x i - x j| ≤ R) (i j : Head) :
    |contrast x i - contrast x j| ≤ 3/2 * R * (1-hit i j) := by
  by_cases e : i = j
  · simp [hit,e]
  rw [rerank, abs_mul, abs_of_pos (by norm_num : (0:ℝ)<3/2), hit, if_neg e, sub_zero, mul_one]
  exact mul_le_mul_of_nonneg_left (h i j) (by norm_num)

theorem independent_hit (p q : Head → ℝ) :
    (∑ i, ∑ j, p i * q j * hit i j) = ∑ i, p i * q i := by
  apply Finset.sum_congr rfl
  intro i _
  simp [hit, mul_ite]

theorem sharp_range :
    let x : Head → ℝ := fun i => if i = 0 then 1 else 0
    contrast x 0 = 1 ∧ contrast x 0 - contrast x 1 = 3/2 := by
  have e : (2:Head) ≠ 0 := by decide
  norm_num [centered, mean, three_sum, e]

section Paired
variable {I : Type*} [Fintype I]
def accuracy (w : I → ℝ) (a b : I → Head) := ∑ i, w i * hit (a i) (b i)
def score (w : I → ℝ) (x : I → Head → ℝ) (a : I → Head) :=
  ∑ i, w i * contrast (x i) (a i)
def mismatch (w : I → ℝ) (a b : I → Head) := ∑ i, w i * (1-hit (a i) (b i))
def costGap (w : I → ℝ) (x : I → Head → ℝ) (a b : I → Head) :=
  ∑ i, w i * (x i (a i) - x i (b i))

theorem complement (w : I → ℝ) (a b : I → Head) (hw : ∑ i, w i = 1) :
    mismatch w a b = 1 - accuracy w a b := by
  simp only [mismatch, mul_sub, mul_one, Finset.sum_sub_distrib, hw, accuracy]

theorem paired_difference (w : I → ℝ) (x : I → Head → ℝ) (a b : I → Head) :
    score w x a - score w x b = 3/2 * costGap w x a b := by
  rw [score, score, ← Finset.sum_sub_distrib, costGap, Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro i _
  rw [← mul_sub, rerank]
  ring

theorem bounded_gap (w : I → ℝ) (x : I → Head → ℝ) (a b : I → Head)
    (hw : ∀ i, 0 ≤ w i) {R : ℝ} (h : ∀ i j k, |x i j - x i k| ≤ R) :
    |score w x a - score w x b| ≤ 3/2 * R * mismatch w a b := by
  rw [score, score, ← Finset.sum_sub_distrib, mismatch, Finset.mul_sum]
  refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum ?_)
  intro i _
  rw [← mul_sub, abs_mul, abs_of_nonneg (hw i)]
  refine (mul_le_mul_of_nonneg_left (point_difference (h i) (a i) (b i)) (hw i)).trans ?_
  exact le_of_eq (by ring)

def conditionalGap (w : I → ℝ) (x : I → Head → ℝ) (a b : I → Head) :=
  costGap w x a b / mismatch w a b

theorem zero_mismatch (w : I → ℝ) (x : I → Head → ℝ) (a b : I → Head)
    (hw : ∀ i, 0 ≤ w i) (h : mismatch w a b = 0) :
    costGap w x a b = 0 := by
  have hn (i : I) : 0 ≤ w i * (1-hit (a i) (b i)) := by
    apply mul_nonneg (hw i)
    unfold hit
    split <;> norm_num
  have each := (Finset.sum_eq_zero_iff_of_nonneg (fun i _ => hn i)).mp h
  apply Finset.sum_eq_zero
  intro i hi
  by_cases e : a i = b i
  · simp [e]
  have wi : w i = 0 := by simpa [hit, e] using each i hi
  rw [wi, zero_mul]

theorem factorization (w : I → ℝ) (x : I → Head → ℝ) (a b : I → Head)
    (hw : ∀ i, 0 ≤ w i) (norm : ∑ i, w i = 1) :
    score w x a - score w x b =
      3/2 * ((1 - accuracy w a b) * conditionalGap w x a b) := by
  rw [paired_difference, ← complement w a b norm, conditionalGap]
  by_cases e : mismatch w a b = 0
  · rw [zero_mismatch w x a b hw e, e, zero_mul]
  · rw [mul_div_cancel₀ _ e]

theorem relative_to_final (w : I → ℝ) (x : I → Head → ℝ) (early initial last : I → Head)
    (hw : ∀ i, 0 ≤ w i) (norm : ∑ i, w i = 1) :
    score w x early - score w x initial =
      3/2 * ((1-accuracy w early last)*conditionalGap w x early last
          - (1-accuracy w initial last)*conditionalGap w x initial last) := by
  linarith only [factorization w x early last hw norm, factorization w x initial last hw norm]

end Paired

section Example
/-- Three equal-weight fits. Costs in millinats per target. -/
def uniform (_ : Head) : ℝ := 1/3
def table (_ : Head) (j : Head) : ℝ := if j = 0 then 10 else if j = 1 then 9 else 0
def finalChoice (_ : Head) : Head := 0
def atStart (i : Head) : Head := if i = 2 then 2 else 0
def atEarly (i : Head) : Head := if i = 0 then 0 else 1

theorem example_reversal :
    accuracy uniform atStart finalChoice = 2/3 ∧
    accuracy uniform atEarly finalChoice = 1/3 ∧
    score uniform table atStart = 1/2 ∧
    score uniform table atEarly = 9/2 ∧
    score uniform table atEarly - score uniform table atStart = 4 ∧
    conditionalGap uniform table atStart finalChoice = -10 ∧
    conditionalGap uniform table atEarly finalChoice = -1 := by
  have e02 : (0 : Head) ≠ 2 := by decide
  have e12 : (1 : Head) ≠ 2 := by decide
  have e20 : (2 : Head) ≠ 0 := by decide
  have e21 : (2 : Head) ≠ 1 := by decide
  norm_num [accuracy, score, conditionalGap, costGap, mismatch, centered, hit, mean, three_sum,
    finalChoice, atStart, atEarly, table, uniform, e02, e12, e20, e21]

end Example

end
end Selection
#print axioms Selection.three_sum
#print axioms Selection.centered
#print axioms Selection.random_score
#print axioms Selection.random_hit
#print axioms Selection.affine
#print axioms Selection.rerank
#print axioms Selection.range_bound
#print axioms Selection.point_difference
#print axioms Selection.independent_hit
#print axioms Selection.sharp_range
#print axioms Selection.complement
#print axioms Selection.paired_difference
#print axioms Selection.bounded_gap
#print axioms Selection.zero_mismatch
#print axioms Selection.factorization
#print axioms Selection.relative_to_final
#print axioms Selection.example_reversal
