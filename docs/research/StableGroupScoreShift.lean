import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
## A group score shift can change a hard shortlist

Adding the same real shift to every group key preserves within-label order.
A fixed strict top-k support survives exactly between the lower and upper
cross-label gaps imposed by its selected/unselected pairs. Equalities at a
boundary leave a tie and are outside the strict guarantee.

On a fixed normalization set, the same shift multiplies all group
exponentials by the same factor. This is a real-arithmetic statement about
exact scores. A routed implementation may change the normalization set.
-/

open scoped BigOperators

namespace KAM.StableGroupScoreShift

variable {I : Type*}

def shifted (score : I → ℝ) (label : I → Bool) (shift : ℝ) (i : I) : ℝ :=
  if label i = true then score i + shift else score i

/-- Exact comparison at a selected/unselected pair, including its direction. -/
theorem shifted_pair_iff (score : I → ℝ) (label : I → Bool) (shift : ℝ) (i j : I) :
    shifted score label shift j < shifted score label shift i ↔
      if label i = label j then score j < score i
      else if label i = true then score j - score i < shift
      else shift < score i - score j := by
  cases hi : label i <;> cases hj : label j <;> simp [shifted, hi, hj]
  all_goals constructor <;> intro h <;> linarith

section Finite

variable [DecidableEq I]

/-- Strict separation only requires distinct scores across the support boundary. -/
def StrictTopK (bank support : Finset I) (k : ℕ) (score : I → ℝ) : Prop :=
  support ⊆ bank ∧ support.card = k ∧
    ∀ i ∈ support, ∀ j ∈ bank \ support, score j < score i

/-- A strict top-k support survives exactly when every oriented cross-label gap permits the shift. -/
theorem strict_topk_iff (bank support : Finset I) (k : ℕ) (score : I → ℝ) (label : I → Bool)
    (shift : ℝ) (stock : StrictTopK bank support k score) :
    StrictTopK bank support k (shifted score label shift) ↔
      (∀ i ∈ support, ∀ j ∈ bank \ support,
        label i = true → label j = false → score j - score i < shift) ∧
      (∀ i ∈ support, ∀ j ∈ bank \ support,
        label i = false → label j = true → shift < score i - score j) := by
  obtain ⟨subset, count, before⟩ := stock
  constructor
  · rintro ⟨_, _, after⟩
    constructor
    · intro i hi j hj gi gj
      simpa [gi, gj] using (shifted_pair_iff score label shift i j).mp (after i hi j hj)
    · intro i hi j hj gi gj
      simpa [gi, gj] using (shifted_pair_iff score label shift i j).mp (after i hi j hj)
  · rintro ⟨lower, upper⟩
    refine ⟨subset, count, ?_⟩
    intro i hi j hj
    apply (shifted_pair_iff score label shift i j).mpr
    cases gi : label i <;> cases gj : label j
    · simpa [gi, gj] using before i hi j hj
    · simpa [gi, gj] using upper i hi j hj gi gj
    · simpa [gi, gj] using lower i hi j hj gi gj
    · simpa [gi, gj] using before i hi j hj

def groupKeys (keys : Finset I) (label : I → Bool) : Finset I :=
  keys.filter (fun i => label i = true)

noncomputable def expTotal (keys : Finset I) (score : I → ℝ) : ℝ :=
  ∑ i ∈ keys, Real.exp (score i)

noncomputable def massFraction (a b shift : ℝ) : ℝ :=
  Real.exp shift * a / (Real.exp shift * a + b)

noncomputable def shiftedGroupMass (keys : Finset I) (score : I → ℝ) (label : I → Bool)
    (shift : ℝ) : ℝ :=
  expTotal (groupKeys keys label) (shifted score label shift) / expTotal keys (shifted score label shift)

omit [DecidableEq I] in
private theorem exp_total_group (keys : Finset I) (score : I → ℝ) (label : I → Bool) (shift : ℝ) :
    expTotal (groupKeys keys label) (shifted score label shift) =
      Real.exp shift * expTotal (groupKeys keys label) score := by
  simp only [expTotal, Finset.mul_sum]
  refine Finset.sum_congr rfl (fun i hi => ?_)
  have own : label i = true := (Finset.mem_filter.mp hi).2
  rw [shifted, if_pos own, Real.exp_add, mul_comm]

private theorem exp_total_other (keys : Finset I) (score : I → ℝ) (label : I → Bool) (shift : ℝ) :
    expTotal (keys \ groupKeys keys label) (shifted score label shift) =
      expTotal (keys \ groupKeys keys label) score := by
  refine Finset.sum_congr rfl (fun i hi => ?_)
  obtain ⟨inKeys, outside⟩ := Finset.mem_sdiff.mp hi
  have notLabel : label i ≠ true := fun h => outside (Finset.mem_filter.mpr ⟨inKeys, h⟩)
  rw [shifted, if_neg notLabel]

/-- Fixed-set group probability after the uniform shift, expressed in the original group totals. -/
theorem fixed_group_mass (keys : Finset I) (score : I → ℝ) (label : I → Bool) (shift : ℝ) :
    shiftedGroupMass keys score label shift =
      massFraction (expTotal (groupKeys keys label) score) (expTotal (keys \ groupKeys keys label) score)
        shift := by
  have partition : expTotal keys (shifted score label shift) =
      expTotal (groupKeys keys label) (shifted score label shift) +
        expTotal (keys \ groupKeys keys label) (shifted score label shift) := by
    unfold expTotal
    rw [add_comm]
    exact (Finset.sum_sdiff (Finset.filter_subset _ _)).symm
  unfold shiftedGroupMass massFraction
  rw [partition, exp_total_group, exp_total_other]

/-- Positive group and complement totals give a strictly increasing mass as the score shift grows. -/
theorem mass_strictMono {a b : ℝ} (ha : 0 < a) (hb : 0 < b) : StrictMono (massFraction a b) := by
  intro x y hxy
  have hx := mul_pos (Real.exp_pos x) ha
  have hy := mul_pos (Real.exp_pos y) ha
  have step : Real.exp x * a < Real.exp y * a := mul_lt_mul_of_pos_right (Real.exp_lt_exp.mpr hxy) ha
  unfold massFraction
  apply (div_lt_div_iff₀ (add_pos hx hb) (add_pos hy hb)).mpr
  nlinarith [mul_pos (sub_pos.mpr step) hb]

omit [DecidableEq I] in
/-- Conditional probability within the shifted group is unchanged when its total is positive. -/
theorem group_conditional_unchanged (keys : Finset I) (score : I → ℝ) (label : I → Bool)
    (shift : ℝ) {i : I} (hi : i ∈ groupKeys keys label)
    (positive : 0 < expTotal (groupKeys keys label) score) :
    Real.exp (shifted score label shift i) / expTotal (groupKeys keys label) (shifted score label shift) =
      Real.exp (score i) / expTotal (groupKeys keys label) score := by
  have own : label i = true := (Finset.mem_filter.mp hi).2
  rw [exp_total_group, shifted, if_pos own, Real.exp_add]
  field_simp [positive.ne', (Real.exp_pos shift).ne']

/-- Conditional probability within the complement is unchanged. -/
theorem other_conditional_unchanged (keys : Finset I) (score : I → ℝ) (label : I → Bool)
    (shift : ℝ) {i : I} (hi : i ∈ keys \ groupKeys keys label) :
    Real.exp (shifted score label shift i) / expTotal (keys \ groupKeys keys label) (shifted score label shift) =
      Real.exp (score i) / expTotal (keys \ groupKeys keys label) score := by
  obtain ⟨inKeys, outside⟩ := Finset.mem_sdiff.mp hi
  have notLabel : label i ≠ true := fun h => outside (Finset.mem_filter.mpr ⟨inKeys, h⟩)
  rw [exp_total_other, shifted, if_neg notLabel]

end Finite

-- Three keys: (in, 2), (out, 1), (in, 0). The stock support keeps the first two.
def toySupport : Finset (Fin 3) := {0, 1}

def toyLabel (i : Fin 3) : Bool := decide (i ≠ 1)

def toyScore (i : Fin 3) : ℝ := if i = 0 then 2 else if i = 1 then 1 else 0

private theorem toy_stock : StrictTopK Finset.univ toySupport 2 toyScore := by
  refine ⟨Finset.subset_univ _, by decide, ?_⟩
  intro i hi j hj
  fin_cases i <;> fin_cases j <;> norm_num [toySupport, toyScore, Finset.mem_sdiff] at *

/-- The boundary at shift 1 is sharp. The unchanged strict top-two support survives exactly below it. -/
theorem toy_sharp_boundary (shift : ℝ) :
    StrictTopK Finset.univ toySupport 2 (shifted toyScore toyLabel shift) ↔ shift < 1 := by
  rw [strict_topk_iff Finset.univ toySupport 2 toyScore toyLabel shift toy_stock]
  constructor
  · intro h
    have bound := h.2 1 (by decide) 2 (by decide) (by decide) (by decide)
    simpa [toyScore, show (1 : Fin 3) ≠ 0 by decide, show (2 : Fin 3) ≠ 0 by decide,
      show (2 : Fin 3) ≠ 1 by decide] using bound
  · intro h
    constructor
    all_goals
      intro i hi j hj own other
      fin_cases i <;> fin_cases j <;> norm_num [toySupport, toyScore, toyLabel, Finset.mem_sdiff] at *
      all_goals exact h

private theorem toy_mass (shift : ℝ) :
    shiftedGroupMass toySupport toyScore toyLabel shift = massFraction (Real.exp 2) (Real.exp 1) shift := by
  rw [fixed_group_mass]
  have inGroup : groupKeys toySupport toyLabel = {0} := by decide
  have outside : toySupport \ groupKeys toySupport toyLabel = {1} := by decide
  rw [outside, inGroup]
  norm_num [expTotal, toyScore]

/-- The desired fixed-support mass is realized at shift 2, but exceeds every
mass reachable by reranking with the original strict support. -/
theorem toy_mass_exceeds_stable_range :
    shiftedGroupMass toySupport toyScore toyLabel 2 = massFraction (Real.exp 2) (Real.exp 1) 2 ∧
    ∀ shift, StrictTopK Finset.univ toySupport 2 (shifted toyScore toyLabel shift) →
      shiftedGroupMass toySupport toyScore toyLabel shift < massFraction (Real.exp 2) (Real.exp 1) 2 := by
  refine ⟨toy_mass 2, ?_⟩
  intro shift kept
  have bound := (toy_sharp_boundary shift).mp kept
  rw [toy_mass]
  exact mass_strictMono (Real.exp_pos 2) (Real.exp_pos 1) (by linarith : shift < 2)

/-- Reranking at shift 2 selects both group keys and drops the complement key. -/
theorem toy_shift_two_replaces_complement :
    StrictTopK Finset.univ ({0, 2} : Finset (Fin 3)) 2 (shifted toyScore toyLabel 2) := by
  refine ⟨Finset.subset_univ _, by decide, ?_⟩
  intro i hi j hj
  fin_cases i <;> fin_cases j <;> norm_num [toyScore, toyLabel, shifted, Finset.mem_sdiff] at *
  all_goals revert hi hj; decide

end KAM.StableGroupScoreShift
