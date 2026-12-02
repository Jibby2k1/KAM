import ChoiceRotation
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Data.Finset.Card
import Mathlib.Data.Fintype.Perm
import Mathlib.Data.Fintype.Prod
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-! Exact balanced S3 layouts and multiclass parity-residual certificates. -/

namespace KAM.CyclicChoicePooling

open scoped BigOperators

abbrev Slot := Fin 3
abbrev View := Bool × Slot

/-- The false parity is 012,120,201 and the true parity is 021,102,210.
Each layout maps displayed slot to original candidate. -/
def layout (v : View) (displayed : Slot) : Slot :=
  if v.1 then v.2 - displayed else v.2 + displayed

/-- Inverse map from original candidate to displayed slot. -/
def slotOf (v : View) (candidate : Slot) : Slot :=
  if v.1 then v.2 - candidate else candidate - v.2

theorem registered_layouts_exact :
    (layout (false, 0) 0, layout (false, 0) 1, layout (false, 0) 2) = (0, 1, 2) ∧
    (layout (false, 1) 0, layout (false, 1) 1, layout (false, 1) 2) = (1, 2, 0) ∧
    (layout (false, 2) 0, layout (false, 2) 1, layout (false, 2) 2) = (2, 0, 1) ∧
    (layout (true, 0) 0, layout (true, 0) 1, layout (true, 0) 2) = (0, 2, 1) ∧
    (layout (true, 1) 0, layout (true, 1) 1, layout (true, 1) 2) = (1, 0, 2) ∧
    (layout (true, 2) 0, layout (true, 2) 1, layout (true, 2) 2) = (2, 1, 0) := by decide

theorem layout_slot_inverse : ∀ v : View, ∀ candidate : Slot, layout v (slotOf v candidate) = candidate := by
  decide

theorem slot_layout_inverse : ∀ v : View, ∀ displayed : Slot, slotOf v (layout v displayed) = displayed := by
  decide

def layoutPermutation (v : View) : Equiv.Perm Slot :=
  ⟨layout v, slotOf v, slot_layout_inverse v, layout_slot_inverse v⟩

/-- The six locked layout indexes give exactly all three-choice permutations. -/
theorem registered_layouts_exhaust_S3 : Function.Bijective layoutPermutation := by
  have distinguish : ∀ u v : View, layout u 0 = layout v 0 → layout u 1 = layout v 1 → u = v := by
    decide
  apply (Fintype.bijective_iff_injective_and_card _).mpr
  constructor
  · intro u v equal
    exact distinguish u v (congrArg (fun p : Equiv.Perm Slot => p 0) equal)
      (congrArg (fun p : Equiv.Perm Slot => p 1) equal)
  · norm_num [Fintype.card_prod, Fintype.card_perm]
    decide

theorem cyclic_once_per_slot :
    ∀ parity : Bool, ∀ candidate displayed : Slot,
      ((Finset.univ : Finset Slot).filter
        (fun cycle => slotOf (parity, cycle) candidate = displayed)).card = 1 := by
  decide

/-- Any three layouts giving distinct slot appearances for each candidate
have the same parity. The all-distinct slots premise also excludes repeats. -/
theorem balanced_triple_has_one_parity :
    ∀ a b c : View, (∀ w : Slot, slotOf a w ≠ slotOf b w ∧ slotOf a w ≠ slotOf c w ∧
      slotOf b w ≠ slotOf c w) → a.1 = b.1 ∧ b.1 = c.1 := by
  decide

def exposure {ι : Type*} (orders : Finset ι) (position : ι → Slot) (displayed : Slot) : ℕ :=
  (orders.filter (fun order => position order = displayed)).card

/-- Positive equal-weight exposure requires a positive multiple of three
views, even with distinct presentation labels for physically repeated layouts. -/
theorem balanced_count_multiple_and_min {ι : Type*} (orders : Finset ι)
    (position : ι → Slot) (someView : orders.Nonempty) (count : ℕ)
    (equalExposure : ∀ displayed : Slot, exposure orders position displayed = count) :
    orders.card = 3 * count ∧ 3 ≤ orders.card := by
  have partition : orders.card = ∑ displayed : Slot, exposure orders position displayed := by
    apply Finset.card_eq_sum_card_fiberwise
    intro _ _
    exact Finset.mem_univ _
  simp only [equalExposure, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at partition
  refine ⟨partition, ?_⟩
  have pos := Finset.card_pos.mpr someView
  omega

private theorem slot_injection :
    ∀ parity : Bool, ∀ candidate x y : Slot,
      slotOf (parity, x) candidate = slotOf (parity, y) candidate → x = y := by
  decide

noncomputable def cyclicSlotEquiv (parity : Bool) (candidate : Slot) : Slot ≃ Slot :=
  Equiv.ofBijective (fun cycle => slotOf (parity, cycle) candidate) <| by
    apply (Fintype.bijective_iff_injective_and_card _).mpr
    exact ⟨fun a b h => slot_injection parity candidate a b h, rfl⟩

noncomputable def additiveTriple (parity : Bool)
    (content bias : Slot → ℝ) (layoutShift : Bool → Slot → ℝ) (candidate : Slot) : ℝ :=
  KAM.ChoiceRotation.pooled (cyclicSlotEquiv parity) content bias (layoutShift parity) candidate / 3

/-- Both registered triples cancel pure additive slot and layout shift
exactly in every pairwise margin. -/
theorem each_triple_cancels_additive_slots (parity : Bool)
    (content bias : Slot → ℝ) (layoutShift : Bool → Slot → ℝ) (a b : Slot) :
    additiveTriple parity content bias layoutShift a - additiveTriple parity content bias layoutShift b =
      content a - content b := by
  unfold additiveTriple
  rw [← sub_div, KAM.ChoiceRotation.pooled_difference]
  norm_num

noncomputable def center {C : Type*} (even odd : C → ℝ) (a : C) := (even a + odd a) / 2

noncomputable def residual {C : Type*} (even odd : C → ℝ) (a : C) := (even a - odd a) / 2

noncomputable def centerGap {C : Type*} (even odd : C → ℝ) (winner rival : C) :=
  center even odd winner - center even odd rival

noncomputable def residualGap {C : Type*} (even odd : C → ℝ) (winner rival : C) :=
  residual even odd winner - residual even odd rival

theorem full_pool_cancels_additive_slots
    (content bias : Slot → ℝ) (layoutShift : Bool → Slot → ℝ) (a b : Slot) :
    centerGap (additiveTriple false content bias layoutShift)
      (additiveTriple true content bias layoutShift) a b = content a - content b := by
  have e := each_triple_cancels_additive_slots false content bias layoutShift a b
  have o := each_triple_cancels_additive_slots true content bias layoutShift a b
  unfold centerGap center
  linarith only [e, o]

theorem additive_slots_leave_no_parity_residual
    (content bias : Slot → ℝ) (layoutShift : Bool → Slot → ℝ) (a b : Slot) :
    residualGap (additiveTriple false content bias layoutShift)
      (additiveTriple true content bias layoutShift) a b = 0 := by
  have e := each_triple_cancels_additive_slots false content bias layoutShift a b
  have o := each_triple_cancels_additive_slots true content bias layoutShift a b
  unfold residualGap residual
  linarith only [e, o]

theorem decompose_pairwise_margins {C : Type*} (even odd : C → ℝ) (w r : C) :
    even w - even r = centerGap even odd w r + residualGap even odd w r ∧
    odd w - odd r = centerGap even odd w r - residualGap even odd w r := by
  unfold centerGap residualGap center residual
  constructor <;> ring

def strictWinner {C : Type*} (score : C → ℝ) (w : C) : Prop := ∀ r ≠ w, score r < score w

def canonicalWinner {C : Type*} [LinearOrder C] (score : C → ℝ) (w : C) : Prop :=
  ∀ r ≠ w, score r < score w ∨ (score r = score w ∧ w < r)

/-- Exact criterion over every competitor. Looking only at the largest
center runner-up can miss a larger residual against another candidate. -/
theorem both_triples_strict_iff_residual {C : Type*} (even odd : C → ℝ) (w : C) :
    (strictWinner even w ∧ strictWinner odd w) ↔
      ∀ r ≠ w, |residualGap even odd w r| < centerGap even odd w r := by
  constructor
  · intro ⟨e, o⟩ r opponent
    obtain ⟨hE, hO⟩ := decompose_pairwise_margins even odd w r
    apply abs_lt.mpr
    exact ⟨by linarith only [hE, e r opponent], by linarith only [hO, o r opponent]⟩
  · intro h
    constructor <;> intro r opponent
    · have bound := (abs_lt.mp (h r opponent)).1
      have e := (decompose_pairwise_margins even odd w r).1
      linarith only [bound, e]
    · have bound := (abs_lt.mp (h r opponent)).2
      have o := (decompose_pairwise_margins even odd w r).2
      linarith only [bound, o]

private theorem tie_against_later_iff (a b : ℝ) : a < b ∨ a = b ↔ a ≤ b := by
  exact le_iff_lt_or_eq.symm

/-- Earliest-original canonical choice uses weak inequalities against later
rivals and strict inequalities against earlier rivals. -/
theorem both_triples_canonical_iff_residual {C : Type*} [LinearOrder C]
    (even odd : C → ℝ) (w : C) :
    (canonicalWinner even w ∧ canonicalWinner odd w) ↔
      ∀ r ≠ w, if w < r then |residualGap even odd w r| ≤ centerGap even odd w r
        else |residualGap even odd w r| < centerGap even odd w r := by
  constructor
  · intro ⟨e, o⟩ r opponent
    obtain ⟨hE, hO⟩ := decompose_pairwise_margins even odd w r
    by_cases later : w < r
    · rw [if_pos later]
      have ev : even r ≤ even w := (tie_against_later_iff _ _).mp (by simpa [later] using e r opponent)
      have od : odd r ≤ odd w := (tie_against_later_iff _ _).mp (by simpa [later] using o r opponent)
      exact abs_le.mpr ⟨by linarith only [hE, ev], by linarith only [hO, od]⟩
    · rw [if_neg later]
      have ev : even r < even w := by simpa [later] using e r opponent
      have od : odd r < odd w := by simpa [later] using o r opponent
      exact abs_lt.mpr ⟨by linarith only [hE, ev], by linarith only [hO, od]⟩
  · intro h
    have each (r : C) (opp : r ≠ w) :
        (even r < even w ∨ even r = even w ∧ w < r) ∧
        (odd r < odd w ∨ odd r = odd w ∧ w < r) := by
      obtain ⟨hE, hO⟩ := decompose_pairwise_margins even odd w r
      by_cases later : w < r
      · have sides := abs_le.mp (by simpa only [if_pos later] using h r opp)
        have ev : even r ≤ even w := by linarith only [hE, sides.1]
        have od : odd r ≤ odd w := by linarith only [hO, sides.2]
        exact ⟨by simpa [later] using (tie_against_later_iff _ _).mpr ev,
          by simpa [later] using (tie_against_later_iff _ _).mpr od⟩
      · have sides := abs_lt.mp (by simpa only [if_neg later] using h r opp)
        exact ⟨Or.inl (by linarith only [hE, sides.1]), Or.inl (by linarith only [hO, sides.2])⟩
    exact ⟨fun r opp => (each r opp).1, fun r opp => (each r opp).2⟩

theorem strict_joint_implies_strict_center {C : Type*} (even odd : C → ℝ) (w : C) :
    strictWinner even w ∧ strictWinner odd w → strictWinner (center even odd) w := by
  intro h r rival
  have cert := (both_triples_strict_iff_residual even odd w).mp h r rival
  have nonneg := abs_nonneg (residualGap even odd w r)
  unfold centerGap at cert
  linarith only [cert, nonneg]

theorem parity_boundary_ties_one_view {C : Type*} (even odd : C → ℝ) (w r : C)
    (boundary : centerGap even odd w r = |residualGap even odd w r|) :
    even w = even r ∨ odd w = odd r := by
  obtain ⟨e, o⟩ := decompose_pairwise_margins even odd w r
  by_cases nonneg : 0 ≤ residualGap even odd w r
  · rw [abs_of_nonneg nonneg] at boundary
    exact Or.inr (by linarith only [o, boundary])
  · rw [abs_of_neg (lt_of_not_ge nonneg)] at boundary
    exact Or.inl (by linarith only [e, boundary])

theorem parity_overshoot_reverses_some_view {C : Type*} (even odd : C → ℝ) (w r : C)
    (exceeds : centerGap even odd w r < |residualGap even odd w r|) :
    even w < even r ∨ odd w < odd r := by
  obtain ⟨e, o⟩ := decompose_pairwise_margins even odd w r
  by_cases nonneg : 0 ≤ residualGap even odd w r
  · rw [abs_of_nonneg nonneg] at exceeds
    exact Or.inr (by linarith only [o, exceeds])
  · rw [abs_of_neg (lt_of_not_ge nonneg)] at exceeds
    exact Or.inl (by linarith only [e, exceeds])

/-- A three-choice center can have a unique winner even when each triple
reverses a different pairwise comparison. -/
theorem distinct_rivals_can_spoil_both_triples :
    ∃ even odd : Slot → ℝ, strictWinner (center even odd) 0 ∧
      even 0 < even 1 ∧ odd 0 < odd 2 := by
  let even : Slot → ℝ := fun i => if i = 0 then 3 else if i = 1 then 4 else 0
  let odd : Slot → ℝ := fun i => if i = 0 then 3 else if i = 2 then 4 else 0
  have opponents : ∀ r : Slot, r ≠ 0 → r = 1 ∨ r = 2 := by decide
  have c12 : (1 : Slot) ≠ 2 := by decide
  have c20 : (2 : Slot) ≠ 0 := by decide
  have c21 : (2 : Slot) ≠ 1 := by decide
  refine ⟨even, odd, ?_, ?_, ?_⟩
  · intro r other
    rcases opponents r other with rfl | rfl <;> norm_num [center, even, odd, c12, c20, c21]
  · norm_num [even]
  · norm_num [odd, c20]

end KAM.CyclicChoicePooling
