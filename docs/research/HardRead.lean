import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Data.Finset.Card
import Mathlib.Data.Fintype.Card
import Mathlib.Tactic.Linarith

open scoped BigOperators

namespace KAM.HardRead

/-- A threshold-selected set captures maximal fixed weight among equally sized sets. -/
theorem threshold_maximizes_retained_weight {I : Type*} [DecidableEq I]
    (keep alternative : Finset I) (w : I → ℝ) (threshold : ℝ)
    (size : keep.card = alternative.card)
    (high : ∀ i ∈ keep, threshold ≤ w i)
    (low : ∀ i ∈ alternative, i ∉ keep → w i ≤ threshold) :
    (∑ i ∈ alternative, w i) ≤ ∑ i ∈ keep, w i := by
  have same : (keep \ alternative).card = (alternative \ keep).card := Finset.card_sdiff_comm size
  have dropped : (∑ i ∈ alternative \ keep, w i) ≤ ∑ _i ∈ alternative \ keep, threshold := by
    apply Finset.sum_le_sum
    intro i hi
    exact low i (Finset.mem_sdiff.mp hi).1 (Finset.mem_sdiff.mp hi).2
  have added : (∑ _i ∈ keep \ alternative, threshold) ≤ ∑ i ∈ keep \ alternative, w i := by
    apply Finset.sum_le_sum
    intro i hi
    exact high i (Finset.mem_sdiff.mp hi).1
  have sums : (∑ _i ∈ alternative \ keep, threshold) = ∑ _i ∈ keep \ alternative, threshold := by
    simp [Finset.sum_const, same]
  have hdiff := dropped.trans (sums.le.trans added)
  have sum_alt : (∑ i ∈ alternative \ keep, w i) + (∑ i ∈ alternative ∩ keep, w i) =
      ∑ i ∈ alternative, w i := by
    rw [← Finset.sum_union (Finset.disjoint_sdiff_inter _ _), Finset.sdiff_union_inter]
  have sum_keep : (∑ i ∈ keep \ alternative, w i) + (∑ i ∈ keep ∩ alternative, w i) =
      ∑ i ∈ keep, w i := by
    rw [← Finset.sum_union (Finset.disjoint_sdiff_inter _ _), Finset.sdiff_union_inter]
  rw [Finset.inter_comm] at sum_alt
  linarith

/-- A strict boundary gap greater than twice the uniform perturbation preserves the ranking. -/
theorem topk_pair_order_stable {I : Type*} (before after : I → ℝ) (i j : I) (error : ℝ)
    (gap : 2 * error < before i - before j)
    (hi : |after i - before i| ≤ error) (hj : |after j - before j| ≤ error) :
    after j < after i := by
  have a := (abs_le.mp hi).1
  have b := (abs_le.mp hj).2
  linarith

/-- For fixed finite logits, an exact top-k set maximizes the retained softmax numerator mass. -/
theorem topk_logits_maximize_mass {I : Type*} [DecidableEq I]
    (keep alternative : Finset I) (logit : I → ℝ) (score : ℝ)
    (size : keep.card = alternative.card)
    (high : ∀ i ∈ keep, score ≤ logit i)
    (low : ∀ i ∈ alternative, i ∉ keep → logit i ≤ score) :
    (∑ i ∈ alternative, Real.exp (logit i)) ≤ ∑ i ∈ keep, Real.exp (logit i) := by
  apply threshold_maximizes_retained_weight keep alternative _ (Real.exp score) size
  · intro i hi
    exact Real.exp_le_exp.mpr (high i hi)
  · intro i hi hkeep
    exact Real.exp_le_exp.mpr (low i hi hkeep)

/-- A uniform proxy-weight error of ε costs at most 2kε in retained weight. -/
theorem approximate_topk_weight_regret {I : Type*} [DecidableEq I]
    (keep ideal : Finset I) (actual proxy : I → ℝ) (boundary ε : ℝ)
    (size : keep.card = ideal.card)
    (high : ∀ i ∈ keep, boundary ≤ proxy i)
    (low : ∀ i ∈ ideal, i ∉ keep → proxy i ≤ boundary)
    (err : ∀ i, |actual i - proxy i| ≤ ε) :
    (∑ i ∈ ideal, actual i) - (∑ i ∈ keep, actual i) ≤ 2 * keep.card * ε := by
  have left : (∑ i ∈ ideal, actual i) ≤ (∑ i ∈ ideal, proxy i) + ideal.card * ε := by
    calc
      _ ≤ ∑ i ∈ ideal, (proxy i + ε) := by
        apply Finset.sum_le_sum
        intro i _
        linarith [(abs_le.mp (err i)).2]
      _ = _ := by simp [Finset.sum_add_distrib, Finset.sum_const, nsmul_eq_mul]
  have right : (∑ i ∈ keep, proxy i) ≤ (∑ i ∈ keep, actual i) + keep.card * ε := by
    calc
      _ ≤ ∑ i ∈ keep, (actual i + ε) := by
        apply Finset.sum_le_sum
        intro i _
        linarith [(abs_le.mp (err i)).1]
      _ = _ := by simp [Finset.sum_add_distrib, Finset.sum_const, nsmul_eq_mul]
  have optimal := threshold_maximizes_retained_weight keep ideal proxy boundary size high low
  rw [← size] at left
  linarith

/-- A k-address mask omits some required item if the required set is larger. -/
theorem required_item_omitted {I : Type*} [DecidableEq I]
    (keep required : Finset I) (budget : keep.card < required.card) :
    ∃ item ∈ required, item ∉ keep :=
  Finset.exists_mem_notMem_of_card_lt_card budget

/-- A top-one system with a fixed address-to-output map has at most one state per address. -/
theorem top1_distinct_state_capacity {Input Address State : Type*} [Fintype Input] [Fintype Address]
    (route : Input → Address) (read : Address → State)
    (distinct : Function.Injective (fun x => read (route x))) :
    Fintype.card Input ≤ Fintype.card Address := by
  apply Fintype.card_le_of_injective route
  intro x y same
  exact distinct (congrArg read same)

/-- A gold token behind k other keys has probability at most one over k plus one. -/
theorem ranked_gold_probability_bound {I : Type*} [DecidableEq I]
    (visibleKeys competitors : Finset I) (p : I → ℝ) (gold : I)
    (gold_visible : gold ∈ visibleKeys) (competitors_visible : competitors ⊆ visibleKeys)
    (distinct : gold ∉ competitors) (nonneg : ∀ i ∈ visibleKeys, 0 ≤ p i)
    (normalized : (∑ i ∈ visibleKeys, p i) = 1)
    (outranks : ∀ i ∈ competitors, p gold ≤ p i) :
    ((competitors.card : ℝ) + 1) * p gold ≤ 1 := by
  have within : insert gold competitors ⊆ visibleKeys := by
    intro i hi
    rcases Finset.mem_insert.mp hi with rfl | h
    · exact gold_visible
    · exact competitors_visible h
  have q := Finset.sum_le_sum_of_subset_of_nonneg within (fun i hi _ => nonneg i hi)
  rw [normalized, Finset.sum_insert distinct] at q
  have mass : ((competitors.card : ℝ) + 1) * p gold ≤ p gold + ∑ i ∈ competitors, p i := by
    calc
      _ = p gold + ∑ _i ∈ competitors, p gold := by simp [Finset.sum_const, nsmul_eq_mul]; ring
      _ ≤ _ := add_le_add_left (Finset.sum_le_sum outranks) _
  exact mass.trans q

/-- A missed singleton route costs at least log(k+1) under direct softmax supervision. -/
theorem ranked_gold_logloss_floor {I : Type*} [DecidableEq I]
    (visibleKeys competitors : Finset I) (p : I → ℝ) (gold : I)
    (gold_visible : gold ∈ visibleKeys) (competitors_visible : competitors ⊆ visibleKeys)
    (distinct : gold ∉ competitors) (positive : 0 < p gold) (nonneg : ∀ i ∈ visibleKeys, 0 ≤ p i)
    (normalized : (∑ i ∈ visibleKeys, p i) = 1)
    (outranks : ∀ i ∈ competitors, p gold ≤ p i) :
    Real.log ((competitors.card : ℝ) + 1) ≤ -Real.log (p gold) := by
  have bound := ranked_gold_probability_bound visibleKeys competitors p gold gold_visible competitors_visible distinct
    nonneg normalized outranks
  rw [← Real.log_inv]
  apply Real.log_le_log (by positivity)
  simpa only [one_div] using (le_div_iff₀ positive).mpr bound

end KAM.HardRead
