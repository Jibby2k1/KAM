import SoftmaxStability
import GuardedKeyBlend
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Module

/-! A finite attention row can certify reuse of a fixed shortlist after bounded key drift. -/

namespace KAM.GuardedKeyShortlist

open scoped RealInnerProductSpace
open KAM.SoftmaxStability (partition partition_positive)

variable {I : Type*}

theorem partition_shift_lower (keys : Finset I) (before after : I → ℝ) (lo : ℝ)
    (bounds : ∀ i ∈ keys, lo ≤ after i - before i) :
    Real.exp lo * partition keys before ≤ partition keys after := by
  unfold partition
  rw [Finset.mul_sum]
  apply Finset.sum_le_sum
  intro i hi
  rw [← Real.exp_add]
  exact Real.exp_le_exp.mpr (by linarith [bounds i hi])

theorem partition_shift_upper (keys : Finset I) (before after : I → ℝ) (hi : ℝ)
    (bounds : ∀ i ∈ keys, after i - before i ≤ hi) :
    partition keys after ≤ Real.exp hi * partition keys before := by
  unfold partition
  rw [Finset.mul_sum]
  apply Finset.sum_le_sum
  intro i hk
  rw [← Real.exp_add]
  exact Real.exp_le_exp.mpr (by linarith [bounds i hk])

theorem tail_odds_bound (keep drop : Finset I) (before after : I → ℝ) (lo hi : ℝ)
    (kept : keep.Nonempty) (keepLo : ∀ i ∈ keep, lo ≤ after i - before i)
    (dropHi : ∀ i ∈ drop, after i - before i ≤ hi) :
    partition drop after / partition keep after ≤
      Real.exp (hi - lo) * (partition drop before / partition keep before) := by
  have beforeKeep := partition_positive keep before kept
  have afterKeep := partition_positive keep after kept
  have dropNonneg : 0 ≤ partition drop before :=
    Finset.sum_nonneg (fun i _ => (Real.exp_pos (before i)).le)
  calc
    _ ≤ (Real.exp hi * partition drop before) / partition keep after :=
      div_le_div_of_nonneg_right (partition_shift_upper drop before after hi dropHi) afterKeep.le
    _ ≤ (Real.exp hi * partition drop before) / (Real.exp lo * partition keep before) :=
      div_le_div_of_nonneg_left (mul_nonneg (Real.exp_pos _).le dropNonneg)
        (mul_pos (Real.exp_pos lo) beforeKeep)
        (partition_shift_lower keep before after lo keepLo)
    _ = _ := by rw [← div_mul_div_comm, ← Real.exp_sub]

noncomputable def omittedMass (keep drop : Finset I) (score : I → ℝ) : ℝ :=
  partition drop score / (partition keep score + partition drop score)

theorem omitted_mass_of_odds (keep drop : Finset I) (score : I → ℝ) (kept : keep.Nonempty) :
    omittedMass keep drop score =
      (partition drop score / partition keep score) / (1 + partition drop score / partition keep score) := by
  have hK := partition_positive keep score kept
  have hD : 0 ≤ partition drop score :=
    Finset.sum_nonneg (fun i _ => (Real.exp_pos (score i)).le)
  have sumPos := add_pos_of_pos_of_nonneg hK hD
  have onePos : 0 < 1 + partition drop score / partition keep score :=
    add_pos_of_pos_of_nonneg zero_lt_one (div_nonneg hD hK.le)
  unfold omittedMass
  field_simp [hK.ne', sumPos.ne', onePos.ne']

theorem logistic_odds_monotone {x y : ℝ} (hx : 0 ≤ x) (hxy : x ≤ y) :
    x / (1 + x) ≤ y / (1 + y) := by
  have px : 0 < 1 + x := by linarith
  have py : 0 < 1 + y := by linarith
  apply (div_le_div_iff₀ px py).2
  nlinarith

theorem odds_budget_iff {odds cap : ℝ} (nonnegative : 0 ≤ odds) (lessOne : cap < 1) :
    odds / (1 + odds) ≤ cap ↔ odds ≤ cap / (1 - cap) := by
  have positive : 0 < 1 + odds := by linarith
  have room : 0 < 1 - cap := by linarith
  rw [div_le_iff₀ positive, le_div_iff₀ room]
  constructor <;> intro h <;> nlinarith

theorem omitted_mass_bound (keep drop : Finset I) (before after : I → ℝ) (lo hi : ℝ)
    (kept : keep.Nonempty) (keepLo : ∀ i ∈ keep, lo ≤ after i - before i)
    (dropHi : ∀ i ∈ drop, after i - before i ≤ hi) :
    omittedMass keep drop after ≤
      (Real.exp (hi - lo) * (partition drop before / partition keep before)) /
        (1 + Real.exp (hi - lo) * (partition drop before / partition keep before)) := by
  rw [omitted_mass_of_odds keep drop after kept]
  exact logistic_odds_monotone
    (div_nonneg (Finset.sum_nonneg (fun i _ => (Real.exp_pos (after i)).le))
      (partition_positive keep after kept).le)
    (tail_odds_bound keep drop before after lo hi kept keepLo dropHi)

theorem uniform_group_extremizer [DecidableEq I] (keep drop : Finset I) (before : I → ℝ)
    (lo hi : ℝ) (separate : Disjoint keep drop) :
    let after := fun i => before i + if i ∈ keep then lo else hi
    partition drop after / partition keep after =
      Real.exp (hi - lo) * (partition drop before / partition keep before) := by
  dsimp only
  let after := fun i => before i + if i ∈ keep then lo else hi
  change partition drop after / partition keep after = _
  have kEq : partition keep after = Real.exp lo * partition keep before := by
    unfold partition
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro i h
    rw [← Real.exp_add]
    simp [after, h, add_comm]
  have dEq : partition drop after = Real.exp hi * partition drop before := by
    unfold partition
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro i h
    have j : i ∉ keep := fun present => (Finset.disjoint_left.mp separate) present h
    rw [← Real.exp_add]
    simp [after, j, add_comm]
  rw [kEq, dEq, ← div_mul_div_comm, ← Real.exp_sub]

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

theorem blend_tail_odds_bound (keep drop : Finset I) (q : E) (original target : I → E)
    (t keptRadius droppedRadius : ℝ) (kept : keep.Nonempty)
    (keepNorm : ∀ i ∈ keep, ‖target i - original i‖ ≤ keptRadius)
    (dropNorm : ∀ i ∈ drop, ‖target i - original i‖ ≤ droppedRadius) :
    let before := fun i => ⟪q, original i⟫
    let after := fun i => ⟪q, KAM.GuardedKeyBlend.blend t (original i) (target i)⟫
    partition drop after / partition keep after ≤
      Real.exp (‖q‖ * (2 * |t| * (keptRadius + droppedRadius))) *
        (partition drop before / partition keep before) := by
  dsimp only
  let s := ‖q‖ * (2 * |t|)
  have hs : 0 ≤ s := mul_nonneg (norm_nonneg _) (mul_nonneg zero_le_two (abs_nonneg _))
  have pointwise (i : I) :
      |⟪q, KAM.GuardedKeyBlend.blend t (original i) (target i)⟫ - ⟪q, original i⟫| ≤
        s * ‖target i - original i‖ := by
    have h := KAM.GuardedKeyBlend.fixed_query_score_drift t q (original i) (target i)
    simpa [s, mul_assoc] using h
  have kl i (h : i ∈ keep) :
      -(s * keptRadius) ≤ ⟪q, KAM.GuardedKeyBlend.blend t (original i) (target i)⟫ - ⟪q, original i⟫ :=
    (abs_le.mp ((pointwise i).trans (mul_le_mul_of_nonneg_left (keepNorm i h) hs))).1
  have dr i (h : i ∈ drop) :
      ⟪q, KAM.GuardedKeyBlend.blend t (original i) (target i)⟫ - ⟪q, original i⟫ ≤ s * droppedRadius :=
    (abs_le.mp ((pointwise i).trans (mul_le_mul_of_nonneg_left (dropNorm i h) hs))).2
  have eq : s * droppedRadius - -(s * keptRadius) = ‖q‖ * (2 * |t| * (keptRadius + droppedRadius)) := by
    dsimp [s]
    ring
  rw [← eq]
  exact tail_odds_bound keep drop _ _ _ _ kept kl dr

theorem blend_omitted_mass_bound (keep drop : Finset I) (q : E) (original target : I → E)
    (t keptRadius droppedRadius : ℝ) (kept : keep.Nonempty)
    (keepNorm : ∀ i ∈ keep, ‖target i - original i‖ ≤ keptRadius)
    (dropNorm : ∀ i ∈ drop, ‖target i - original i‖ ≤ droppedRadius) :
    let before := fun i => ⟪q, original i⟫
    let after := fun i => ⟪q, KAM.GuardedKeyBlend.blend t (original i) (target i)⟫
    let upper := Real.exp (‖q‖ * (2 * |t| * (keptRadius + droppedRadius))) *
      (partition drop before / partition keep before)
    omittedMass keep drop after ≤ upper / (1 + upper) := by
  dsimp only
  rw [omitted_mass_of_odds keep drop _ kept]
  apply logistic_odds_monotone
  · exact div_nonneg (Finset.sum_nonneg (fun i _ => (Real.exp_pos _).le))
      (partition_positive keep _ kept).le
  · exact blend_tail_odds_bound keep drop q original target t keptRadius droppedRadius kept keepNorm dropNorm

theorem mixture_read_error (retained omitted : E) (omittedWeight : ℝ) (h : 0 ≤ omittedWeight) :
    ‖((1 - omittedWeight) • retained + omittedWeight • omitted) - retained‖ =
      omittedWeight * ‖omitted - retained‖ := by
  have align : ((1 - omittedWeight) • retained + omittedWeight • omitted) - retained =
      omittedWeight • (omitted - retained) := by module
  rw [align, norm_smul, Real.norm_eq_abs, abs_of_nonneg h]

theorem certified_read_error (retained omitted : E) (weight massCap valueDiameter : ℝ)
    (weightNonneg : 0 ≤ weight) (weightBound : weight ≤ massCap)
    (diameterBound : ‖omitted - retained‖ ≤ valueDiameter) :
    ‖((1 - weight) • retained + weight • omitted) - retained‖ ≤ massCap * valueDiameter := by
  rw [mixture_read_error retained omitted weight weightNonneg]
  exact mul_le_mul weightBound diameterBound (norm_nonneg _)
    (weightNonneg.trans weightBound)

end KAM.GuardedKeyShortlist
