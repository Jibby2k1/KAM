import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Topology.Instances.Real.Lemmas
import Mathlib.Topology.Algebra.Monoid
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace KAM.WeightedVertex

open Set

variable {ι : Type*} [Fintype ι]

noncomputable def mean (weights coordinates : ι → ℝ) : ℝ :=
  ∑ i, weights i * coordinates i

noncomputable def cost (weights coordinates : ι → ℝ) : ℝ :=
  ∑ i, weights i * ((1 - coordinates i ^ 2) / 2)

def fiber (weights : ι → ℝ) (B : ℝ) : Set (ι → ℝ) :=
  {coordinates | (∀ i, |coordinates i| ≤ 1) ∧ mean weights coordinates = B}

private theorem continuous_mean (weights : ι → ℝ) : Continuous (mean weights) :=
  continuous_finset_sum _ fun i _ => continuous_const.mul (continuous_apply i)

private theorem continuous_cost (weights : ι → ℝ) : Continuous (cost weights) :=
  continuous_finset_sum _ fun i _ => continuous_const.mul
    ((continuous_const.sub ((continuous_apply i).pow 2)).div_const 2)

private theorem fiber_compact (weights : ι → ℝ) (B : ℝ) : IsCompact (fiber weights B) := by
  let box : Set (ι → ℝ) := univ.pi (fun _ => Icc (-1 : ℝ) 1)
  have compactBox : IsCompact box := isCompact_univ_pi (fun _ => isCompact_Icc)
  have closedMean : IsClosed {z : ι → ℝ | mean weights z = B} :=
    isClosed_eq (continuous_mean weights) continuous_const
  have eq : fiber weights B = box ∩ {z : ι → ℝ | mean weights z = B} := by
    ext z
    constructor
    · rintro ⟨bounds, equal⟩
      exact ⟨fun i _ => abs_le.mp (bounds i), equal⟩
    · rintro ⟨bounds, equal⟩
      exact ⟨fun i => abs_le.mpr (bounds i (mem_univ i)), equal⟩
  rw [eq]
  exact compactBox.inter_right closedMean

theorem cost_has_minimizer (weights : ι → ℝ) (normalized : (∑ i, weights i) = 1)
    (B : ℝ) (hb : |B| ≤ 1) :
    ∃ z ∈ fiber weights B, IsMinOn (cost weights) (fiber weights B) z := by
  have constant : (fun _ : ι => B) ∈ fiber weights B := by
    refine ⟨fun _ => hb, ?_⟩
    change (∑ i, weights i * B) = B
    rw [← Finset.sum_mul, normalized, one_mul]
  exact (fiber_compact weights B).exists_isMinOn ⟨_, constant⟩ (continuous_cost weights).continuousOn

private theorem small_move_feasible {weights z d : ι → ℝ} {B : ℝ}
    (hz : z ∈ fiber weights B) (moves : ∀ k, |d k| ≤ 1 - |z k|)
    (noMean : mean weights d = 0) :
    (fun k => z k + d k) ∈ fiber weights B ∧ (fun k => z k - d k) ∈ fiber weights B := by
  constructor
  · refine ⟨fun k => (abs_add_le (z k) (d k)).trans ?_, ?_⟩
    · linarith only [moves k]
    · simp only [mean, mul_add, Finset.sum_add_distrib]
      change mean weights z + mean weights d = B
      rw [hz.2, noMean, add_zero]
  · refine ⟨fun k => (abs_sub (z k) (d k)).trans ?_, ?_⟩
    · linarith only [moves k]
    · simp only [mean, mul_sub, Finset.sum_sub_distrib]
      change mean weights z - mean weights d = B
      rw [hz.2, noMean, sub_zero]

private theorem quadratic_symmetric_cost (weights z d : ι → ℝ) :
    cost weights (fun k => z k + d k) + cost weights (fun k => z k - d k) =
      2 * cost weights z - ∑ k, weights k * (d k) ^ 2 := by
  unfold cost
  rw [← Finset.sum_add_distrib, Finset.mul_sum, ← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro k _
  ring

theorem minimizer_has_at_most_one_interior
    (weights z : ι → ℝ) (positive : ∀ k, 0 < weights k) (B : ℝ)
    (hz : z ∈ fiber weights B) (minimum : IsMinOn (cost weights) (fiber weights B) z)
    {i j : ι} (xi : |z i| < 1) (xj : |z j| < 1) : i = j := by
  classical
  by_contra different
  let step := min (weights i * (1 - |z i|)) (weights j * (1 - |z j|))
  have stepPos : 0 < step :=
    lt_min (mul_pos (positive i) (sub_pos.mpr xi)) (mul_pos (positive j) (sub_pos.mpr xj))
  let d (k : ι) : ℝ := if k = i then step / weights i else if k = j then -(step / weights j) else 0
  have di : d i = step / weights i := by simp [d]
  have dj : d j = -(step / weights j) := by simp [d, Ne.symm different]
  have moves (k : ι) : |d k| ≤ 1 - |z k| := by
    by_cases ki : k = i
    · subst k
      rw [di, abs_of_pos (div_pos stepPos (positive i))]
      exact (div_le_iff₀ (positive i)).mpr (by simpa only [mul_comm] using min_le_left _ _)
    by_cases kj : k = j
    · subst k
      rw [dj, abs_neg, abs_of_pos (div_pos stepPos (positive j))]
      exact (div_le_iff₀ (positive j)).mpr (by simpa only [mul_comm] using min_le_right _ _)
    · rw [show d k = 0 by simp [d, ki, kj], abs_zero]
      exact sub_nonneg.mpr (hz.1 k)
  have product (k : ι) : weights k * d k = (if k = i then step else 0) - (if k = j then step else 0) := by
    by_cases ki : k = i
    · subst k
      rw [di]
      simp only [if_true, different, if_false, sub_zero]
      field_simp [(positive i).ne']
    by_cases kj : k = j
    · subst k
      rw [dj]
      simp only [if_false, Ne.symm different, if_true, zero_sub]
      field_simp [(positive j).ne']
    · simp [d, ki, kj]
  have noMean : mean weights d = 0 := by
    unfold mean
    simp only [product, Finset.sum_sub_distrib, Finset.sum_ite_eq', Finset.mem_univ, if_true, sub_self]
  have strict : 0 < ∑ k, weights k * (d k) ^ 2 := by
    refine Finset.sum_pos' (fun k _ => mul_nonneg (positive k).le (sq_nonneg _))
      ⟨i, Finset.mem_univ i, ?_⟩
    rw [di]
    exact mul_pos (positive i) (sq_pos_of_pos (div_pos stepPos (positive i)))
  obtain ⟨up, down⟩ := small_move_feasible hz moves noMean
  have upMin : cost weights z ≤ cost weights (fun k => z k + d k) := minimum up
  have downMin : cost weights z ≤ cost weights (fun k => z k - d k) := minimum down
  linarith only [upMin, downMin, quadratic_symmetric_cost weights z d, strict]

theorem weighted_vertex_minimizer (weights : ι → ℝ) (positive : ∀ k, 0 < weights k)
    (normalized : (∑ k, weights k) = 1) (B : ℝ) (hb : |B| ≤ 1) :
    ∃ z ∈ fiber weights B, IsMinOn (cost weights) (fiber weights B) z ∧
      ∀ i j, |z i| < 1 → |z j| < 1 → i = j := by
  obtain ⟨z, hz, minimum⟩ := cost_has_minimizer weights normalized B hb
  exact ⟨z, hz, minimum, fun _ _ => minimizer_has_at_most_one_interior weights z positive B hz minimum⟩

theorem vertex_formula [DecidableEq ι] (weights z : ι → ℝ) {B : ℝ} {pivot : ι}
    (positive : 0 < weights pivot) (hz : z ∈ fiber weights B)
    (boundary : ∀ i, i ≠ pivot → |z i| = 1) :
    let rest := ∑ k ∈ Finset.univ.erase pivot, weights k * z k
    let t := (B - rest) / weights pivot
    |t| ≤ 1 ∧ z pivot = t ∧ cost weights z = weights pivot * ((1 - t ^ 2) / 2) := by
  classical
  dsimp only
  have meanSplit : mean weights z =
      (∑ k ∈ Finset.univ.erase pivot, weights k * z k) + weights pivot * z pivot := by
    unfold mean
    rw [Finset.sum_erase_add _ _ (Finset.mem_univ pivot)]
  have atPivot : z pivot =
      (B - ∑ k ∈ Finset.univ.erase pivot, weights k * z k) / weights pivot := by
    apply (eq_div_iff positive.ne').mpr
    linarith only [meanSplit, hz.2]
  rw [← atPivot]
  refine ⟨hz.1 pivot, rfl, ?_⟩
  unfold cost
  nth_rw 1 [← Finset.sum_erase_add _ _ (Finset.mem_univ pivot)]
  have outside : (∑ k ∈ Finset.univ.erase pivot, weights k * ((1 - z k ^ 2) / 2)) = 0 := by
    apply Finset.sum_eq_zero
    intro k member
    have h : z k ^ 2 = 1 := by
      rw [← sq_abs, boundary k (Finset.mem_erase.mp member).1, one_pow]
    simp [h]
  rw [outside, zero_add]

theorem minimizing_pivot_exists (weights : ι → ℝ) (positive : ∀ k, 0 < weights k)
    (normalized : (∑ k, weights k) = 1) (B : ℝ) (hb : |B| ≤ 1) :
    ∃ z ∈ fiber weights B, IsMinOn (cost weights) (fiber weights B) z ∧
      ∃ pivot, ∀ k, k ≠ pivot → |z k| = 1 := by
  classical
  obtain ⟨z, hz, minimum, uniqueInterior⟩ := weighted_vertex_minimizer weights positive normalized B hb
  refine ⟨z, hz, minimum, ?_⟩
  by_cases interior : ∃ k, |z k| < 1
  · obtain ⟨pivot, atPivot⟩ := interior
    refine ⟨pivot, fun k different => le_antisymm (hz.1 k) ?_⟩
    apply le_of_not_gt
    intro nominal
    exact different (uniqueInterior k pivot nominal atPivot)
  · have nonempty : Nonempty ι := by
      by_contra! empty
      letI : IsEmpty ι := not_nonempty_iff.mp empty
      simp at normalized
    obtain ⟨pivot⟩ := nonempty
    refine ⟨pivot, fun k _ => le_antisymm (hz.1 k) ?_⟩
    exact le_of_not_gt (fun nominal => interior ⟨k, nominal⟩)

end KAM.WeightedVertex
