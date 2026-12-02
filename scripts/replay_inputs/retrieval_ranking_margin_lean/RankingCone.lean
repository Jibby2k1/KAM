import RankingHull

open scoped BigOperators InnerProductSpace

namespace KAM.RankingCone

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- All oriented training comparisons are strict for one shared scorer. -/
def StrictFit (D : Finset E) (w : E) : Prop :=
  ∀ x ∈ D, 0 < ⟪w, x⟫_ℝ

/-- Membership in the nonnegative cone of the finite comparison set. -/
def InCone (D : Finset E) (z : E) : Prop :=
  ∃ a : E → ℝ, (∀ x ∈ D, 0 ≤ a x) ∧ ∑ x ∈ D, a x • x = z

theorem cone_margin_positive (D : Finset E) (z w : E) (hz : z ≠ 0)
    (cone : InCone D z) (fit : StrictFit D w) :
    0 < ⟪w,z⟫_ℝ := by
  obtain ⟨a, ha, hsum⟩ := cone
  have positive : ∃ x ∈ D, 0 < a x := by
    by_contra! none
    have pointwise : ∀ x ∈ D, a x • x = 0 := fun x hx =>
      by rw [le_antisymm (none x hx) (ha x hx), zero_smul]
    exact hz (hsum.symm.trans (Finset.sum_eq_zero pointwise))
  obtain ⟨x, hx, hax⟩ := positive
  rw [← hsum, inner_sum]
  simp_rw [real_inner_smul_right]
  exact Finset.sum_pos' (fun y hy => mul_nonneg (ha y hy) (fit y hy).le)
    ⟨x, hx, mul_pos hax (fit x hx)⟩

/-- A zero certificate for the adjoined reversal has positive weight on the added feature. -/
theorem adjoined_zero_witness_gives_cone [DecidableEq E] (D : Finset E) (z w : E)
    (fit : StrictFit D w) (notIn : -z ∉ D)
    (witness : KAM.RankingHull.ZeroWitness (insert (-z) D)) : InCone D z := by
  classical
  obtain ⟨a, ha, htotal, hvector⟩ := witness
  have haD : ∀ x ∈ D, 0 ≤ a x := fun x hx => ha x (Finset.mem_insert_of_mem hx)
  have hn : 0 ≤ a (-z) := ha _ (Finset.mem_insert_self _ _)
  rw [Finset.sum_insert notIn] at htotal hvector
  have hpos : 0 < a (-z) := by
    by_contra! hnonpos
    have hz := le_antisymm hnonpos hn
    rw [hz, zero_add] at htotal
    rw [hz, zero_smul, zero_add] at hvector
    exact KAM.RankingHull.zero_witness_forbids_strict D ⟨a, haD, htotal, hvector⟩ w fit
  rw [smul_neg, neg_add_eq_zero] at hvector
  refine ⟨fun x => (a (-z))⁻¹ * a x,
    fun x hx => mul_nonneg (inv_nonneg.mpr hn) (haD x hx), ?_⟩
  simp_rw [mul_smul]
  rw [← Finset.smul_sum, ← hvector, ← mul_smul, inv_mul_cancel₀ hpos.ne', one_smul]

/-- Sharp alternative for a held negative margin under the observed strict signs. -/
theorem reversal_exists_iff_outside_cone (D : Finset E) (z : E) (hz : z ≠ 0)
    (trainFeasible : ∃ w : E, StrictFit D w) :
    (∃ w : E, StrictFit D w ∧ ⟪w,z⟫_ℝ < 0) ↔ ¬ InCone D z := by
  classical
  obtain ⟨w₀, fit₀⟩ := trainFeasible
  constructor
  · rintro ⟨w, fit, negative⟩ hcone
    exact (not_lt_of_ge (cone_margin_positive D z w hz hcone fit).le) negative
  · intro outside
    by_cases hmem : -z ∈ D
    · have h := fit₀ (-z) hmem
      rw [inner_neg_right] at h
      exact ⟨w₀, fit₀, neg_pos.mp h⟩
    · have noZero : ¬ KAM.RankingHull.ZeroWitness (insert (-z) D) := fun h =>
        outside (adjoined_zero_witness_gives_cone D z w₀ fit₀ hmem h)
      obtain ⟨w, h⟩ := (KAM.RankingHull.strict_feasible_iff_no_zero_witness _
        ⟨-z, Finset.mem_insert_self _ _⟩).mpr noZero
      have negative := h (-z) (Finset.mem_insert_self _ _)
      rw [inner_neg_right] at negative
      exact ⟨w, fun x hx => h x (Finset.mem_insert_of_mem hx), neg_pos.mp negative⟩

/-- A nonzero held comparison is forced strict and positive exactly in the training cone. -/
theorem forced_positive_iff_in_cone (D : Finset E) (z : E) (hz : z ≠ 0)
    (trainFeasible : ∃ w : E, StrictFit D w) :
    (∀ w : E, StrictFit D w → 0 < ⟪w,z⟫_ℝ) ↔ InCone D z := by
  constructor
  · intro forced
    by_contra outside
    obtain ⟨w, fit, negative⟩ := (reversal_exists_iff_outside_cone D z hz trainFeasible).mpr outside
    exact (not_lt_of_ge (forced w fit).le) negative
  · intro cone w fit
    exact cone_margin_positive D z w hz cone fit

/-- The corresponding negative-identification condition uses the negated held comparison. -/
theorem forced_negative_iff_neg_in_cone (D : Finset E) (z : E) (hz : z ≠ 0)
    (trainFeasible : ∃ w : E, StrictFit D w) :
    (∀ w : E, StrictFit D w → ⟪w,z⟫_ℝ < 0) ↔ InCone D (-z) := by
  have h := forced_positive_iff_in_cone D (-z) (neg_ne_zero.mpr hz) trainFeasible
  simp_rw [inner_neg_right, neg_pos] at h
  exact h

/-- Strict fit excludes membership of a nonzero held vector and its negative simultaneously. -/
theorem signed_cones_disjoint_nonzero (D : Finset E) (z : E) (hz : z ≠ 0)
    (w : E) (fit : StrictFit D w) (cone : InCone D z) :
    ¬ InCone D (-z) := by
  intro negativeCone
  have p := cone_margin_positive D z w hz cone fit
  have n := cone_margin_positive D (-z) w (neg_ne_zero.mpr hz) negativeCone fit
  rw [inner_neg_right] at n
  exact (not_lt_of_ge p.le) (neg_pos.mp n)

/-- Two fitting opposite signs yield an exact zero-margin fitting scorer in between. -/
theorem opposite_fits_admit_tie (D : Finset E) (z p n : E)
    (fitP : StrictFit D p) (fitN : StrictFit D n)
    (hp : 0 < ⟪p,z⟫_ℝ) (hn : ⟪n,z⟫_ℝ < 0) :
    ∃ w : E, StrictFit D w ∧ ⟪w,z⟫_ℝ = 0 := by
  let w := (-⟪n,z⟫_ℝ) • p + ⟪p,z⟫_ℝ • n
  refine ⟨w, ?_, ?_⟩
  · intro x hx
    dsimp [w]
    rw [inner_add_left, real_inner_smul_left, real_inner_smul_left]
    exact add_pos (mul_pos (neg_pos.mpr hn) (fitP x hx)) (mul_pos hp (fitN x hx))
  · dsimp [w]
    rw [inner_add_left, real_inner_smul_left, real_inner_smul_left]
    ring

/-- Outside both signed cones, the identical strict supervision permits all three held signs. -/
theorem outside_both_cones_admits_all_signs
    (D : Finset E) (z : E) (hz : z ≠ 0) (trainFeasible : ∃ w : E, StrictFit D w)
    (outside : ¬ InCone D z) (oppositeOutside : ¬ InCone D (-z)) :
    (∃ w : E, StrictFit D w ∧ 0 < ⟪w,z⟫_ℝ) ∧
    (∃ w : E, StrictFit D w ∧ ⟪w,z⟫_ℝ < 0) ∧
    (∃ w : E, StrictFit D w ∧ ⟪w,z⟫_ℝ = 0) := by
  obtain ⟨n, fitN, hn⟩ := (reversal_exists_iff_outside_cone D z hz trainFeasible).mpr outside
  obtain ⟨p, fitP, hp⟩ :=
    (reversal_exists_iff_outside_cone D (-z) (neg_ne_zero.mpr hz) trainFeasible).mpr oppositeOutside
  rw [inner_neg_right] at hp
  have positive := neg_lt_zero.mp hp
  exact ⟨⟨p, fitP, positive⟩, ⟨n, fitN, hn⟩, opposite_fits_admit_tie D z p n fitP fitN positive hn⟩

/-- Under strict training feasibility a universally weakly positive nonzero target is strict. -/
theorem forced_nonnegative_iff_forced_positive
    (D : Finset E) (z : E) (hz : z ≠ 0) (trainFeasible : ∃ w : E, StrictFit D w) :
    (∀ w : E, StrictFit D w → 0 ≤ ⟪w,z⟫_ℝ) ↔
      ∀ w : E, StrictFit D w → 0 < ⟪w,z⟫_ℝ := by
  constructor
  · intro weak
    apply (forced_positive_iff_in_cone D z hz trainFeasible).mpr
    by_contra outside
    obtain ⟨w, fit, negative⟩ := (reversal_exists_iff_outside_cone D z hz trainFeasible).mpr outside
    exact (not_lt_of_ge (weak w fit)) negative
  · exact fun strict w fit => (strict w fit).le

/-- Strict signs are homogeneous and alone yield no uniform positive margin across all fits. -/
theorem positive_margin_can_be_arbitrarily_small (D : Finset E) (z w : E)
    (fit : StrictFit D w) (positive : 0 < ⟪w,z⟫_ℝ) (ε : ℝ) (hε : 0 < ε) :
    ∃ w' : E, StrictFit D w' ∧ 0 < ⟪w',z⟫_ℝ ∧ ⟪w',z⟫_ℝ < ε := by
  let a := (ε / 2) / ⟪w,z⟫_ℝ
  have ha : 0 < a := div_pos (div_pos hε (by norm_num)) positive
  have h : ⟪a • w,z⟫_ℝ = ε / 2 := by
    rw [real_inner_smul_left]
    exact div_mul_cancel₀ _ positive.ne'
  refine ⟨a • w, ?_, ?_, ?_⟩
  · intro x hx
    rw [real_inner_smul_left]
    exact mul_pos ha (fit x hx)
  · rw [h]
    linarith
  · rw [h]
    linarith

end KAM.RankingCone
