import ScalarClosure
import Mathlib.Analysis.Convex.Hull
import Mathlib.Data.Fin.VecNotation
import Mathlib.Tactic.FinCases

namespace KAM.ScalarJointCoverage

open KAM.ExposedKeyWrite

noncomputable def antipodalScores : Fin 4 → (ℝ × ℝ) →L[ℝ] ℝ :=
  ![ContinuousLinearMap.fst ℝ ℝ ℝ, -ContinuousLinearMap.fst ℝ ℝ ℝ,
    ContinuousLinearMap.snd ℝ ℝ ℝ, -ContinuousLinearMap.snd ℝ ℝ ℝ]

noncomputable def bankValues : Fin 4 → ℝ × ℝ := ![(1, 0), (1, 0), (0, 1), (0, -1)]
noncomputable def baseWeights : Fin 4 → ℝ := fun _ => 1

noncomputable def jointWrite : (ℝ × ℝ) → (ℝ × ℝ) :=
  fixedWrite antipodalScores baseWeights bankValues

noncomputable def antipodalProbability (q : ℝ × ℝ) : Fin 4 → ℝ :=
  probability baseWeights (fun i => antipodalScores i q)

@[local simp] private theorem score_0 (q : ℝ × ℝ) : antipodalScores 0 q = q.1 := rfl
@[local simp] private theorem score_1 (q : ℝ × ℝ) : antipodalScores 1 q = -q.1 := rfl
@[local simp] private theorem score_2 (q : ℝ × ℝ) : antipodalScores 2 q = q.2 := rfl
@[local simp] private theorem score_3 (q : ℝ × ℝ) : antipodalScores 3 q = -q.2 := rfl
@[local simp] private theorem score_mk_two (q : ℝ × ℝ) (inRange : 2 < 4) :
    antipodalScores ⟨2, inRange⟩ q = q.2 := rfl
@[local simp] private theorem score_mk_three (q : ℝ × ℝ) (inRange : 3 < 4) :
    antipodalScores ⟨3, inRange⟩ q = -q.2 := rfl

@[local simp] private theorem value_0 : bankValues 0 = (1, 0) := rfl
@[local simp] private theorem value_1 : bankValues 1 = (1, 0) := rfl
@[local simp] private theorem value_2 : bankValues 2 = (0, 1) := rfl
@[local simp] private theorem value_3 : bankValues 3 = (0, -1) := rfl

private theorem weights_pos (i : Fin 4) : 0 < baseWeights i := by norm_num [baseWeights]

theorem antipodal_every_group_exposed (i : Fin 4) : StrictlyExposes antipodalScores i := by
  fin_cases i
  · refine ⟨(1, 0), ?_⟩
    intro j different
    fin_cases j <;> norm_num at *
  · refine ⟨(-1, 0), ?_⟩
    intro j different
    fin_cases j <;> norm_num at *
  · refine ⟨(0, 1), ?_⟩
    intro j different
    fin_cases j <;> norm_num at *
  · refine ⟨(0, -1), ?_⟩
    intro j different
    fin_cases j <;> norm_num at *

theorem antipodal_all_payoffs_in_joint_closure (i : Fin 4) :
    bankValues i ∈ closure (Set.range jointWrite) :=
  exposed_payload_in_write_closure antipodalScores baseWeights bankValues weights_pos
    i (antipodal_every_group_exposed i)

theorem antipodal_every_scalar_projection_full (observer : (ℝ × ℝ) →ₗ[ℝ] ℝ) :
    ∃ i j : Fin 4,
      (∀ k, observer (bankValues i) ≤ observer (bankValues k) ∧
        observer (bankValues k) ≤ observer (bankValues j)) ∧
      closure (Set.range (fun q => observer (jointWrite q))) =
        Set.Icc (observer (bankValues i)) (observer (bankValues j)) := by
  let payoff := fun i => observer (bankValues i)
  obtain ⟨i, _, least⟩ := Finset.exists_min_image Finset.univ payoff Finset.univ_nonempty
  obtain ⟨j, _, greatest⟩ := Finset.exists_max_image Finset.univ payoff Finset.univ_nonempty
  have lo (k) := least k (Finset.mem_univ k)
  have hi (k) := greatest k (Finset.mem_univ k)
  have cover : ScoreCover antipodalScores Finset.univ := by
    intro q
    obtain ⟨k, member, maximal⟩ := Finset.exists_max_image Finset.univ
      (fun g => antipodalScores g q) Finset.univ_nonempty
    exact ⟨k, member, fun g => maximal g (Finset.mem_univ g)⟩
  have scalar : (fun q => observer (jointWrite q)) = fixedWrite antipodalScores baseWeights payoff :=
    funext (fun q => scalarized_write baseWeights (fun k => antipodalScores k q) bankValues observer)
  refine ⟨i, j, fun k => ⟨lo k, hi k⟩, ?_⟩
  rw [scalar]
  exact (scalar_closure_full_interval_iff antipodalScores baseWeights payoff weights_pos
    Finset.univ cover (fun k _ => antipodal_every_group_exposed k) (payoff i) (payoff j)
    (lo j) lo hi).mpr ⟨⟨i, Finset.mem_univ i, rfl⟩, ⟨j, Finset.mem_univ j, rfl⟩⟩

theorem antipodal_equal_pair_products (q : ℝ × ℝ) :
    antipodalProbability q 0 * antipodalProbability q 1 =
      antipodalProbability q 2 * antipodalProbability q 3 := by
  simp only [antipodalProbability, probability, scoreMass, baseWeights, one_mul,
    score_0, score_1, score_2, score_3, div_mul_div_comm, ← Real.exp_add, add_neg_cancel,
    Real.exp_zero]

theorem antipodal_joint_coordinates (q : ℝ × ℝ) :
    jointWrite q =
      (antipodalProbability q 0 + antipodalProbability q 1,
        antipodalProbability q 2 - antipodalProbability q 3) := by
  apply Prod.ext <;>
    simp only [jointWrite, fixedWrite, write, Fin.sum_univ_four, value_0, value_1,
      value_2, value_3, Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd,
      smul_eq_mul, mul_zero, mul_one, add_zero, zero_add, mul_neg, antipodalProbability,
      sub_eq_add_neg]

private theorem antipodal_total (q : ℝ × ℝ) :
    antipodalProbability q 0 + antipodalProbability q 1 +
      antipodalProbability q 2 + antipodalProbability q 3 = 1 := by
  simpa only [antipodalProbability, Fin.sum_univ_four] using
    sum_probability baseWeights (fun i => antipodalScores i q) weights_pos

theorem antipodal_joint_gap_identity (q : ℝ × ℝ) :
    2 * (jointWrite q).1 - 1 + (jointWrite q).2 ^ 2 =
      (antipodalProbability q 0 - antipodalProbability q 1) ^ 2 := by
  let p := antipodalProbability q
  have total := antipodal_total q
  have sumSq : (p 2 + p 3) ^ 2 = (1 - (p 0 + p 1)) ^ 2 := by
    rw [show p 2 + p 3 = 1 - (p 0 + p 1) by
      change p 0 + p 1 + p 2 + p 3 = 1 at total
      linarith only [total]]
  have pairProduct := antipodal_equal_pair_products q
  change p 0 * p 1 = p 2 * p 3 at pairProduct
  rw [antipodal_joint_coordinates]
  change 2 * (p 0 + p 1) - 1 + (p 2 - p 3) ^ 2 = (p 0 - p 1) ^ 2
  nlinarith only [sumSq, pairProduct]

private theorem joint_l1_floor_each_query (q : ℝ × ℝ) :
    1 / 2 ≤ |(jointWrite q).1| + |(jointWrite q).2| := by
  let p := antipodalProbability q
  have pp (i : Fin 4) : 0 ≤ p i :=
    (positive_probability baseWeights (fun j => antipodalScores j q) weights_pos i).le
  have total : p 0 + p 1 + p 2 + p 3 = 1 := antipodal_total q
  have magnitude : |p 2 - p 3| ≤ 1 := by
    apply abs_le.mpr
    constructor <;> linarith only [total, pp 0, pp 1, pp 2, pp 3]
  have square : (p 2 - p 3) ^ 2 ≤ |p 2 - p 3| := by
    rw [← sq_abs]
    nlinarith only [mul_nonneg (abs_nonneg (p 2 - p 3)) (sub_nonneg.mpr magnitude)]
  have invariant : 0 ≤ 2 * (p 0 + p 1) - 1 + (p 2 - p 3) ^ 2 := by
    have bound : 0 ≤ 2 * (jointWrite q).1 - 1 + (jointWrite q).2 ^ 2 := by
      rw [antipodal_joint_gap_identity]
      exact sq_nonneg _
    simpa only [antipodal_joint_coordinates] using bound
  rw [antipodal_joint_coordinates]
  change 1 / 2 ≤ |p 0 + p 1| + |p 2 - p 3|
  rw [abs_of_nonneg (add_nonneg (pp 0) (pp 1))]
  linarith only [invariant, square, abs_nonneg (p 2 - p 3)]

theorem antipodal_joint_closure_l1_floor :
    ∀ z ∈ closure (Set.range jointWrite), 1 / 2 ≤ |z.1| + |z.2| := by
  have closed : IsClosed {z : ℝ × ℝ | 1 / 2 ≤ |z.1| + |z.2|} :=
    isClosed_le continuous_const ((continuous_abs.comp continuous_fst).add
      (continuous_abs.comp continuous_snd))
  apply closure_minimal _ closed
  rintro z ⟨q, rfl⟩
  exact joint_l1_floor_each_query q

theorem antipodal_midpoint_floor_attained_at_zero :
    jointWrite 0 = (1 / 2, 0) := by
  have uniform (i : Fin 4) : antipodalProbability 0 i = 1 / 4 := by
    simp [antipodalProbability, probability, normalizer, scoreMass, baseWeights]
  rw [antipodal_joint_coordinates, uniform, uniform, uniform, uniform]
  norm_num

theorem antipodal_midpoint_in_convex_hull :
    (0, 0) ∈ convexHull ℝ (Set.range bankValues) := by
  have p : (0, 1) ∈ convexHull ℝ (Set.range bankValues) :=
    subset_convexHull ℝ _ ⟨2, value_2⟩
  have n : (0, -1) ∈ convexHull ℝ (Set.range bankValues) :=
    subset_convexHull ℝ _ ⟨3, value_3⟩
  have mixed := convex_convexHull ℝ (Set.range bankValues) p n
    (a := 1 / 2) (b := 1 / 2) (by norm_num) (by norm_num) (by norm_num)
  have eq : (1 / 2 : ℝ) • ((0, 1) : ℝ × ℝ) + (1 / 2 : ℝ) • (0, -1) = (0, 0) := by
    apply Prod.ext <;> norm_num [Prod.smul_fst, Prod.smul_snd, smul_eq_mul]
  rwa [eq] at mixed

theorem antipodal_midpoint_outside_joint_closure :
    ((0, 0) : ℝ × ℝ) ∉ closure (Set.range jointWrite) := by
  intro inside
  have bound := antipodal_joint_closure_l1_floor (0, 0) inside
  norm_num at bound

end KAM.ScalarJointCoverage
