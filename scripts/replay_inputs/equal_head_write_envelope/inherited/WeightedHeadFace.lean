import AntipodalGap

namespace KAM.WeightedHeadFace

open KAM.ExposedKeyWrite KAM.ScalarJointCoverage
open Set
open scoped BigOperators

variable {ι : Type*} [Fintype ι]

def signedCorner (positive : Bool) : ℝ := if positive then 1 else -1

noncomputable def cornerValue (weights : ι → ℝ) (signs : ι → Bool) : ℝ :=
  ∑ i, weights i * signedCorner (signs i)

noncomputable def weightedWrite (weights : ι → ℝ) (writes : ι → ℝ × ℝ) : ℝ × ℝ :=
  (∑ i, weights i * (writes i).1, ∑ i, weights i * (writes i).2)

noncomputable def mixedWrite (weights : ι → ℝ) (queries : ι → ℝ × ℝ) : ℝ × ℝ :=
  weightedWrite weights (fun i => jointWrite (queries i))

theorem jointWrite_near_signed_corner (q : ℝ × ℝ) :
    ∃ sign : Bool, |(jointWrite q).2 - signedCorner sign| ≤ 2 * (jointWrite q).1 := by
  let p := antipodalProbability q
  have pp (i : Fin 4) : 0 ≤ p i :=
    (positive_probability baseWeights (fun j => antipodalScores j q)
      (fun j => by norm_num [baseWeights]) i).le
  have total : p 0 + p 1 + p 2 + p 3 = 1 := by
    simpa only [p, antipodalProbability, Fin.sum_univ_four] using
      sum_probability baseWeights (fun j => antipodalScores j q)
        (fun j => by norm_num [baseWeights])
  have bound : |(jointWrite q).2| ≤ 1 := by
    rw [antipodal_joint_coordinates]
    change |p 2 - p 3| ≤ 1
    exact abs_le.mpr ⟨by linarith only [total, pp 0, pp 1, pp 2, pp 3],
      by linarith only [total, pp 0, pp 1, pp 2, pp 3]⟩
  let b := (jointWrite q).2
  have square : b ^ 2 ≤ |b| := by
    rw [← sq_abs]
    nlinarith only [mul_nonneg (abs_nonneg b) (sub_nonneg.mpr bound)]
  have invariant : 0 ≤ 2 * (jointWrite q).1 - 1 + b ^ 2 := by
    rw [show b = (jointWrite q).2 by rfl, antipodal_joint_gap_identity]
    exact sq_nonneg _
  have tight : 1 - |b| ≤ 2 * (jointWrite q).1 := by
    linarith only [square, invariant]
  by_cases hb : 0 ≤ b
  · use true
    change |b - 1| ≤ 2 * (jointWrite q).1
    rw [abs_of_nonneg hb] at tight bound
    rw [abs_of_nonpos (sub_nonpos.mpr bound)]
    linarith only [tight]
  · use false
    change |b - -1| ≤ 2 * (jointWrite q).1
    rw [abs_of_neg (lt_of_not_ge hb)] at tight bound
    rw [abs_of_nonneg (by linarith only [bound] : 0 ≤ b - -1)]
    linarith only [tight]

theorem mixedWrite_near_corner (weights : ι → ℝ) (hw : ∀ i, 0 ≤ weights i)
    (queries : ι → ℝ × ℝ) :
    ∃ signs : ι → Bool,
      |(mixedWrite weights queries).2 - cornerValue weights signs| ≤
        2 * (mixedWrite weights queries).1 := by
  classical
  choose signs hsigns using fun i => jointWrite_near_signed_corner (queries i)
  refine ⟨signs, ?_⟩
  change |(∑ i, weights i * (jointWrite (queries i)).2) -
    (∑ i, weights i * signedCorner (signs i))| ≤
      2 * ∑ i, weights i * (jointWrite (queries i)).1
  rw [← Finset.sum_sub_distrib, Finset.mul_sum]
  calc
    |∑ i, (weights i * (jointWrite (queries i)).2 - weights i * signedCorner (signs i))| ≤
        ∑ i, |weights i * (jointWrite (queries i)).2 -
          weights i * signedCorner (signs i)| := by
          exact Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ i, 2 * (weights i * (jointWrite (queries i)).1) := by
      apply Finset.sum_le_sum
      intro i _
      rw [← mul_sub, abs_mul, abs_of_nonneg (hw i)]
      calc
        weights i * |(jointWrite (queries i)).2 - signedCorner (signs i)| ≤
            weights i * (2 * (jointWrite (queries i)).1) :=
          mul_le_mul_of_nonneg_left (hsigns i) (hw i)
        _ = 2 * (weights i * (jointWrite (queries i)).1) := by ring

theorem mixedClosure_near_corner (weights : ι → ℝ) (hw : ∀ i, 0 ≤ weights i) :
    ∀ z ∈ closure (range (mixedWrite weights)), ∃ signs : ι → Bool,
      |z.2 - cornerValue weights signs| ≤ 2 * z.1 := by
  classical
  let tube (signs : ι → Bool) : Set (ℝ × ℝ) :=
    {z | |z.2 - cornerValue weights signs| ≤ 2 * z.1}
  have closed (signs : ι → Bool) : IsClosed (tube signs) :=
    isClosed_le (continuous_abs.comp (continuous_snd.sub continuous_const))
      (continuous_const.mul continuous_fst)
  have hclosed : IsClosed (⋃ signs, tube signs) := isClosed_iUnion_of_finite closed
  have contain : range (mixedWrite weights) ⊆ ⋃ signs, tube signs := by
    rintro _ ⟨queries, rfl⟩
    obtain ⟨signs, inequality⟩ := mixedWrite_near_corner weights hw queries
    exact mem_iUnion.mpr ⟨signs, inequality⟩
  intro z zIn
  show ∃ signs, z ∈ tube signs
  exact (mem_iUnion (s := tube)).mp (closure_minimal contain hclosed zIn)

theorem independent_limits_in_mixedClosure (weights : ι → ℝ) (writes : ι → ℝ × ℝ)
    (hwrites : ∀ i, writes i ∈ closure (range jointWrite)) :
    weightedWrite weights writes ∈ closure (range (mixedWrite weights)) := by
  let productBank : Set (ι → ℝ × ℝ) := univ.pi (fun _ => range jointWrite)
  have inProduct : writes ∈ closure productBank := by
    exact mem_closure_pi.mpr fun i _ => hwrites i
  have continuousMixture : Continuous (weightedWrite weights) := by
    unfold weightedWrite
    refine Continuous.prodMk ?_ ?_
    · exact continuous_finset_sum _ fun i _ => continuous_const.mul
        (continuous_fst.comp (continuous_apply i))
    · exact continuous_finset_sum _ fun i _ => continuous_const.mul
        (continuous_snd.comp (continuous_apply i))
  have subset : weightedWrite weights '' productBank ⊆ range (mixedWrite weights) := by
    rintro _ ⟨ys, hy, rfl⟩
    have pointwise (i : ι) : ∃ q, jointWrite q = ys i := hy i (mem_univ _)
    choose queries hq using pointwise
    refine ⟨queries, ?_⟩
    unfold mixedWrite
    rw [funext hq]
  apply closure_mono subset
  exact image_closure_subset_closure_image continuousMixture ⟨writes, inProduct, rfl⟩

private theorem signedCorner_in_jointClosure (sign : Bool) :
    (0, signedCorner sign) ∈ closure (range jointWrite) := by
  cases sign
  · have limit := antipodal_all_payoffs_in_joint_closure 3
    exact limit
  · have limit := antipodal_all_payoffs_in_joint_closure 2
    exact limit

theorem mixedClosure_on_edge_iff (weights : ι → ℝ) (hw : ∀ i, 0 ≤ weights i) (b : ℝ) :
    ((0, b) : ℝ × ℝ) ∈ closure (range (mixedWrite weights)) ↔
      ∃ signs : ι → Bool, b = cornerValue weights signs := by
  constructor
  · intro inside
    obtain ⟨signs, near⟩ := mixedClosure_near_corner weights hw (0, b) inside
    have zero : b - cornerValue weights signs = 0 := by
      simpa only [Prod.fst, Prod.snd, mul_zero, abs_nonpos_iff] using near
    exact ⟨signs, sub_eq_zero.mp zero⟩
  · rintro ⟨signs, rfl⟩
    have limit := independent_limits_in_mixedClosure weights
      (fun i => (0, signedCorner (signs i))) (fun i => signedCorner_in_jointClosure (signs i))
    simpa [weightedWrite, cornerValue] using limit

noncomputable def equalTwoWeights (_ : Fin 2) : ℝ := 1 / 2

private theorem two_equal_corners (signs : Fin 2 → Bool) :
    cornerValue equalTwoWeights signs = -1 ∨ cornerValue equalTwoWeights signs = 0 ∨
      cornerValue equalTwoWeights signs = 1 := by
  rcases Bool.eq_false_or_eq_true (signs 0) with first | first <;>
    rcases Bool.eq_false_or_eq_true (signs 1) with second | second <;>
    norm_num [cornerValue, Fin.sum_univ_two, equalTwoWeights, signedCorner, first, second]

theorem two_equal_heads_edge (b : ℝ) :
    ((0, b) : ℝ × ℝ) ∈ closure (range (mixedWrite equalTwoWeights)) ↔
      b = -1 ∨ b = 0 ∨ b = 1 := by
  rw [mixedClosure_on_edge_iff equalTwoWeights (fun _ => by norm_num [equalTwoWeights])]
  constructor
  · rintro ⟨signs, rfl⟩
    exact two_equal_corners signs
  · rintro (rfl | rfl | rfl)
    · exact ⟨fun _ => false, by norm_num [cornerValue, Fin.sum_univ_two, equalTwoWeights, signedCorner]⟩
    · exact ⟨![false, true], by norm_num [cornerValue, Fin.sum_univ_two, equalTwoWeights, signedCorner]⟩
    · exact ⟨fun _ => true, by norm_num [cornerValue, Fin.sum_univ_two, equalTwoWeights, signedCorner]⟩

theorem two_equal_heads_gap_floor (z : ℝ × ℝ)
    (hz : z ∈ closure (range (mixedWrite equalTwoWeights))) :
    1 / 4 ≤ |z.1| + |z.2 - 1 / 2| := by
  obtain ⟨signs, near⟩ :=
    mixedClosure_near_corner equalTwoWeights (fun _ => by norm_num [equalTwoWeights]) z hz
  have sNonneg : 0 ≤ z.1 := by linarith only [near, abs_nonneg (z.2 - cornerValue equalTwoWeights signs)]
  have gridDistance : 1 / 2 ≤ |(1 / 2 : ℝ) - cornerValue equalTwoWeights signs| := by
    rcases two_equal_corners signs with h | h | h
    · rw [h, abs_of_nonneg] <;> norm_num
    · rw [h, abs_of_nonneg] <;> norm_num
    · rw [h, abs_of_nonpos] <;> norm_num
  have sumDistance : |(1 / 2 : ℝ) - cornerValue equalTwoWeights signs| ≤
      |z.2 - 1 / 2| + |z.2 - cornerValue equalTwoWeights signs| := by
    simpa only [abs_sub_comm (1 / 2 : ℝ) z.2] using
      abs_sub_le (1 / 2 : ℝ) z.2 (cornerValue equalTwoWeights signs)
  rw [abs_of_nonneg sNonneg]
  linarith only [gridDistance, sumDistance, near, abs_nonneg (z.2 - 1 / 2)]

theorem two_equal_heads_gap_attained :
    ∃ z ∈ closure (range (mixedWrite equalTwoWeights)),
      |z.1| + |z.2 - 1 / 2| = 1 / 4 := by
  let writes : Fin 2 → ℝ × ℝ := ![(1 / 2, 0), (0, 1)]
  have limits (i : Fin 2) : writes i ∈ closure (range jointWrite) := by
    fin_cases i
    · apply subset_closure
      exact ⟨0, antipodal_midpoint_floor_attained_at_zero⟩
    · exact signedCorner_in_jointClosure true
  refine ⟨weightedWrite equalTwoWeights writes,
    independent_limits_in_mixedClosure equalTwoWeights writes limits, ?_⟩
  norm_num [weightedWrite, equalTwoWeights, writes, Fin.sum_univ_two]

theorem two_mixtures_cover_edge_with_varying_weights (b : ℝ) (lo : -1 ≤ b) (hi : b ≤ 1) :
    ∃ weights : Fin 2 → ℝ,
      (∀ i, 0 ≤ weights i) ∧ (∑ i, weights i) = 1 ∧
        ((0, b) : ℝ × ℝ) ∈ closure (range (mixedWrite weights)) := by
  let weights : Fin 2 → ℝ := ![(1 + b) / 2, (1 - b) / 2]
  have hw (i : Fin 2) : 0 ≤ weights i := by
    fin_cases i
    · change 0 ≤ (1 + b) / 2
      linarith only [lo]
    · change 0 ≤ (1 - b) / 2
      linarith only [hi]
  refine ⟨weights, hw, ?_, (mixedClosure_on_edge_iff weights hw b).mpr ⟨![true, false], ?_⟩⟩
  · simp only [weights, Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one]
    ring
  · norm_num [weights, cornerValue, Fin.sum_univ_two, signedCorner]
    ring

end KAM.WeightedHeadFace
