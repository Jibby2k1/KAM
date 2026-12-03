import WeightedHeadFace
import Mathlib.Analysis.SpecialFunctions.Log.Basic

namespace KAM.EqualHeadEnvelope

open KAM.ExposedKeyWrite KAM.ScalarJointCoverage KAM.WeightedHeadFace
open Set

private theorem antipodal_total (q : ℝ × ℝ) :
    antipodalProbability q 0 + antipodalProbability q 1 +
      antipodalProbability q 2 + antipodalProbability q 3 = 1 := by
  simpa only [antipodalProbability, Fin.sum_univ_four] using
    sum_probability baseWeights (fun i => antipodalScores i q)
      (fun i => by norm_num [baseWeights])

private theorem antipodal_pos (q : ℝ × ℝ) (i : Fin 4) :
    0 < antipodalProbability q i :=
  positive_probability baseWeights _ (fun i => by norm_num [baseWeights]) i

private theorem jointWrite_cap_strict (q : ℝ × ℝ) :
    (jointWrite q).1 < 1 - |(jointWrite q).2| := by
  rw [antipodal_joint_coordinates]
  have total := antipodal_total q
  have p2 := antipodal_pos q 2
  have p3 := antipodal_pos q 3
  rcases le_or_gt (antipodalProbability q 3) (antipodalProbability q 2) with h | h
  · rw [abs_of_nonneg (sub_nonneg.mpr h)]
    linarith only [total, p3]
  · rw [abs_of_nonpos (sub_nonpos.mpr h.le)]
    linarith only [total, p2]

private theorem head_exact_row {a b c d : ℝ} (pa : 0 < a) (pb : 0 < b)
    (pc : 0 < c) (hsum : a + b + c + d = 1) (hprod : a * b = c * d) :
    ∃ q, jointWrite q = (a + b, c - d) := by
  let m := Real.sqrt (a * b)
  have mPos : 0 < m := Real.sqrt_pos.2 (mul_pos pa pb)
  have mSq : m ^ 2 = a * b := Real.sq_sqrt (mul_nonneg pa.le pb.le)
  let q : ℝ × ℝ := (Real.log (a / m), Real.log (c / m))
  have h0 : Real.exp q.1 = a / m := Real.exp_log (div_pos pa mPos)
  have h2 : Real.exp q.2 = c / m := Real.exp_log (div_pos pc mPos)
  have h1 : Real.exp (-q.1) = b / m := by
    rw [Real.exp_neg, h0]
    field_simp [ne_of_gt pa, ne_of_gt mPos]
    nlinarith only [mSq]
  have h3 : Real.exp (-q.2) = d / m := by
    rw [Real.exp_neg, h2]
    field_simp [ne_of_gt pc, ne_of_gt mPos]
    nlinarith only [mSq, hprod]
  have s0 : antipodalScores 0 q = q.1 := rfl
  have s1 : antipodalScores 1 q = -q.1 := rfl
  have s2 : antipodalScores 2 q = q.2 := rfl
  have s3 : antipodalScores 3 q = -q.2 := rfl
  have normal : normalizer baseWeights (fun i => antipodalScores i q) = 1 / m := by
    unfold normalizer
    rw [Fin.sum_univ_four]
    simp only [scoreMass, baseWeights, one_mul, s0, s1, s2, s3]
    rw [h0, h1, h2, h3, ← add_div, ← add_div, ← add_div, hsum]
  refine ⟨q, ?_⟩
  rw [antipodal_joint_coordinates]
  simp only [antipodalProbability, probability, normal, scoreMass, baseWeights, one_mul, s0, s1, s2, s3]
  rw [h0, h1, h2, h3]
  apply Prod.ext <;> change _ = _ <;> field_simp [ne_of_gt mPos]

theorem one_head_exact_image (s b : ℝ) :
    ((s, b) : ℝ × ℝ) ∈ range jointWrite ↔
      |b| < 1 ∧ (1 - b ^ 2) / 2 ≤ s ∧ s < 1 - |b| := by
  constructor
  · rintro ⟨q, hq⟩
    have h : 0 ≤ 2 * (jointWrite q).1 - 1 + (jointWrite q).2 ^ 2 := by
      rw [antipodal_joint_gap_identity]
      exact sq_nonneg _
    have hi := jointWrite_cap_strict q
    have sPos : 0 < (jointWrite q).1 := by
      rw [antipodal_joint_coordinates]
      exact add_pos (antipodal_pos q 0) (antipodal_pos q 1)
    rw [hq] at h hi sPos
    exact ⟨by linarith only [hi, sPos], by linarith only [h], hi⟩
  · rintro ⟨bBound, lo, hi⟩
    have bSq : b ^ 2 < 1 := by
      rw [← sq_abs]
      nlinarith only [mul_pos (sub_pos.mpr bBound)
        (show (0 : ℝ) < 1 + |b| by positivity)]
    have sPos : 0 < s := by linarith only [lo, bSq]
    have sl : 0 ≤ 2 * s - 1 + b ^ 2 := by linarith only [lo]
    let c := Real.sqrt (2 * s - 1 + b ^ 2)
    have cNonneg : 0 ≤ c := Real.sqrt_nonneg _
    have cSquare : c ^ 2 = 2 * s - 1 + b ^ 2 := Real.sq_sqrt sl
    have minus : 0 < 1 - s - b := by linarith only [hi, le_abs_self b]
    have plus : 0 < 1 - s + b := by linarith only [hi, neg_abs_le b]
    have cLt : c < s := by
      by_contra! hc
      nlinarith only [mul_pos minus plus, mul_nonneg (sub_nonneg.mpr hc)
        (add_nonneg cNonneg sPos.le), cSquare]
    obtain ⟨q, hq⟩ := head_exact_row (a := (s + c) / 2) (b := (s - c) / 2)
      (c := (1 - s + b) / 2) (d := (1 - s - b) / 2)
      (by positivity) (by linarith only [cLt]) (by positivity)
      (by ring) (by nlinarith only [cSquare])
    exact ⟨q, by simpa using hq.trans (Prod.ext (by dsimp; ring) (by dsimp; ring))⟩

theorem one_head_exact_closure (s b : ℝ) :
    ((s, b) : ℝ × ℝ) ∈ closure (range jointWrite) ↔
      |b| ≤ 1 ∧ (1 - b ^ 2) / 2 ≤ s ∧ s ≤ 1 - |b| := by
  let region : Set (ℝ × ℝ) := {z | |z.2| ≤ 1 ∧ (1 - z.2 ^ 2) / 2 ≤ z.1 ∧ z.1 ≤ 1 - |z.2|}
  have closed : IsClosed region :=
    (isClosed_le (continuous_abs.comp continuous_snd) continuous_const).inter
      ((isClosed_le ((continuous_const.sub (continuous_snd.pow 2)).div_const 2) continuous_fst).inter
        (isClosed_le continuous_fst (continuous_const.sub (continuous_abs.comp continuous_snd))))
  constructor
  · apply closure_minimal _ closed
    intro z inside
    obtain ⟨hb, lo, hi⟩ := (one_head_exact_image z.1 z.2).mp inside
    exact ⟨hb.le, lo, hi.le⟩
  · rintro ⟨hb, lo, hi⟩
    rcases lt_or_eq_of_le hb with interior | endpoint
    · have hgap : (1 - b ^ 2) / 2 < 1 - |b| := by
        rw [← sq_abs]
        nlinarith only [sq_pos_of_pos (sub_pos.mpr interior)]
      have continuousLine : Continuous (fun x : ℝ => ((x, b) : ℝ × ℝ)) :=
        continuous_id.prodMk continuous_const
      have hsubset : (fun x : ℝ => ((x, b) : ℝ × ℝ)) '' Ioo ((1 - b ^ 2) / 2) (1 - |b|) ⊆
          range jointWrite := by
        rintro _ ⟨x, hx, rfl⟩
        exact (one_head_exact_image x b).mpr ⟨interior, hx.1.le, hx.2⟩
      have sIn : s ∈ closure (Ioo ((1 - b ^ 2) / 2) (1 - |b|)) := by
        rw [closure_Ioo hgap.ne]
        exact ⟨lo, hi⟩
      exact closure_mono hsubset (image_closure_subset_closure_image continuousLine ⟨s, sIn, rfl⟩)
    · have bsq : b ^ 2 = 1 := by rw [← sq_abs, endpoint, one_pow]
      have zero : s = 0 := by linarith only [lo, hi, bsq, endpoint]
      rcases le_or_gt 0 b with bp | bn
      · rw [abs_of_nonneg bp] at endpoint
        rw [zero, endpoint]
        exact antipodal_all_payoffs_in_joint_closure 2
      · rw [abs_of_neg bn] at endpoint
        have negOne : b = -1 := by linarith only [endpoint]
        rw [zero, negOne]
        exact antipodal_all_payoffs_in_joint_closure 3

def equalTwoFloor (b : ℝ) : ℝ := |b| * (1 - |b|)

private theorem two_write_bounds {s₀ s₁ b₀ b₁ : ℝ}
    (h₀ : |b₀| ≤ 1 ∧ (1 - b₀ ^ 2) / 2 ≤ s₀ ∧ s₀ ≤ 1 - |b₀|)
    (h₁ : |b₁| ≤ 1 ∧ (1 - b₁ ^ 2) / 2 ≤ s₁ ∧ s₁ ≤ 1 - |b₁|) :
    |(b₀ + b₁) / 2| ≤ 1 ∧ equalTwoFloor ((b₀ + b₁) / 2) ≤ (s₀ + s₁) / 2 ∧
      (s₀ + s₁) / 2 ≤ 1 - |(b₀ + b₁) / 2| := by
  have averageAbs : |(b₀ + b₁) / 2| ≤ (|b₀| + |b₁|) / 2 := by
    rw [abs_div, abs_of_pos (by norm_num : (0 : ℝ) < 2)]
    linarith only [abs_add_le b₀ b₁]
  refine ⟨by linarith only [averageAbs, h₀.1, h₁.1], ?_, ?_⟩
  · unfold equalTwoFloor
    rcases le_or_gt 0 ((b₀ + b₁) / 2) with pos | neg
    · rw [abs_of_nonneg pos]
      have bound₀ : 0 ≤ 1 - b₀ := by linarith only [le_abs_self b₀, h₀.1]
      have bound₁ : 0 ≤ 1 - b₁ := by linarith only [le_abs_self b₁, h₁.1]
      nlinarith only [mul_nonneg bound₀ bound₁, h₀.2.1, h₁.2.1]
    · rw [abs_of_neg neg]
      have bound₀ : 0 ≤ 1 + b₀ := by linarith only [neg_abs_le b₀, h₀.1]
      have bound₁ : 0 ≤ 1 + b₁ := by linarith only [neg_abs_le b₁, h₁.1]
      nlinarith only [mul_nonneg bound₀ bound₁, h₀.2.1, h₁.2.1]
  · linarith only [averageAbs, h₀.2.2, h₁.2.2]

private theorem border_split (s b : ℝ) (absB : |b| ≤ 1)
    (floor : equalTwoFloor b ≤ s) (under : s ≤ (1 - b ^ 2) / 2) :
    ∃ left right : ℝ, left + right = 2 * b ∧
      left ^ 2 + right ^ 2 = 2 - 4 * s ∧
      |left| ≤ 1 ∧ |right| ≤ 1 ∧
      (equalTwoFloor b < s → |left| < 1 ∧ |right| < 1) := by
  have rootSq : 0 ≤ 1 - b ^ 2 - 2 * s := by linarith only [under]
  let x := Real.sqrt (1 - b ^ 2 - 2 * s)
  have xNonneg : 0 ≤ x := Real.sqrt_nonneg _
  have xSq : x ^ 2 = 1 - b ^ 2 - 2 * s := Real.sq_sqrt rootSq
  have xCap : x ≤ 1 - |b| := by
    by_contra! tooLarge
    have positive : 0 < x + (1 - |b|) := by linarith only [tooLarge, absB]
    have contradiction := mul_pos (sub_pos.mpr tooLarge) positive
    unfold equalTwoFloor at floor
    nlinarith only [contradiction, sq_abs b, xSq, floor]
  have leftAbs : |b + x| ≤ |b| + x := by
    simpa only [abs_of_nonneg xNonneg] using abs_add_le b x
  have rightAbs : |b - x| ≤ |b| + x := by
    simpa only [sub_eq_add_neg, abs_neg, abs_of_nonneg xNonneg] using abs_add_le b (-x)
  refine ⟨b + x, b - x, by ring, by nlinarith only [xSq],
    leftAbs.trans (by linarith only [xCap]), rightAbs.trans (by linarith only [xCap]), ?_⟩
  intro strict
  have xStrict : x < 1 - |b| := by
    by_contra! tooLarge
    have h := mul_nonneg (sub_nonneg.mpr tooLarge)
      (add_nonneg xNonneg (sub_nonneg.mpr absB))
    unfold equalTwoFloor at strict
    nlinarith only [h, sq_abs b, xSq, strict]
  exact ⟨leftAbs.trans_lt (by linarith only [xStrict]),
    rightAbs.trans_lt (by linarith only [xStrict])⟩

private theorem equal_pair_coordinates (left right : ℝ × ℝ) :
    weightedWrite equalTwoWeights ![left, right] =
      ((left.1 + right.1) / 2, (left.2 + right.2) / 2) := by
  apply Prod.ext <;>
    simp only [weightedWrite, equalTwoWeights, Fin.sum_univ_two,
      Matrix.cons_val_zero, Matrix.cons_val_one] <;> ring

private theorem lower_at_fixed_value (b : ℝ) : (1 - b ^ 2) / 2 ≤ 1 - |b| := by
  nlinarith only [sq_abs b, sq_nonneg (1 - |b|)]

private theorem strictly_below_cap (b : ℝ) (hb : |b| < 1) :
    (1 - b ^ 2) / 2 < 1 - |b| := by
  nlinarith only [sq_abs b, sq_pos_of_pos (sub_pos.mpr hb)]

theorem two_equal_heads_exact_closure (s b : ℝ) :
    ((s, b) : ℝ × ℝ) ∈ closure (range (mixedWrite equalTwoWeights)) ↔
      |b| ≤ 1 ∧ equalTwoFloor b ≤ s ∧ s ≤ 1 - |b| := by
  let region : Set (ℝ × ℝ) := {z | |z.2| ≤ 1 ∧ equalTwoFloor z.2 ≤ z.1 ∧ z.1 ≤ 1 - |z.2|}
  have hc : Continuous (fun z : ℝ × ℝ => |z.2|) := continuous_abs.comp continuous_snd
  have closed : IsClosed region :=
    (isClosed_le hc continuous_const).inter
      ((isClosed_le (hc.mul (continuous_const.sub hc)) continuous_fst).inter
        (isClosed_le continuous_fst (continuous_const.sub hc)))
  constructor
  · apply closure_minimal _ closed
    rintro _ ⟨q, rfl⟩
    have individual (i : Fin 2) :=
      (one_head_exact_closure (jointWrite (q i)).1 (jointWrite (q i)).2).mp
        (subset_closure ⟨q i, rfl⟩)
    have both := two_write_bounds (individual 0) (individual 1)
    dsimp [region, mixedWrite, weightedWrite]
    rw [Fin.sum_univ_two, Fin.sum_univ_two]
    simp only [equalTwoWeights]
    convert both using 1 <;> ring_nf
  · rintro ⟨absB, floor, cap⟩
    by_cases same : (1 - b ^ 2) / 2 ≤ s
    · have common := (one_head_exact_closure s b).mpr ⟨absB, same, cap⟩
      have limit := independent_limits_in_mixedClosure equalTwoWeights (fun _ => (s, b))
        (fun _ => common)
      have eq : weightedWrite equalTwoWeights (fun _ => (s, b)) = (s, b) := by
        apply Prod.ext <;> simp only [weightedWrite, equalTwoWeights, Fin.sum_univ_two] <;> ring
      rwa [eq] at limit
    · obtain ⟨left, right, mass, squares, leftBound, rightBound, _⟩ :=
        border_split s b absB floor (lt_of_not_ge same).le
      have lowerWrite (v : ℝ) (hv : |v| ≤ 1) :
          (((1 - v ^ 2) / 2, v) : ℝ × ℝ) ∈ closure (range jointWrite) := by
        exact (one_head_exact_closure _ _).mpr ⟨hv, le_rfl, lower_at_fixed_value v⟩
      let writes : Fin 2 → ℝ × ℝ := ![((1 - left ^ 2) / 2, left), ((1 - right ^ 2) / 2, right)]
      have pointwise (i : Fin 2) : writes i ∈ closure (range jointWrite) := by
        fin_cases i
        · exact lowerWrite left leftBound
        · exact lowerWrite right rightBound
      have limit := independent_limits_in_mixedClosure equalTwoWeights writes pointwise
      have mixture : weightedWrite equalTwoWeights writes = (s, b) := by
        rw [show writes = _ by rfl, equal_pair_coordinates]
        apply Prod.ext
        · change ((1 - left ^ 2) / 2 + (1 - right ^ 2) / 2) / 2 = s
          linarith only [squares]
        · change (left + right) / 2 = b
          linarith only [mass]
      rwa [mixture] at limit

private theorem exact_pair_mixture {left right : ℝ × ℝ}
    (hLeft : left ∈ range jointWrite) (hRight : right ∈ range jointWrite) :
    (((left.1 + right.1) / 2, (left.2 + right.2) / 2) : ℝ × ℝ) ∈
      range (mixedWrite equalTwoWeights) := by
  obtain ⟨qLeft, qLeftEq⟩ := hLeft
  obtain ⟨qRight, qRightEq⟩ := hRight
  refine ⟨![qLeft, qRight], ?_⟩
  rw [← equal_pair_coordinates]
  unfold mixedWrite
  congr 1
  funext i
  fin_cases i
  · exact qLeftEq
  · exact qRightEq

private theorem strict_two_write_bounds {s₀ s₁ b₀ b₁ : ℝ}
    (h₀ : |b₀| < 1 ∧ (1 - b₀ ^ 2) / 2 ≤ s₀ ∧ s₀ < 1 - |b₀|)
    (h₁ : |b₁| < 1 ∧ (1 - b₁ ^ 2) / 2 ≤ s₁ ∧ s₁ < 1 - |b₁|) :
    |(b₀ + b₁) / 2| < 1 ∧ equalTwoFloor ((b₀ + b₁) / 2) < (s₀ + s₁) / 2 ∧
      (s₀ + s₁) / 2 < 1 - |(b₀ + b₁) / 2| := by
  have averageAbs : |(b₀ + b₁) / 2| ≤ (|b₀| + |b₁|) / 2 := by
    rw [abs_div, abs_of_pos (by norm_num : (0 : ℝ) < 2)]
    linarith only [abs_add_le b₀ b₁]
  refine ⟨by linarith only [averageAbs, h₀.1, h₁.1], ?_, ?_⟩
  · unfold equalTwoFloor
    rcases le_or_gt 0 ((b₀ + b₁) / 2) with pos | neg
    · rw [abs_of_nonneg pos]
      have bound₀ : 0 < 1 - b₀ := by linarith only [le_abs_self b₀, h₀.1]
      have bound₁ : 0 < 1 - b₁ := by linarith only [le_abs_self b₁, h₁.1]
      nlinarith only [mul_pos bound₀ bound₁, h₀.2.1, h₁.2.1]
    · rw [abs_of_neg neg]
      have bound₀ : 0 < 1 + b₀ := by linarith only [neg_abs_le b₀, h₀.1]
      have bound₁ : 0 < 1 + b₁ := by linarith only [neg_abs_le b₁, h₁.1]
      nlinarith only [mul_pos bound₀ bound₁, h₀.2.1, h₁.2.1]
  · linarith only [averageAbs, h₀.2.2, h₁.2.2]

theorem two_equal_heads_exact_image (s b : ℝ) :
    ((s, b) : ℝ × ℝ) ∈ range (mixedWrite equalTwoWeights) ↔
      |b| < 1 ∧ equalTwoFloor b < s ∧ s < 1 - |b| := by
  constructor
  · rintro ⟨q, hq⟩
    have individual (i : Fin 2) :=
      (one_head_exact_image (jointWrite (q i)).1 (jointWrite (q i)).2).mp ⟨q i, rfl⟩
    have both := strict_two_write_bounds (individual 0) (individual 1)
    have h : (jointWrite (q 0)).1 / 2 + (jointWrite (q 1)).1 / 2 = s ∧
        (jointWrite (q 0)).2 / 2 + (jointWrite (q 1)).2 / 2 = b := by
      constructor
      · have h := congrArg Prod.fst hq
        simpa only [mixedWrite, weightedWrite, Fin.sum_univ_two, equalTwoWeights, one_div,
          inv_mul_eq_div] using h
      · have h := congrArg Prod.snd hq
        simpa only [mixedWrite, weightedWrite, Fin.sum_univ_two, equalTwoWeights, one_div,
          inv_mul_eq_div] using h
    have hs : ((jointWrite (q 0)).1 + (jointWrite (q 1)).1) / 2 = s := by linarith only [h.1]
    have hb : ((jointWrite (q 0)).2 + (jointWrite (q 1)).2) / 2 = b := by linarith only [h.2]
    rwa [hs, hb] at both
  · rintro ⟨hb, floor, cap⟩
    by_cases same : (1 - b ^ 2) / 2 ≤ s
    · have common := (one_head_exact_image s b).mpr ⟨hb, same, cap⟩
      have paired := exact_pair_mixture common common
      have sEq : (s + s) / 2 = s := by ring
      have bEq : (b + b) / 2 = b := by ring
      simpa only [sEq, bEq] using paired
    · obtain ⟨left, right, mass, squares, _, _, strict⟩ :=
        border_split s b hb.le floor.le (lt_of_not_ge same).le
      obtain ⟨leftBound, rightBound⟩ := strict floor
      have lowerWrite (v : ℝ) (hv : |v| < 1) :
          (((1 - v ^ 2) / 2, v) : ℝ × ℝ) ∈ range jointWrite :=
        (one_head_exact_image _ _).mpr ⟨hv, le_rfl, strictly_below_cap v hv⟩
      have pair := exact_pair_mixture (lowerWrite left leftBound) (lowerWrite right rightBound)
      have newS : (((1 - left ^ 2) / 2 + (1 - right ^ 2) / 2) / 2) = s := by
        linarith only [squares]
      have newB : (left + right) / 2 = b := by linarith only [mass]
      simpa only [newS, newB] using pair

theorem equalTwoFloor_lipschitz (x y : ℝ) (hx : |x| ≤ 1) (hy : |y| ≤ 1) :
    |equalTwoFloor x - equalTwoFloor y| ≤ |x - y| := by
  have factor : equalTwoFloor x - equalTwoFloor y =
      (|x| - |y|) * (1 - |x| - |y|) := by
    unfold equalTwoFloor
    ring
  have productBound : |(1 - |x| - |y|)| ≤ 1 := by
    exact abs_le.mpr ⟨by linarith only [hx, hy], by linarith only [abs_nonneg x, abs_nonneg y]⟩
  rw [factor, abs_mul]
  exact (mul_le_of_le_one_right (abs_nonneg _) productBound).trans (abs_abs_sub_abs_le_abs_sub x y)

theorem two_equal_heads_vertical_gap (b : ℝ) (hb : |b| ≤ 1) :
    (∀ z ∈ closure (range (mixedWrite equalTwoWeights)),
      equalTwoFloor b ≤ |z.1| + |z.2 - b|) ∧
    (∃ z ∈ closure (range (mixedWrite equalTwoWeights)),
      |z.1| + |z.2 - b| = equalTwoFloor b) := by
  constructor
  · intro z hz
    obtain ⟨inside, floor, _⟩ := (two_equal_heads_exact_closure z.1 z.2).mp hz
    have gap : equalTwoFloor b - equalTwoFloor z.2 ≤ |z.2 - b| := by
      rw [abs_sub_comm z.2 b]
      exact (le_abs_self _).trans (equalTwoFloor_lipschitz b z.2 hb inside)
    linarith only [floor, gap, le_abs_self z.1]
  · have hfloor : 0 ≤ equalTwoFloor b :=
      mul_nonneg (abs_nonneg b) (sub_nonneg.mpr hb)
    have cap : equalTwoFloor b ≤ 1 - |b| := by
      unfold equalTwoFloor
      exact mul_le_of_le_one_left (sub_nonneg.mpr hb) hb
    refine ⟨(equalTwoFloor b, b), (two_equal_heads_exact_closure _ _).mpr ⟨hb, le_rfl, cap⟩, ?_⟩
    change |equalTwoFloor b| + |b - b| = equalTwoFloor b
    rw [abs_of_nonneg hfloor, sub_self, abs_zero, add_zero]

end KAM.EqualHeadEnvelope
