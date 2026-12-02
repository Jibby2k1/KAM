import Mathlib.Data.Finset.Lattice.Fold
import Mathlib.Data.Finset.Prod
import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace KAM.TwinSharedBias

variable {K : Type*}

/-- The first twin prefers the left member of each exclusive pair. -/
def firstMargin (s₁ bias : K → ℝ) (p : K × K) : ℝ :=
  (s₁ p.1 + bias p.1) - (s₁ p.2 + bias p.2)

/-- The second twin prefers the right member of the same pair. -/
def secondMargin (s₂ bias : K → ℝ) (p : K × K) : ℝ :=
  (s₂ p.2 + bias p.2) - (s₂ p.1 + bias p.1)

/-- Difference of the two query score fields, evaluated across one pair. -/
def directionalGap (s₁ s₂ : K → ℝ) (p : K × K) : ℝ :=
  (s₁ p.1 - s₂ p.1) - (s₁ p.2 - s₂ p.2)

/-- Center the two fields jointly, using one shared bias field for both queries. -/
noncomputable def midpointBias (s₁ s₂ : K → ℝ) (k : K) : ℝ := -(s₁ k + s₂ k) / 2

/-- A common key offset cannot change the sum of opposing margins. -/
theorem two_margins_sum (s₁ s₂ bias : K → ℝ) (p : K × K) :
    firstMargin s₁ bias p + secondMargin s₂ bias p = directionalGap s₁ s₂ p := by
  unfold firstMargin secondMargin directionalGap
  ring

/-- The same midpoint field splits every pair's directional gap exactly in half. -/
theorem midpoint_equalizes_every_pair (s₁ s₂ : K → ℝ) (p : K × K) :
    firstMargin s₁ (midpointBias s₁ s₂) p = directionalGap s₁ s₂ p / 2 ∧
    secondMargin s₂ (midpointBias s₁ s₂) p = directionalGap s₁ s₂ p / 2 := by
  constructor <;> simp only [firstMargin, secondMargin, midpointBias, directionalGap] <;> ring

/-- The per-pair worst margin cannot exceed half the directional gap. -/
theorem worst_pair_margin_le_half (s₁ s₂ bias : K → ℝ) (p : K × K) :
    min (firstMargin s₁ bias p) (secondMargin s₂ bias p) ≤ directionalGap s₁ s₂ p / 2 := by
  have hl := min_le_left (firstMargin s₁ bias p) (secondMargin s₂ bias p)
  have hr := min_le_right (firstMargin s₁ bias p) (secondMargin s₂ bias p)
  linarith [two_margins_sum s₁ s₂ bias p]

/-- Pointwise lower-margin feasibility over any pair relation, including empty relations. -/
theorem common_uniform_margin_iff (pairs : K × K → Prop) (s₁ s₂ : K → ℝ) (m : ℝ) :
    (∃ bias : K → ℝ, ∀ p, pairs p →
      m ≤ firstMargin s₁ bias p ∧ m ≤ secondMargin s₂ bias p) ↔
    ∀ p, pairs p → 2 * m ≤ directionalGap s₁ s₂ p := by
  constructor
  · rintro ⟨bias, lower⟩ p hp
    obtain ⟨hl, hr⟩ := lower p hp
    linarith [two_margins_sum s₁ s₂ bias p]
  · intro lower
    refine ⟨midpointBias s₁ s₂, ?_⟩
    intro p hp
    obtain ⟨hl, hr⟩ := midpoint_equalizes_every_pair s₁ s₂ p
    constructor <;> linarith [lower p hp]

/-- Strict wins on both twins are possible simultaneously exactly when all gaps are positive. -/
theorem common_strict_margin_iff (pairs : K × K → Prop) (s₁ s₂ : K → ℝ) :
    (∃ bias : K → ℝ, ∀ p, pairs p →
      0 < firstMargin s₁ bias p ∧ 0 < secondMargin s₂ bias p) ↔
    ∀ p, pairs p → 0 < directionalGap s₁ s₂ p := by
  constructor
  · rintro ⟨bias, positive⟩ p hp
    obtain ⟨hl, hr⟩ := positive p hp
    linarith [two_margins_sum s₁ s₂ bias p]
  · intro positive
    refine ⟨midpointBias s₁ s₂, ?_⟩
    intro p hp
    obtain ⟨hl, hr⟩ := midpoint_equalizes_every_pair s₁ s₂ p
    constructor <;> linarith [positive p hp]

/-- On the exact boundary, any two margins that meet the floor both tie at it. -/
theorem boundary_forces_both_equal (s₁ s₂ bias : K → ℝ) (p : K × K) (m : ℝ)
    (boundary : directionalGap s₁ s₂ p = 2 * m)
    (hl : m ≤ firstMargin s₁ bias p) (hr : m ≤ secondMargin s₂ bias p) :
    firstMargin s₁ bias p = m ∧ secondMargin s₂ bias p = m := by
  constructor <;> linarith [two_margins_sum s₁ s₂ bias p]

/-- If the directional gap is zero, a strict win in one direction forces a strict loss in the other. -/
theorem zero_gap_opposes_sign (s₁ s₂ bias : K → ℝ) (p : K × K)
    (boundary : directionalGap s₁ s₂ p = 0) :
    (0 < firstMargin s₁ bias p ↔ secondMargin s₂ bias p < 0) ∧
    (firstMargin s₁ bias p = 0 ↔ secondMargin s₂ bias p = 0) := by
  have total := two_margins_sum s₁ s₂ bias p
  constructor <;> constructor <;> intro h <;> linarith

/-- Smallest simultaneous directed margin in a nonempty finite comparison roster. -/
def worstMargin (pairs : Finset (K × K)) (nonempty : pairs.Nonempty) (s₁ s₂ bias : K → ℝ) : ℝ :=
  pairs.inf' nonempty (fun p => min (firstMargin s₁ bias p) (secondMargin s₂ bias p))

/-- Smallest directional difference on the same roster. -/
def minimumGap (pairs : Finset (K × K)) (nonempty : pairs.Nonempty) (s₁ s₂ : K → ℝ) : ℝ :=
  pairs.inf' nonempty (directionalGap s₁ s₂)

/-- All common biases obey the finite max-min ceiling. -/
theorem finite_optimum_upper (pairs : Finset (K × K)) (nonempty : pairs.Nonempty)
    (s₁ s₂ bias : K → ℝ) :
    worstMargin pairs nonempty s₁ s₂ bias ≤ minimumGap pairs nonempty s₁ s₂ / 2 := by
  obtain ⟨p, hp, least⟩ := Finset.exists_mem_eq_inf' nonempty (directionalGap s₁ s₂)
  apply le_trans (Finset.inf'_le _ hp)
  exact (worst_pair_margin_le_half s₁ s₂ bias p).trans (by rw [minimumGap, least])

/-- The midpoint attains the ceiling and is a constructive solution to the entire roster. -/
theorem finite_optimum_attained (pairs : Finset (K × K)) (nonempty : pairs.Nonempty)
    (s₁ s₂ : K → ℝ) :
    worstMargin pairs nonempty s₁ s₂ (midpointBias s₁ s₂) = minimumGap pairs nonempty s₁ s₂ / 2 := by
  apply le_antisymm (finite_optimum_upper pairs nonempty s₁ s₂ _)
  apply Finset.le_inf' nonempty
  intro p hp
  have least : minimumGap pairs nonempty s₁ s₂ ≤ directionalGap s₁ s₂ p := Finset.inf'_le _ hp
  obtain ⟨hl, hr⟩ := midpoint_equalizes_every_pair s₁ s₂ p
  apply le_min <;> linarith

/-- The numerical finite certificate includes its inclusive equality boundary. -/
theorem finite_uniform_floor_iff (pairs : Finset (K × K)) (nonempty : pairs.Nonempty)
    (s₁ s₂ : K → ℝ) (m : ℝ) :
    (∃ bias, m ≤ worstMargin pairs nonempty s₁ s₂ bias) ↔
    2 * m ≤ minimumGap pairs nonempty s₁ s₂ := by
  constructor
  · rintro ⟨bias, h⟩
    linarith [finite_optimum_upper pairs nonempty s₁ s₂ bias]
  · intro h
    exact ⟨midpointBias s₁ s₂, by linarith [finite_optimum_attained pairs nonempty s₁ s₂]⟩

/-- Strict positivity of the best finite worst margin is equivalent to a positive minimum gap. -/
theorem finite_strict_margin_iff (pairs : Finset (K × K)) (nonempty : pairs.Nonempty)
    (s₁ s₂ : K → ℝ) :
    (∃ bias, 0 < worstMargin pairs nonempty s₁ s₂ bias) ↔
    0 < minimumGap pairs nonempty s₁ s₂ := by
  constructor
  · rintro ⟨bias, h⟩
    linarith [finite_optimum_upper pairs nonempty s₁ s₂ bias]
  · intro h
    exact ⟨midpointBias s₁ s₂, by linarith [finite_optimum_attained pairs nonempty s₁ s₂]⟩

/-- On the complete cross-product, the weakest pair is attained by separate key extrema. -/
theorem product_minimum_gap (A B : Finset K) (fromA : A.Nonempty) (fromB : B.Nonempty)
    (s₁ s₂ : K → ℝ) :
    minimumGap (A ×ˢ B) (fromA.product fromB) s₁ s₂ =
      (A.inf' fromA (fun k => s₁ k - s₂ k)) - (B.sup' fromB (fun k => s₁ k - s₂ k)) := by
  let d := fun k => s₁ k - s₂ k
  obtain ⟨a, ha, least⟩ := Finset.exists_mem_eq_inf' fromA d
  obtain ⟨b, hb, greatest⟩ := Finset.exists_mem_eq_sup' fromB d
  apply le_antisymm
  · rw [least, greatest]
    have hab : (a, b) ∈ A ×ˢ B := Finset.mem_product.mpr ⟨ha, hb⟩
    exact Finset.inf'_le (directionalGap s₁ s₂) hab
  · apply Finset.le_inf'
    intro p hp
    obtain ⟨hleft, hright⟩ := Finset.mem_product.mp hp
    have lo : A.inf' fromA d ≤ d p.1 := Finset.inf'_le d hleft
    have hi : d p.2 ≤ B.sup' fromB d := Finset.le_sup' d hright
    change A.inf' fromA d - B.sup' fromB d ≤ d p.1 - d p.2
    exact sub_le_sub lo hi

section Bilinear

variable {E F : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [NormedAddCommGroup F] [InnerProductSpace ℝ F]

/-- The gap of two bilinear scores depends on both query and key displacements. -/
theorem bilinear_gap (T : E →ₗ[ℝ] F) (q₁ q₂ : F) (k₁ k₂ : E) :
    directionalGap (fun k => inner ℝ q₁ (T k)) (fun k => inner ℝ q₂ (T k)) (k₁, k₂) =
      inner ℝ (q₁ - q₂) (T (k₁ - k₂)) := by
  simp only [directionalGap, map_sub, inner_sub_left, inner_sub_right]

/-- Any stipulated operator bound gives an absolute directional-gap certificate. -/
theorem bilinear_operator_gap_bound (T : E →ₗ[ℝ] F) (C : ℝ)
    (operatorBound : ∀ x, ‖T x‖ ≤ C * ‖x‖) (q₁ q₂ : F) (k₁ k₂ : E) :
    |directionalGap (fun k => inner ℝ q₁ (T k)) (fun k => inner ℝ q₂ (T k)) (k₁, k₂)| ≤
      C * ‖q₁ - q₂‖ * ‖k₁ - k₂‖ := by
  rw [bilinear_gap]
  calc
    _ ≤ ‖q₁ - q₂‖ * ‖T (k₁ - k₂)‖ := abs_real_inner_le_norm _ _
    _ ≤ ‖q₁ - q₂‖ * (C * ‖k₁ - k₂‖) :=
      mul_le_mul_of_nonneg_left (operatorBound _) (norm_nonneg _)
    _ = _ := by ring

/-- An explicit rank-one map saturates the unit-operator bound on any nonzero pair. -/
theorem bilinear_unit_bound_sharp_single_pair (q : F) (k : E) (hq : q ≠ 0) (hk : k ≠ 0) :
    ∃ T : E →ₗ[ℝ] F, (∀ x, ‖T x‖ ≤ ‖x‖) ∧ inner ℝ q (T k) = ‖q‖ * ‖k‖ := by
  have qpos : 0 < ‖q‖ := norm_pos_iff.mpr hq
  have kpos : 0 < ‖k‖ := norm_pos_iff.mpr hk
  have denompos : 0 < ‖q‖ * ‖k‖ := mul_pos qpos kpos
  let T : E →ₗ[ℝ] F := {
    toFun := fun x => (inner ℝ k x / (‖q‖ * ‖k‖)) • q
    map_add' := by
      intro x y
      simp only [inner_add_right, add_div, add_smul]
    map_smul' := by
      intro a x
      change (inner ℝ k (a • x) / (‖q‖ * ‖k‖)) • q =
        a • ((inner ℝ k x / (‖q‖ * ‖k‖)) • q)
      rw [real_inner_smul_right, smul_smul, mul_div_assoc]
  }
  refine ⟨T, ?_, ?_⟩
  · intro x
    change ‖(inner ℝ k x / (‖q‖ * ‖k‖)) • q‖ ≤ ‖x‖
    rw [norm_smul, Real.norm_eq_abs, abs_div, abs_of_pos denompos, div_mul_eq_mul_div]
    apply (div_le_iff₀ denompos).mpr
    calc
      |inner ℝ k x| * ‖q‖ ≤ (‖k‖ * ‖x‖) * ‖q‖ :=
        mul_le_mul_of_nonneg_right (abs_real_inner_le_norm _ _) (norm_nonneg _)
      _ = ‖x‖ * (‖q‖ * ‖k‖) := by ring
  · change inner ℝ q ((inner ℝ k k / (‖q‖ * ‖k‖)) • q) = ‖q‖ * ‖k‖
    rw [real_inner_smul_right, real_inner_self_eq_norm_mul_norm, real_inner_self_eq_norm_mul_norm]
    field_simp [ne_of_gt qpos, ne_of_gt kpos]

end Bilinear

end KAM.TwinSharedBias
