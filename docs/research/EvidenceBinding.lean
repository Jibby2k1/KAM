import Mathlib.Data.Real.Basic
import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

namespace KAM.EvidenceBinding

open scoped BigOperators InnerProductSpace

/-- The interaction contrast cancels for every affine score on additive inputs. -/
theorem affine_contrast (c a b : ℝ) :
    (c + a + b) + (c - a - b) - (c + a - b) - (c - a + b) = 0 := by
  ring

/-- Four strict decisions on the checkerboard require a positive contrast. -/
theorem no_affine_binding (c a b : ℝ)
    (hpp : 0 < c + a + b) (hmm : 0 < c - a - b)
    (hpm : c + a - b < 0) (hmp : c - a + b < 0) : False := by
  linarith [affine_contrast c a b]

/-- The affine ceiling of three strict decisions is attained at c = -1, a = b = 1. -/
theorem affine_three_witness :
    (0 : ℝ) < -1 + 1 + 1 ∧ (-1 + 1 - 1 : ℝ) < 0 ∧ (-1 - 1 + 1 : ℝ) < 0 := by
  norm_num

/-- A signed margin of at least γ everywhere requires contrast at least 4γ. -/
theorem contrast_of_margin (pp mm pm mp γ : ℝ)
    (hpp : γ ≤ pp) (hmm : γ ≤ mm) (hpm : pm ≤ -γ) (hmp : mp ≤ -γ) :
    4 * γ ≤ pp + mm - pm - mp := by
  linarith

/-- Positive temperature and query rescaling preserve the decision. -/
theorem positive_scaling (m s : ℝ) (hs : 0 < s) :
    0 < s * m ↔ 0 < m := by
  constructor
  · intro h
    by_contra hn
    exact (not_lt_of_ge (mul_nonpos_of_nonneg_of_nonpos hs.le (le_of_not_gt hn))) h
  · exact mul_pos hs

/-- One nonlinear feature, paired with opposite fixed keys, represents the rule. -/
theorem product_margin (u v : ℝ) :
    (u * v) * (u * v - u * v * (-1)) = 2 * (u * v) ^ 2 := by
  ring

theorem product_strict (u v : ℝ) (h : u * v ≠ 0) :
    0 < (u * v) * (u * v - u * v * (-1)) := by
  rw [product_margin]
  exact mul_pos (by norm_num) (sq_pos_of_ne_zero h)

section SegmentGeometry

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

private theorem interpolate_lower (w a b : E) (offset bound t : ℝ)
    (ht : 0 ≤ t) (ht' : t ≤ 1) (ha : bound ≤ ⟪w, a⟫_ℝ + offset)
    (hb : bound ≤ ⟪w, b⟫_ℝ + offset) :
    bound ≤ ⟪w, (1 - t) • a + t • b⟫_ℝ + offset := by
  rw [inner_add_right, real_inner_smul_right, real_inner_smul_right]
  nlinarith [mul_le_mul_of_nonneg_left ha (sub_nonneg.mpr ht'),
    mul_le_mul_of_nonneg_left hb ht]

/-- The distance between the two label segments bounds the attainable affine margin. -/
theorem segment_margin_upper (w p₀ p₁ n₀ n₁ : E) (b γ t u : ℝ)
    (ht : 0 ≤ t) (ht' : t ≤ 1) (hu : 0 ≤ u) (hu' : u ≤ 1)
    (hp₀ : γ ≤ ⟪w, p₀⟫_ℝ + b) (hp₁ : γ ≤ ⟪w, p₁⟫_ℝ + b)
    (hn₀ : ⟪w, n₀⟫_ℝ + b ≤ -γ) (hn₁ : ⟪w, n₁⟫_ℝ + b ≤ -γ) :
    2 * γ ≤ ‖w‖ * ‖((1 - t) • p₀ + t • p₁) - ((1 - u) • n₀ + u • n₁)‖ := by
  have positive := interpolate_lower w p₀ p₁ b γ t ht ht' hp₀ hp₁
  have negative := interpolate_lower (-w) n₀ n₁ (-b) γ u hu hu'
    (by rw [inner_neg_left]; linarith) (by rw [inner_neg_left]; linarith)
  rw [inner_neg_left] at negative
  refine le_trans ?_ (real_inner_le_norm _ _)
  rw [inner_sub_right]
  linarith

/-- A supporting contact direction achieves the half-gap margin at the midpoint. -/
theorem supporting_midpoint_margin (w p n x y : E)
    (positive_support : ⟪w, p⟫_ℝ ≤ ⟪w, x⟫_ℝ)
    (negative_support : ⟪w, y⟫_ℝ ≤ ⟪w, n⟫_ℝ) :
    ⟪w, p - n⟫_ℝ / 2 ≤ ⟪w, x⟫_ℝ - (⟪w, p⟫_ℝ + ⟪w, n⟫_ℝ) / 2 ∧
    ⟪w, y⟫_ℝ - (⟪w, p⟫_ℝ + ⟪w, n⟫_ℝ) / 2 ≤ -(⟪w, p - n⟫_ℝ / 2) := by
  rw [inner_sub_right]
  constructor <;> linarith

end SegmentGeometry

noncomputable def pairedFeature {Q K : Type*} [Fintype Q] [Fintype K]
    (query : Q → ℝ) (keyDifference : K → ℝ) : EuclideanSpace ℝ (Q × K) :=
  WithLp.toLp 2 fun pair => query pair.1 * keyDifference pair.2

/-- The outer-product feature Gram entry is the product of two ordinary dot products. -/
theorem pairedFeature_inner {Q K : Type*} [Fintype Q] [Fintype K]
    (q₁ q₂ : Q → ℝ) (d₁ d₂ : K → ℝ) :
    ⟪pairedFeature q₁ d₁, pairedFeature q₂ d₂⟫_ℝ =
      (∑ i, q₁ i * q₂ i) * (∑ j, d₁ j * d₂ j) := by
  rw [PiLp.inner_apply, Fintype.sum_prod_type, Finset.sum_mul]
  apply Finset.sum_congr rfl
  intro i _
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro j _
  change ⟪q₁ i * d₁ j, q₂ i * d₂ j⟫_ℝ = (q₁ i * q₂ i) * (d₁ j * d₂ j)
  rw [RCLike.inner_apply, RCLike.conj_to_real]
  ring

/-- The bilinear Gram matrix is positive semidefinite before adding a ridge penalty. -/
theorem pairedFeature_gram_nonneg {I Q K : Type*} [Fintype Q] [Fintype K]
    (samples : Finset I) (query : I → Q → ℝ) (keyDifference : I → K → ℝ) (a : I → ℝ) :
    0 ≤ ∑ i ∈ samples, ∑ j ∈ samples, a i * a j *
      ((∑ x, query i x * query j x) * (∑ y, keyDifference i y * keyDifference j y)) := by
  let φ := fun i => pairedFeature (query i) (keyDifference i)
  let w : EuclideanSpace ℝ (Q × K) := ∑ i ∈ samples, a i • φ i
  calc
    0 ≤ ⟪w, w⟫_ℝ := real_inner_self_nonneg
    _ = _ := by
      unfold w
      rw [sum_inner]
      apply Finset.sum_congr rfl
      intro i _
      rw [real_inner_smul_left, inner_sum, Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro j _
      rw [real_inner_smul_right, mul_assoc]
      rw [← pairedFeature_inner]

/-- The joint mean and three orthogonal nuisance terms reconstruct aligned margins. -/
theorem aligned_quartet_expansion (a b c d : ℝ) :
    let j := (a+b+c+d)/4
    let r := (a+b-c-d)/4
    let s := (a-b+c-d)/4
    let u := (a-b-c+d)/4
    j+r+s+u = a ∧ j+r-s-u = b ∧ j-r+s-u = c ∧ j-r-s+u = d := by
  dsimp only
  exact ⟨by ring, by ring, by ring, by ring⟩

/-- The joint interaction must exceed the largest adverse nuisance to solve every view. -/
theorem complete_iff_joint_above_shortfall (j r s u : ℝ) :
    (0 < j+r+s+u ∧ 0 < j+r-s-u ∧ 0 < j-r+s-u ∧ 0 < j-r-s+u) ↔
      max (-r-s-u) (max (-r+s+u) (max (r-s+u) (r+s-u))) < j := by
  simp only [max_lt_iff]
  constructor <;> rintro ⟨h₁,h₂,h₃,h₄⟩ <;>
    exact ⟨by linarith, by linarith, by linarith, by linarith⟩

/-- A correction preserving the joint mean can solve every view exactly when the mean is positive. -/
theorem joint_preserving_repair_possible (a b c d : ℝ) :
    (∃ x y z w : ℝ, x+y+z+w = a+b+c+d ∧ 0 < x ∧ 0 < y ∧ 0 < z ∧ 0 < w) ↔
      0 < (a+b+c+d)/4 := by
  constructor
  · rintro ⟨x,y,z,w, h, hx, hy, hz, hw⟩
    linarith
  · intro h
    exact ⟨_,_,_,_,by ring,h,h,h,h⟩

/-- Per-view squared error already gives unit weight to within-quartet nuisance. -/
theorem quartet_squared_loss_decomposition (a b c d target : ℝ) :
    let joint := (a+b+c+d)/4
    ((a-target)^2+(b-target)^2+(c-target)^2+(d-target)^2)/4 =
      (joint-target)^2+((a-joint)^2+(b-joint)^2+(c-joint)^2+(d-joint)^2)/4 := by
  dsimp only
  ring

end KAM.EvidenceBinding
