import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
The trajectory analysis uses finite real inner-product spaces. The normalized
operator matrix can be regarded as one vector, with its Frobenius inner product.
The exact formulas below do not certify the conditioning of a floating-point
Gram matrix.
-/

namespace KAM.EarlyOperatorSpan

open scoped RealInnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Distance separates into a magnitude difference and an angular term. -/
theorem scale_angular_split (a b : E) :
    ‖a - b‖ ^ 2 = (‖a‖ - ‖b‖) ^ 2 + 2 * (‖a‖ * ‖b‖ - ⟪a, b⟫) := by
  rw [norm_sub_sq_real]
  ring

/-- Coordinates of the projection on unit, independent references solve the
2 by 2 Gram equations. `c` is the shared inner product of the references. -/
theorem gram_coefficients (c u v : ℝ) (invertible : 1 - c ^ 2 ≠ 0) :
    (u - c * v) / (1 - c ^ 2) + c * ((v - c * u) / (1 - c ^ 2)) = u ∧
    c * ((u - c * v) / (1 - c ^ 2)) + (v - c * u) / (1 - c ^ 2) = v := by
  constructor <;> field_simp [invertible] <;> ring

/-- The exact late chord residual after removing both early operator directions.
The two orthogonality equalities and the squared value characterize how much
late motion lies outside the early linear span. -/
theorem late_chord_residual (a b x : E) (unitA : ‖a‖ = 1) (unitB : ‖b‖ = 1)
    (invertible : 1 - ⟪a, b⟫ ^ 2 ≠ 0) :
    let c := ⟪a, b⟫
    let u := ⟪a, x⟫
    let v := ⟪b, x⟫
    let α := (u - c * v) / (1 - c ^ 2)
    let β := (v - c * u) / (1 - c ^ 2)
    let residual := x - (α • a + β • b)
    ⟪a, residual⟫ = 0 ∧ ⟪b, residual⟫ = 0 ∧
      ‖residual‖ ^ 2 = ‖x‖ ^ 2 - (u ^ 2 - 2 * c * u * v + v ^ 2) / (1 - c ^ 2) := by
  dsimp only
  let c := ⟪a, b⟫
  let u := ⟪a, x⟫
  let v := ⟪b, x⟫
  let α := (u - c * v) / (1 - c ^ 2)
  let β := (v - c * u) / (1 - c ^ 2)
  let p := α • a + β • b
  have d : 1 - c ^ 2 ≠ 0 := invertible
  have equations : α + c * β = u ∧ c * α + β = v := gram_coefficients c u v d
  have ap : ⟪a, p⟫ = u := by
    unfold p
    rw [inner_add_right, real_inner_smul_right, real_inner_smul_right, real_inner_self_eq_norm_sq,
      unitA, one_pow, mul_one]
    simpa only [c, mul_comm β] using equations.1
  have bp : ⟪b, p⟫ = v := by
    unfold p
    rw [inner_add_right, real_inner_smul_right, real_inner_smul_right, real_inner_self_eq_norm_sq,
      unitB, one_pow, mul_one, real_inner_comm a b]
    simpa only [c, mul_comm α] using equations.2
  change ⟪a, x - p⟫ = 0 ∧ ⟪b, x - p⟫ = 0 ∧ _
  refine ⟨by rw [inner_sub_right, ap]; exact sub_self u,
    by rw [inner_sub_right, bp]; exact sub_self v, ?_⟩
  have px : ⟪p, x⟫ = α * u + β * v := by
    unfold p
    rw [inner_add_left, real_inner_smul_left, real_inner_smul_left]
  have pp : ‖p‖ ^ 2 = α * u + β * v := by
    rw [← real_inner_self_eq_norm_sq]
    conv_lhs =>
      arg 3
      change α • a + β • b
    rw [inner_add_left, real_inner_smul_left, real_inner_smul_left, ap, bp]
  change ‖x - p‖ ^ 2 = ‖x‖ ^ 2 - (u ^ 2 - 2 * c * u * v + v ^ 2) / (1 - c ^ 2)
  rw [norm_sub_sq_real, real_inner_comm p x, px, pp]
  dsimp [α, β]
  field_simp [d]
  ring

#print axioms scale_angular_split
#print axioms gram_coefficients
#print axioms late_chord_residual

end KAM.EarlyOperatorSpan
