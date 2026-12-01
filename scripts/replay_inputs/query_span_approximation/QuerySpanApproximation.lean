import QuerySpanIdentifiability
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.LinearCombination

/-!
Approximate agreement of two fixed linear query layers. The observed-span part
of the change is controlled by coefficients synthesizing the projected query.
A separate bound applies to the orthogonal residual.
-/

namespace KAM.QuerySpanApproximation

open scoped BigOperators InnerProductSpace
open Submodule
open KAM.QuerySpanIdentifiability (coord)

section FiniteSynthesis

variable {E F ι : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [NormedAddCommGroup F] [NormedSpace ℝ F]

/-- Apply the layer change to the projected query and the orthogonal residual separately. -/
theorem projected_decomposition (S : Submodule ℝ E) [S.HasOrthogonalProjection]
    (D : E →ₗ[ℝ] F) (rows : Finset ι) (fit : ι → E) (c : ι → ℝ) (q : E)
    (synthesis : S.starProjection q = ∑ i ∈ rows, c i • fit i) :
    D q = (∑ i ∈ rows, c i • D (fit i)) + D (q - S.starProjection q) := by
  conv_lhs => rw [← add_sub_cancel (S.starProjection q) q]
  rw [map_add, synthesis, map_sum]
  simp only [map_smul]

/-- The rowwise weighted bound with a budget that only concerns orthogonal residuals. -/
theorem projected_rowwise_bound (S : Submodule ℝ E) [S.HasOrthogonalProjection]
    (D : E →ₗ[ℝ] F) (rows : Finset ι) (fit : ι → E) (c : ι → ℝ) (q : E)
    (synthesis : S.starProjection q = ∑ i ∈ rows, c i • fit i) (B : ℝ)
    (residualBudget : ∀ u ∈ Sᗮ, ‖D u‖ ≤ B * ‖u‖) :
    ‖D q‖ ≤ (∑ i ∈ rows, |c i| * ‖D (fit i)‖) + B * ‖q - S.starProjection q‖ := by
  rw [projected_decomposition S D rows fit c q synthesis]
  have covered : ‖∑ i ∈ rows, c i • D (fit i)‖ ≤ ∑ i ∈ rows, |c i| * ‖D (fit i)‖ := by
    simpa only [norm_smul, Real.norm_eq_abs] using
      norm_sum_le rows (fun i => c i • D (fit i))
  have uncovered := residualBudget _ (S.sub_starProjection_mem_orthogonal q)
  exact (norm_add_le _ _).trans (add_le_add covered uncovered)

/-- Uniform fit error times coefficient ℓ¹ norm, plus the orthogonal residual term. -/
theorem projected_l1_bound (S : Submodule ℝ E) [S.HasOrthogonalProjection]
    (D : E →ₗ[ℝ] F) (rows : Finset ι) (fit : ι → E) (c : ι → ℝ) (q : E)
    (synthesis : S.starProjection q = ∑ i ∈ rows, c i • fit i)
    (ε B : ℝ) (rowBudget : ∀ i ∈ rows, ‖D (fit i)‖ ≤ ε)
    (residualBudget : ∀ u ∈ Sᗮ, ‖D u‖ ≤ B * ‖u‖) :
    ‖D q‖ ≤ ε * (∑ i ∈ rows, |c i|) + B * ‖q - S.starProjection q‖ := by
  refine (projected_rowwise_bound S D rows fit c q synthesis B residualBudget).trans ?_
  apply add_le_add_right
  rw [Finset.mul_sum]
  apply Finset.sum_le_sum
  intro i hi
  rw [mul_comm ε]
  exact mul_le_mul_of_nonneg_left (rowBudget i hi) (abs_nonneg _)

/-- The coefficient ℓ² norm times the observed error ℓ² norm, plus the residual term. -/
theorem projected_l2_bound (S : Submodule ℝ E) [S.HasOrthogonalProjection]
    (D : E →ₗ[ℝ] F) (rows : Finset ι) (fit : ι → E) (c : ι → ℝ) (q : E)
    (synthesis : S.starProjection q = ∑ i ∈ rows, c i • fit i) (B : ℝ)
    (residualBudget : ∀ u ∈ Sᗮ, ‖D u‖ ≤ B * ‖u‖) :
    ‖D q‖ ≤ Real.sqrt (∑ i ∈ rows, c i ^ 2) * Real.sqrt (∑ i ∈ rows, ‖D (fit i)‖ ^ 2) +
      B * ‖q - S.starProjection q‖ := by
  refine (projected_rowwise_bound S D rows fit c q synthesis B residualBudget).trans ?_
  apply add_le_add_right
  simpa only [sq_abs] using
    Real.sum_mul_le_sqrt_mul_sqrt rows (fun i => |c i|) (fun i => ‖D (fit i)‖)

/-- A bound on the full operator norm supplies the orthogonal residual budget. -/
theorem operator_controls_residual (S : Submodule ℝ E) (D : E →L[ℝ] F) (B : ℝ)
    (operatorBudget : ‖D‖ ≤ B) :
    ∀ u ∈ Sᗮ, ‖D u‖ ≤ B * ‖u‖ :=
  fun u _ => (D.le_opNorm u).trans (mul_le_mul_of_nonneg_right operatorBudget (norm_nonneg _))

theorem projected_l2_operator_bound (S : Submodule ℝ E) [S.HasOrthogonalProjection]
    (D : E →L[ℝ] F) (rows : Finset ι) (fit : ι → E) (c : ι → ℝ) (q : E)
    (synthesis : S.starProjection q = ∑ i ∈ rows, c i • fit i)
    (B : ℝ) (operatorBudget : ‖D‖ ≤ B) :
    ‖D q‖ ≤ Real.sqrt (∑ i ∈ rows, c i ^ 2) * Real.sqrt (∑ i ∈ rows, ‖D (fit i)‖ ^ 2) +
      B * ‖q - S.starProjection q‖ :=
  projected_l2_bound S D.toLinearMap rows fit c q synthesis B
    (operator_controls_residual S D B operatorBudget)

/-- An orthonormal fit design makes synthesis preserve the coefficient ℓ² norm. -/
theorem orthonormal_synthesis_leverage (S : Submodule ℝ E) [S.HasOrthogonalProjection]
    (rows : Finset ι) (fit : ι → E) (c : ι → ℝ) (q : E) (orthonormal : Orthonormal ℝ fit)
    (synthesis : S.starProjection q = ∑ i ∈ rows, c i • fit i) :
    Real.sqrt (∑ i ∈ rows, c i ^ 2) = ‖S.starProjection q‖ := by
  have squared : ‖S.starProjection q‖ ^ 2 = ∑ i ∈ rows, c i ^ 2 := by
    rw [synthesis, ← real_inner_self_eq_norm_sq]
    simpa [pow_two] using orthonormal.inner_sum c c rows
  rw [← squared, Real.sqrt_sq (norm_nonneg _)]

end FiniteSynthesis

section Witness

local notation "Plane" => EuclideanSpace ℝ (Fin 2)

private theorem coord_at (i j : Fin 2) :
    coord i j = if j = i then 1 else 0 := by
  simp [coord, EuclideanSpace.single_apply]

private theorem coord_norm (i : Fin 2) : ‖coord i‖ = 1 := by
  norm_num [coord, Real.norm_eq_abs]

private theorem coord_inner (i : Fin 2) (x : Plane) : ⟪coord i, x⟫_ℝ = x i := by
  simp [coord, EuclideanSpace.inner_single_left]

noncomputable def nearLeft (ε : ℝ) : Plane := coord 0 - ε • coord 1
noncomputable def nearRight (ε : ℝ) : Plane := coord 0 + ε • coord 1

private theorem near_coordinates (ε : ℝ) :
    nearLeft ε 0 = 1 ∧ nearLeft ε 1 = -ε ∧ nearRight ε 0 = 1 ∧ nearRight ε 1 = ε := by
  norm_num [nearLeft, nearRight, PiLp.add_apply, PiLp.sub_apply, PiLp.smul_apply,
    smul_eq_mul, coord_at]

/-- The test coordinate is in the span, with inverse-ε synthesis leverage. -/
theorem near_collinear_synthesis (ε : ℝ) (positive : 0 < ε) :
    (-(2 * ε)⁻¹) • nearLeft ε + (2 * ε)⁻¹ • nearRight ε = coord 1 := by
  ext i
  have ce := near_coordinates ε
  fin_cases i
  · change -(2 * ε)⁻¹ * nearLeft ε 0 + (2 * ε)⁻¹ * nearRight ε 0 = coord 1 0
    norm_num [ce, coord_at]
  · change -(2 * ε)⁻¹ * nearLeft ε 1 + (2 * ε)⁻¹ * nearRight ε 1 = coord 1 1
    norm_num [ce, coord_at]
    field_simp [positive.ne']
    norm_num

theorem near_collinear_coefficients_unique (ε a b : ℝ) (positive : 0 < ε)
    (synthesis : a • nearLeft ε + b • nearRight ε = coord 1) :
    a = -(2 * ε)⁻¹ ∧ b = (2 * ε)⁻¹ := by
  have ce := near_coordinates ε
  have first := congrArg (fun x : Plane => x 0) synthesis
  have second := congrArg (fun x : Plane => x 1) synthesis
  norm_num [PiLp.add_apply, PiLp.smul_apply, smul_eq_mul, ce, coord_at] at first second
  constructor <;> field_simp [positive.ne'] <;> nlinarith

/-- Arbitrarily small fit changes coexist with a unit change on an in-span test query. -/
theorem near_collinear_norm_one_witness (ε : ℝ) :
    ∃ D : Plane →L[ℝ] ℝ, ‖D‖ = 1 ∧ D (nearLeft ε) = -ε ∧
      D (nearRight ε) = ε ∧ D (coord 1) = 1 := by
  let D := innerSL ℝ (coord 1)
  refine ⟨D, ?_, ?_, ?_, ?_⟩
  · rw [innerSL_apply_norm, coord_norm]
  · rw [innerSL_apply, coord_inner]
    exact (near_coordinates ε).2.1
  · rw [innerSL_apply, coord_inner]
    exact (near_coordinates ε).2.2.2
  · rw [innerSL_apply, coord_inner]
    simp [coord_at]

theorem near_collinear_l1_leverage (ε : ℝ) (positive : 0 < ε) :
    |-(2 * ε)⁻¹| + |(2 * ε)⁻¹| = ε⁻¹ := by
  have inversePositive : 0 ≤ (2 * ε)⁻¹ := by positivity
  rw [abs_neg, abs_of_nonneg inversePositive]
  field_simp [positive.ne']; ring

theorem near_collinear_l2_leverage_squared (ε : ℝ) (positive : 0 < ε) :
    (-(2 * ε)⁻¹) ^ 2 + ((2 * ε)⁻¹) ^ 2 = (2 * ε ^ 2)⁻¹ := by
  field_simp [positive.ne']; ring

/-- With one fit direction, independently constrained covered and orthogonal
budgets can both contribute with the same sign. -/
theorem independent_residual_budget_attains (ε B a b : ℝ)
    (fitBudget : 0 ≤ ε) (orthBudget : 0 ≤ B) (covered : 0 ≤ a) (uncovered : 0 ≤ b) :
    ∃ D : Plane →L[ℝ] ℝ,
      ‖D (coord 0)‖ = ε ∧
      (∀ u ∈ (ℝ ∙ coord 0)ᗮ, ‖D u‖ ≤ B * ‖u‖) ∧
      ‖D (coord 1)‖ = B ∧ ‖D (a • coord 0 + b • coord 1)‖ = ε * a + B * b := by
  let D := innerSL ℝ (ε • coord 0 + B • coord 1)
  have formula (x : Plane) : D x = ε * x 0 + B * x 1 := by
    change ⟪ε • coord 0 + B • coord 1, x⟫_ℝ = _
    rw [inner_add_left, real_inner_smul_left, real_inner_smul_left, coord_inner, coord_inner]
  refine ⟨D, ?_, ?_, ?_, ?_⟩
  · rw [formula]
    norm_num [coord_at, Real.norm_eq_abs, abs_of_nonneg fitBudget]
  · intro u hu
    have zero : u 0 = 0 := by
      have h := mem_orthogonal_singleton_iff_inner_right.mp hu
      rwa [coord_inner] at h
    rw [formula, zero, mul_zero, zero_add, Real.norm_eq_abs, abs_mul, abs_of_nonneg orthBudget]
    apply mul_le_mul_of_nonneg_left _ orthBudget
    simpa only [coord_norm, one_mul, coord_inner] using abs_real_inner_le_norm (coord 1) u
  · rw [formula]
    norm_num [coord_at, Real.norm_eq_abs, abs_of_nonneg orthBudget]
  · have value : D (a • coord 0 + b • coord 1) = ε * a + B * b := by
      rw [formula]
      norm_num [PiLp.add_apply, PiLp.smul_apply, smul_eq_mul, coord_at]
    rw [value, Real.norm_eq_abs]
    exact abs_of_nonneg (add_nonneg (mul_nonneg fitBudget covered) (mul_nonneg orthBudget uncovered))

end Witness

end KAM.QuerySpanApproximation
