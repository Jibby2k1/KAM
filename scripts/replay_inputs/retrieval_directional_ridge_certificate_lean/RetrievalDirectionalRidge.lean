import RidgeLikelihoodCertificate
import Mathlib.Analysis.InnerProductSpace.Projection.Basic
import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.LinearAlgebra.Matrix.Rank
import Mathlib.Tactic.NormNum

/-! A finite-rank objective lower certificate and the exact ridge representative of a
training-observation fiber. A spectral distance bound is a supplied premise. -/

namespace KAM.RetrievalDirectionalRidge

open scoped BigOperators InnerProductSpace

section CompletingSquare

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- The center uses the actual candidate and actual gradient, whether or not stationary. -/
noncomputable def center (x g : E) (mu : ℝ) : E := x - (1 / mu) • g

/-- Unlike a scalar gap upper bound, this exact identity keeps the translated squared distance. -/
theorem completed_square (x y g : E) {mu : ℝ} (positive : 0 < mu) :
    ⟪g, y - x⟫_ℝ + mu / 2 * ‖y - x‖ ^ 2 =
      - ‖g‖ ^ 2 / (2 * mu) + mu / 2 * ‖y - center x g mu‖ ^ 2 := by
  have shifted : y - center x g mu = (y - x) + (1 / mu) • g := by
    unfold center
    abel
  rw [shifted, norm_add_sq_real, real_inner_smul_right, real_inner_comm g (y - x),
    norm_smul, Real.norm_eq_abs, abs_of_pos (one_div_pos.mpr positive)]
  field_simp [ne_of_gt positive]
  ring

theorem strong_support_retains_distance (f : E → ℝ) (x y g : E) {mu : ℝ}
    (positive : 0 < mu)
    (support : f x + ⟪g, y - x⟫_ℝ + mu / 2 * ‖y - x‖ ^ 2 ≤ f y) :
    f x - ‖g‖ ^ 2 / (2 * mu) + mu / 2 * ‖y - center x g mu‖ ^ 2 ≤ f y := by
  calc
    _ = f x + (- ‖g‖ ^ 2 / (2 * mu) + mu / 2 * ‖y - center x g mu‖ ^ 2) := by ring
    _ = f x + (⟪g, y - x⟫_ℝ + mu / 2 * ‖y - x‖ ^ 2) := by
      rw [← completed_square x y g positive]
    _ = f x + ⟪g, y - x⟫_ℝ + mu / 2 * ‖y - x‖ ^ 2 := by ring
    _ ≤ f y := support

/-- Apply any checked geometric distance floor without asserting a singular-value theorem. -/
theorem constrained_objective_bound (f : E → ℝ) (C : Set E) (x g : E) {mu delta : ℝ}
    (positive : 0 < mu)
    (support : ∀ y ∈ C, f x + ⟪g, y - x⟫_ℝ + mu / 2 * ‖y - x‖ ^ 2 ≤ f y)
    (floor : ∀ y ∈ C, delta ≤ ‖y - center x g mu‖ ^ 2) :
    ∀ y ∈ C, f x - ‖g‖ ^ 2 / (2 * mu) + mu / 2 * delta ≤ f y := by
  intro y hy
  have d := mul_le_mul_of_nonneg_left (floor y hy) (show 0 ≤ mu / 2 by positivity)
  linarith [strong_support_retains_distance f x y g positive (support y hy)]

/-- The gradient parameter is the lower-tangent slope of the unregularized data term. -/
theorem ridge_constrained_bound (loss : E → ℝ) (C : Set E) (x gradient : E) {mu delta : ℝ}
    (positive : 0 < mu)
    (tangent : ∀ y ∈ C, loss x + ⟪gradient, y - x⟫_ℝ ≤ loss y)
    (floor : ∀ y ∈ C, delta ≤ ‖y - center x (gradient + mu • x) mu‖ ^ 2) :
    ∀ y ∈ C, (loss x + mu / 2 * ‖x‖ ^ 2) -
      ‖gradient + mu • x‖ ^ 2 / (2 * mu) + mu / 2 * delta ≤
      loss y + mu / 2 * ‖y‖ ^ 2 := by
  exact constrained_objective_bound (fun y => loss y + mu / 2 * ‖y‖ ^ 2) C x (gradient + mu • x)
    positive (fun y hy =>
      RidgeLikelihoodCertificate.ridge_adds_strong_lower_support loss x y gradient mu (tangent y hy)) floor

end CompletingSquare

section DirectionalData

noncomputable def softplus (z : ℝ) : ℝ := Real.log (1 + Real.exp z)
noncomputable def logistic (z : ℝ) : ℝ := Real.exp z / (1 + Real.exp z)

theorem softplus_derivative (x : ℝ) : HasDerivAt softplus (logistic x) x := by
  have nonzero : 1 + Real.exp x ≠ 0 := by positivity
  simpa only [softplus, logistic] using ((Real.hasDerivAt_exp x).const_add 1).log nonzero

/-- Binary affine log partition with inactive logit zero gives the exact scalar tangent. -/
theorem softplus_has_lower_tangent (x y : ℝ) :
    softplus x + logistic x * (y - x) ≤ softplus y := by
  let a : Fin 2 → ℝ := fun i => if i = 0 then 0 else x
  let b : Fin 2 → ℝ := fun i => if i = 0 then 0 else y - x
  have base : RidgeLikelihoodCertificate.moment a b 0 0 = 1 + Real.exp x := by
    norm_num [RidgeLikelihoodCertificate.moment, Fin.sum_univ_two, a, b]
  have endpoint : RidgeLikelihoodCertificate.moment a b 0 1 = 1 + Real.exp y := by
    norm_num [RidgeLikelihoodCertificate.moment, Fin.sum_univ_two, a, b]
  have slope : RidgeLikelihoodCertificate.moment a b 1 0 = Real.exp x * (y - x) := by
    norm_num [RidgeLikelihoodCertificate.moment, Fin.sum_univ_two, a, b]
  have h := RidgeLikelihoodCertificate.mean_positive_line_tangent a b 0 0
  rw [base, endpoint, slope] at h
  simpa only [softplus, logistic, div_mul_eq_mul_div, sub_zero, add_zero] using h

variable {E I : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
variable [Fintype I]

noncomputable def margins (feature : I → E) (anchor : I → ℝ) (x : E) : I → ℝ :=
  fun i => anchor i + ⟪feature i, x⟫_ℝ

noncomputable def dataLoss (feature : I → E) (anchor weight : I → ℝ) (x : E) : ℝ :=
  ∑ i, weight i * softplus (margins feature anchor x i)

noncomputable def dataSlope (feature : I → E) (anchor weight : I → ℝ) (x : E) : E :=
  ∑ i, (weight i * logistic (margins feature anchor x i)) • feature i

/-- The stated vector slope is the derivative in every test direction at the candidate. -/
theorem directional_derivative_on_line (feature : I → E) (anchor weight : I → ℝ) (x h : E) :
    HasDerivAt (fun t : ℝ => dataLoss feature anchor weight (x + t • h))
      ⟪dataSlope feature anchor weight x, h⟫_ℝ 0 := by
  unfold dataLoss dataSlope
  rw [sum_inner]
  apply HasDerivAt.fun_sum
  intro i _
  have line : HasDerivAt (fun t : ℝ => margins feature anchor (x + t • h) i)
      ⟪feature i, h⟫_ℝ 0 := by
    have affine := ((hasDerivAt_id (0 : ℝ)).mul_const ⟪feature i, h⟫_ℝ).const_add
      (anchor i + ⟪feature i, x⟫_ℝ)
    simpa [margins, inner_add_right, real_inner_smul_right, add_assoc] using affine
  have zero : margins feature anchor (x + (0 : ℝ) • h) i = margins feature anchor x i := by simp
  have slope := ((softplus_derivative (margins feature anchor (x + (0 : ℝ) • h) i)).comp 0 line).const_mul
    (weight i)
  rw [zero] at slope
  simpa only [Function.comp_def, real_inner_smul_left, mul_assoc] using slope

/-- Nonnegative weights cover per-twin and per-comparison averaging. Fixed signs may be absorbed
into the feature and anchor. -/
theorem directional_has_lower_tangent (feature : I → E) (anchor weight : I → ℝ)
    (nonnegative : ∀ i, 0 ≤ weight i) (x y : E) :
    dataLoss feature anchor weight x + ⟪dataSlope feature anchor weight x, y - x⟫_ℝ ≤
      dataLoss feature anchor weight y := by
  unfold dataLoss dataSlope
  rw [sum_inner, ← Finset.sum_add_distrib]
  apply Finset.sum_le_sum
  intro i _
  have delta : margins feature anchor y i - margins feature anchor x i = ⟪feature i, y - x⟫_ℝ := by
    unfold margins
    rw [inner_sub_right]
    ring
  have h := mul_le_mul_of_nonneg_left
    (softplus_has_lower_tangent (margins feature anchor x i) (margins feature anchor y i)) (nonnegative i)
  rw [delta, mul_add, ← mul_assoc] at h
  simpa only [real_inner_smul_left] using h

theorem directional_ridge_constrained_bound (feature : I → E) (anchor weight : I → ℝ)
    (nonnegative : ∀ i, 0 ≤ weight i) (C : Set E) (x : E) {mu delta : ℝ} (positive : 0 < mu)
    (floor : ∀ y ∈ C, delta ≤ ‖y - center x (dataSlope feature anchor weight x + mu • x) mu‖ ^ 2) :
    ∀ y ∈ C, (dataLoss feature anchor weight x + mu / 2 * ‖x‖ ^ 2) -
      ‖dataSlope feature anchor weight x + mu • x‖ ^ 2 / (2 * mu) + mu / 2 * delta ≤
      dataLoss feature anchor weight y + mu / 2 * ‖y‖ ^ 2 := by
  exact ridge_constrained_bound _ _ _ _ positive
    (fun y _ => directional_has_lower_tangent feature anchor weight nonnegative x y) floor

/-- The data part of the slope has no component outside the training-feature span. -/
theorem directional_data_slope_in_span (feature : I → E) (anchor weight : I → ℝ) (x : E) :
    dataSlope feature anchor weight x ∈ Submodule.span ℝ (Set.range feature) := by
  unfold dataSlope
  apply Submodule.sum_mem
  intro i _
  exact Submodule.smul_mem _ _ (Submodule.subset_span (Set.mem_range_self i))

theorem directional_ridge_slope_on_null (feature : I → E) (anchor weight : I → ℝ)
    (x h : E) (mu : ℝ) (null : h ∈ (Submodule.span ℝ (Set.range feature))ᗮ) :
    ⟪dataSlope feature anchor weight x + mu • x, h⟫_ℝ = mu * ⟪x, h⟫_ℝ := by
  rw [inner_add_left, real_inner_smul_left,
    Submodule.inner_right_of_mem_orthogonal (directional_data_slope_in_span feature anchor weight x) null,
    zero_add]

/-- The translated center cancels the ridge part of the slope exactly, so its constrained
distance term depends on a center already in the training span. -/
theorem directional_square_center_in_span (feature : I → E) (anchor weight : I → ℝ)
    (x : E) {mu : ℝ} (positive : 0 < mu) :
    center x (dataSlope feature anchor weight x + mu • x) mu ∈
      Submodule.span ℝ (Set.range feature) := by
  have inv_mul : (1 / mu) * mu = 1 := by
    rw [one_div, inv_mul_cancel₀ (ne_of_gt positive)]
  have eq : center x (dataSlope feature anchor weight x + mu • x) mu =
      -((1 / mu) • dataSlope feature anchor weight x) := by
    unfold center
    rw [smul_add, smul_smul, inv_mul, one_smul]
    abel
  rw [eq]
  exact Submodule.neg_mem _ (Submodule.smul_mem _ _ (directional_data_slope_in_span feature anchor weight x))

end DirectionalData

section Representer

variable {E I : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

noncomputable def observe (a : I → E) (x : E) : I → ℝ := fun i => ⟪a i, x⟫_ℝ

noncomputable def ridgeFiber (loss : (I → ℝ) → ℝ) (a : I → E) (mu : ℝ) (x : E) : ℝ :=
  loss (observe a x) + mu / 2 * ‖x‖ ^ 2

/-- The excess is exactly the ridge charge on a separately supplied, invisible direction. -/
theorem invisible_ridge_excess (loss : (I → ℝ) → ℝ) (a : I → E) (mu : ℝ) (p h : E)
    (invisible : ∀ i, ⟪a i, h⟫_ℝ = 0) (orthogonal : ⟪p, h⟫_ℝ = 0) :
    ridgeFiber loss a mu (p + h) =
      ridgeFiber loss a mu p + mu / 2 * ‖h‖ ^ 2 := by
  have same : observe a (p + h) = observe a p := by
    funext i
    simp only [observe, inner_add_right, invisible i, add_zero]
  rw [ridgeFiber, same, norm_add_sq_real, orthogonal, ridgeFiber]
  ring

/-- Equality of all training margins is exactly the orthogonal-complement condition. -/
theorem observation_fiber_iff (a : I → E) (x p : E) :
    observe a x = observe a p ↔ x - p ∈ (Submodule.span ℝ (Set.range a))ᗮ := by
  let S := Submodule.span ℝ (Set.range a)
  constructor
  · intro equal
    apply (S.mem_orthogonal (x - p)).2
    intro u hu
    refine Submodule.span_induction (p := fun u _ => ⟪u, x - p⟫_ℝ = 0) ?_ ?_ ?_ ?_ hu
    · rintro _ ⟨i, rfl⟩
      have h := congrFun equal i
      exact (inner_sub_right _ _ _).trans (sub_eq_zero.2 h)
    · simp
    · intro z v _ _ hz hv
      rw [inner_add_left, hz, hv, add_zero]
    · intro t z _ hz
      rw [real_inner_smul_left, hz, mul_zero]
  · intro h
    funext i
    have zero := S.inner_right_of_mem_orthogonal (Submodule.subset_span (Set.mem_range_self i)) h
    rw [inner_sub_right] at zero
    exact sub_eq_zero.1 zero

/-- Any representative in the span is the unique least-ridge point of its entire fiber. -/
theorem ridge_fiber_exact_difference (loss : (I → ℝ) → ℝ) (a : I → E) (mu : ℝ) (x p : E)
    (inSpan : p ∈ Submodule.span ℝ (Set.range a)) (same : observe a x = observe a p) :
    ridgeFiber loss a mu x = ridgeFiber loss a mu p + mu / 2 * ‖x - p‖ ^ 2 := by
  have h := (observation_fiber_iff a x p).1 same
  have expansion := invisible_ridge_excess loss a mu p (x - p)
    (fun i => Submodule.inner_right_of_mem_orthogonal
      (Submodule.subset_span (Set.mem_range_self i)) h)
    (Submodule.inner_right_of_mem_orthogonal inSpan h)
  rwa [add_sub_cancel p x] at expansion

theorem ridge_fiber_unique_min (loss : (I → ℝ) → ℝ) (a : I → E) (x p : E) {mu : ℝ}
    (positive : 0 < mu) (inSpan : p ∈ Submodule.span ℝ (Set.range a))
    (same : observe a x = observe a p) :
    ridgeFiber loss a mu p ≤ ridgeFiber loss a mu x ∧
      (ridgeFiber loss a mu x = ridgeFiber loss a mu p ↔ x = p) := by
  have exactLoss := ridge_fiber_exact_difference loss a mu x p inSpan same
  constructor
  · rw [exactLoss]
    exact le_add_of_nonneg_right (by positivity)
  · constructor
    · intro equal
      by_contra h
      have hp : 0 < ‖x - p‖ := norm_pos_iff.2 (sub_ne_zero.2 h)
      have cost : 0 < mu / 2 * ‖x - p‖ ^ 2 := by positivity
      linarith
    · rintro rfl
      rfl

/-- Every observational fiber of a finite training family has a span representative. -/
theorem finite_fiber_has_span_representative [Finite I] (a : I → E) (x : E) :
    ∃ p ∈ Submodule.span ℝ (Set.range a), observe a p = observe a x := by
  let S := Submodule.span ℝ (Set.range a)
  letI : FiniteDimensional ℝ S := FiniteDimensional.span_of_finite ℝ (Set.finite_range a)
  letI : CompleteSpace S := FiniteDimensional.complete ℝ S
  obtain ⟨p, hp, h, hh, hx⟩ := Submodule.exists_add_mem_mem_orthogonal (K := S) x
  refine ⟨p, hp, ((observation_fiber_iff a x p).2 ?_).symm⟩
  have sub : x - p = h := by rw [hx]; abel
  simpa only [sub] using hh

/-- Unrestricted positive-ridge minimizers have no unobserved component. The data loss can be
arbitrary as long as it sees only these linear observations. -/
theorem every_positive_ridge_minimizer_in_finite_span [Finite I]
    (loss : (I → ℝ) → ℝ) (a : I → E) (x : E) {mu : ℝ} (positive : 0 < mu)
    (optimal : ∀ y, ridgeFiber loss a mu x ≤ ridgeFiber loss a mu y) :
    x ∈ Submodule.span ℝ (Set.range a) := by
  obtain ⟨p, hp, same⟩ := finite_fiber_has_span_representative a x
  have opt := ridge_fiber_unique_min loss a x p positive hp same.symm
  rw [opt.2.1 (le_antisymm (optimal p) opt.1)]
  exact hp

/-- This finite approximation certificate uses an actual strong support at the same candidate
and the exact training-span representative. -/
theorem null_norm_le_gradient_over_ridge (loss : (I → ℝ) → ℝ) (a : I → E)
    (x p g : E) {mu : ℝ} (positive : 0 < mu) (inSpan : p ∈ Submodule.span ℝ (Set.range a))
    (same : observe a x = observe a p)
    (support : ridgeFiber loss a mu x + ⟪g, p - x⟫_ℝ + mu / 2 * ‖p - x‖ ^ 2 ≤
      ridgeFiber loss a mu p) :
    ‖x - p‖ ≤ ‖g‖ / mu := by
  have h := RidgeLikelihoodCertificate.gradient_gap_to_every_point (ridgeFiber loss a mu) x p g
    positive support
  have cost : mu / 2 * ‖x - p‖ ^ 2 ≤ ‖g‖ ^ 2 / (2 * mu) := by
    rw [ridge_fiber_exact_difference loss a mu x p inSpan same] at h
    linarith
  have hk : ‖x - p‖ ^ 2 * mu ^ 2 ≤ ‖g‖ ^ 2 := by
    calc
      _ = (mu / 2 * ‖x - p‖ ^ 2) * (2 * mu) := by ring
      _ ≤ _ := (le_div_iff₀ (by positivity : 0 < 2 * mu)).1 cost
  apply (sq_le_sq₀ (norm_nonneg _) (by positivity)).1
  rw [div_pow]
  exact (le_div_iff₀ (by positivity : 0 < mu ^ 2)).2 hk

theorem directional_ridge_minimizer_in_span [Fintype I] (feature : I → E) (anchor weight : I → ℝ)
    (x : E) {mu : ℝ} (positive : 0 < mu)
    (optimal : ∀ y, dataLoss feature anchor weight x + mu / 2 * ‖x‖ ^ 2 ≤
      dataLoss feature anchor weight y + mu / 2 * ‖y‖ ^ 2) :
    x ∈ Submodule.span ℝ (Set.range feature) :=
  every_positive_ridge_minimizer_in_finite_span
    (fun sample => ∑ i, weight i * softplus (anchor i + sample i)) feature x positive optimal

end Representer
section MatrixSpecialization

variable {I M N : Type*} [Fintype I] [Fintype M] [Fintype N]

/-- Flattened coordinates carry the Frobenius norm. -/
def matrixView (x : EuclideanSpace ℝ (M × N)) : Matrix M N ℝ :=
  Matrix.of (fun i j => x (i, j))

/-- A squared Frobenius distance floor for all rank-at-most-r candidates is an explicit premise.
The numerical evaluation of this floor is also outside this theorem. -/
theorem rank_constrained_directional_ridge (feature : I → EuclideanSpace ℝ (M × N))
    (anchor weight : I → ℝ) (nonnegative : ∀ i, 0 ≤ weight i)
    (r : ℕ) (x : EuclideanSpace ℝ (M × N)) {mu delta : ℝ} (positive : 0 < mu)
    (distance : ∀ y : EuclideanSpace ℝ (M × N), (matrixView y).rank ≤ r →
      delta ≤ ‖y - center x (dataSlope feature anchor weight x + mu • x) mu‖ ^ 2) :
    ∀ y : EuclideanSpace ℝ (M × N), (matrixView y).rank ≤ r →
      (dataLoss feature anchor weight x + mu / 2 * ‖x‖ ^ 2) -
        ‖dataSlope feature anchor weight x + mu • x‖ ^ 2 / (2 * mu) + mu / 2 * delta ≤
        dataLoss feature anchor weight y + mu / 2 * ‖y‖ ^ 2 := by
  exact directional_ridge_constrained_bound feature anchor weight nonnegative
    {y | (matrixView y).rank ≤ r} x positive distance

end MatrixSpecialization

section Example

local notation "R2" => EuclideanSpace ℝ (Fin 2)

noncomputable def coordinatePoint (x y : ℝ) : R2 :=
  EuclideanSpace.single 0 x + EuclideanSpace.single 1 y

noncomputable def trainingDirection : Unit → R2 := fun _ => EuclideanSpace.single 0 1

noncomputable def heldDirection (x : R2) : ℝ := x 0 + x 1

noncomputable def exampleData (o : Unit → ℝ) : ℝ := (o () - 2) ^ 2 / 2

/-- This signed held score is not determined by the training coordinate. -/
theorem same_observation_opposite_held :
    observe trainingDirection (coordinatePoint 1 0) =
      observe trainingDirection (coordinatePoint 1 (-2)) ∧
    heldDirection (coordinatePoint 1 0) = 1 ∧
    heldDirection (coordinatePoint 1 (-2)) = -1 := by
  constructor
  · funext u
    norm_num [observe, trainingDirection, coordinatePoint, EuclideanSpace.inner_single_left]
  · constructor <;> norm_num [heldDirection, coordinatePoint]

/-- Positive ridge selects the zero hidden coordinate in the example. -/
theorem concrete_ridge_formula (v : R2) :
    ridgeFiber exampleData trainingDirection 1 v =
      1 + (v 0 - 1)^2 + (v 1)^2 / 2 := by
  unfold ridgeFiber exampleData observe trainingDirection
  rw [EuclideanSpace.inner_single_left, ← real_inner_self_eq_norm_sq, PiLp.inner_apply]
  simp only [Fin.sum_univ_two]
  norm_num
  ring

theorem concrete_ridge_canonical_optimum :
    (∀ v, ridgeFiber exampleData trainingDirection 1 (coordinatePoint 1 0) ≤
      ridgeFiber exampleData trainingDirection 1 v) ∧
    ridgeFiber exampleData trainingDirection 1 (coordinatePoint 1 0) = 1 ∧
    ridgeFiber exampleData trainingDirection 1 (coordinatePoint 1 (-2)) = 3 := by
  have p : ridgeFiber exampleData trainingDirection 1 (coordinatePoint 1 0) = 1 := by
    rw [concrete_ridge_formula]
    norm_num [coordinatePoint]
  refine ⟨?_, p, ?_⟩
  · intro v
    rw [p, concrete_ridge_formula]
    nlinarith [sq_nonneg (v 0 - 1), sq_nonneg (v 1)]
  · rw [concrete_ridge_formula]
    norm_num [coordinatePoint]

end Example
end KAM.RetrievalDirectionalRidge
