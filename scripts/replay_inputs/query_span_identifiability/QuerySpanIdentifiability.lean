import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Analysis.InnerProductSpace.Projection.Basic
import Mathlib.Tactic.NormNum

/-!
A first query layer is identified on the span of observed queries if its
activations are known there. In a direction missed by this span, a rank-one
change can preserve every training activation and change the test activation
by any prescribed amount.
-/

namespace KAM.QuerySpanIdentifiability

open scoped InnerProductSpace
open Submodule

section Linear

variable {E F : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [AddCommGroup F] [Module ℝ F]

/-- The actual linear map x ↦ ⟨u,x⟩ v, whose image lies on the line spanned by v. -/
noncomputable def rankOne (u : E) (v : F) : E →ₗ[ℝ] F := (innerₗ E u).smulRight v

@[simp] theorem rank_one_apply (u : E) (v : F) (x : E) :
    rankOne u v x = ⟪u, x⟫_ℝ • v := rfl

theorem preserves_span (S : Submodule ℝ E) (W : E →ₗ[ℝ] F) {u : E}
    (orthogonal : u ∈ Sᗮ) (v : F) {x : E} (covered : x ∈ S) :
    (W + rankOne u v) x = W x := by
  have zero := (S.mem_orthogonal' u).mp orthogonal x covered
  simp [zero]

/-- The fixed downstream path may depend on the input, for example on its candidate list. -/
theorem preserves_downstream (S : Submodule ℝ E) (W : E →ₗ[ℝ] F)
    {u : E} (orthogonal : u ∈ Sᗮ) (v : F) {Y : Type*}
    (downstream : E → F → Y) {x : E} (covered : x ∈ S) :
    downstream x ((W + rankOne u v) x) = downstream x (W x) :=
  congrArg (downstream x) (preserves_span S W orthogonal v covered)

/-- Equality of the observed first-layer activations determines the layer on their linear span. -/
theorem agrees_on_span (train : Set E) (W W' : E →ₗ[ℝ] F)
    (agrees : ∀ x ∈ train, W' x = W x) {q : E} (covered : q ∈ span ℝ train) :
    W' q = W q := by
  have subset : span ℝ train ≤ LinearMap.ker (W' - W) := by
    refine span_le.mpr (fun x hx => ?_)
    simp [LinearMap.mem_ker, LinearMap.sub_apply, agrees x hx]
  simpa [LinearMap.mem_ker, LinearMap.sub_apply, sub_eq_zero] using subset covered

theorem preserves_span_and_realizes (S : Submodule ℝ E) (W : E →ₗ[ℝ] F)
    {u q : E} (orthogonal : u ∈ Sᗮ) (visible : ⟪u, q⟫_ℝ ≠ 0) (δ : F) :
    ∃ v : F, (∀ x ∈ S, (W + rankOne u v) x = W x) ∧
      (W + rankOne u v) q = W q + δ := by
  refine ⟨(⟪u, q⟫_ℝ)⁻¹ • δ, fun _ hx => preserves_span S W orthogonal _ hx, ?_⟩
  simp [smul_smul, visible]

/-- For a subspace with an orthogonal projection, every off-span query admits such a change. -/
theorem off_span_realizes (S : Submodule ℝ E) [S.HasOrthogonalProjection]
    (W : E →ₗ[ℝ] F) {q : E} (uncovered : q ∉ S) (δ : F) :
    ∃ (u : E) (v : F), u ∈ Sᗮ ∧ (∀ x ∈ S, (W + rankOne u v) x = W x) ∧
      (W + rankOne u v) q = W q + δ := by
  let u := q - S.starProjection q
  have orthogonal : u ∈ Sᗮ := S.sub_starProjection_mem_orthogonal q
  have nonzero : u ≠ 0 := by
    intro hz
    have hq : q = S.starProjection q := sub_eq_zero.mp hz
    exact uncovered (hq ▸ S.starProjection_apply_mem q)
  have dot : ⟪u, q⟫_ℝ = ⟪u, u⟫_ℝ := by
    have hp := (S.mem_orthogonal' u).mp orthogonal _ (S.starProjection_apply_mem q)
    change ⟪u, q⟫_ℝ = ⟪u, q - S.starProjection q⟫_ℝ
    rw [inner_sub_right, hp, sub_zero]
  have visible : ⟪u, q⟫_ℝ ≠ 0 := by rw [dot, ne_eq, inner_self_eq_zero]; exact nonzero
  obtain ⟨v, train, test⟩ := preserves_span_and_realizes S W orthogonal visible δ
  exact ⟨u, v, orthogonal, train, test⟩

/-- With a nontrivial output, the test activation is the same in all equivalent layers
exactly on the training span. The projection hypothesis holds in finite dimensions. -/
theorem identified_iff_in_span (train : Set E) [(span ℝ train).HasOrthogonalProjection]
    [Nontrivial F] (W : E →ₗ[ℝ] F) (q : E) :
    (∀ W' : E →ₗ[ℝ] F, (∀ x ∈ train, W' x = W x) → W' q = W q) ↔
      q ∈ span ℝ train := by
  constructor
  · intro identified
    by_contra outside
    obtain ⟨δ, nonzero⟩ := exists_ne (0 : F)
    obtain ⟨u, v, _, agrees, displaced⟩ := off_span_realizes (span ℝ train) W outside δ
    have same := identified (W + rankOne u v) (fun _ hx => agrees _ (subset_span hx))
    apply nonzero
    have h : W q + δ = W q + 0 := by rw [← displaced, same, add_zero]
    exact add_left_cancel h
  · exact fun covered W' agrees => agrees_on_span train W W' agrees covered

theorem finite_dimensional_identified_iff_in_span [FiniteDimensional ℝ E]
    [Nontrivial F] (train : Set E) (W : E →ₗ[ℝ] F) (q : E) :
    (∀ W' : E →ₗ[ℝ] F, (∀ x ∈ train, W' x = W x) → W' q = W q) ↔
      q ∈ span ℝ train := by
  letI : CompleteSpace (span ℝ train) := FiniteDimensional.complete ℝ _
  exact identified_iff_in_span train W q

end Linear

section Bound

variable {E F : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [NormedAddCommGroup F] [NormedSpace ℝ F]

/-- Any bounded linear change that vanishes on the span acts only on the uncovered component. -/
theorem operator_budget_bound (S : Submodule ℝ E) [S.HasOrthogonalProjection]
    (D : E →L[ℝ] F) (vanishes : ∀ x ∈ S, D x = 0) (q : E) (budget : ℝ)
    (bounded : ‖D‖ ≤ budget) :
    ‖D q‖ ≤ budget * ‖q - S.starProjection q‖ := by
  have changeEq : D (q - S.starProjection q) = D q := by
    rw [map_sub, vanishes _ (S.starProjection_apply_mem q), sub_zero]
  calc
    ‖D q‖ = ‖D (q - S.starProjection q)‖ := congrArg norm changeEq.symm
    _ ≤ ‖D‖ * ‖q - S.starProjection q‖ := D.le_opNorm _
    _ ≤ budget * ‖q - S.starProjection q‖ := mul_le_mul_of_nonneg_right bounded (norm_nonneg _)

end Bound

noncomputable def coord (i : Fin 2) : EuclideanSpace ℝ (Fin 2) := EuclideanSpace.single i 1

/-- Normalized dot score in the real one-coordinate output space. -/
noncomputable def unitScore (query key : ℝ) : ℝ :=
  (query / ‖query‖) * (key / ‖key‖)

/-- The singleton training query is e₀, the test query e₁, and the two fixed keys are ±1. -/
theorem normalized_ranking_flip :
    ∃ W W' : EuclideanSpace ℝ (Fin 2) →ₗ[ℝ] ℝ,
      (∀ x ∈ ℝ ∙ coord 0, W' x = W x) ∧
      W (coord 0) = 1 ∧ W' (coord 0) = 1 ∧
      W (coord 1) = 1 ∧ W' (coord 1) = -1 ∧
      unitScore (W (coord 1)) 1 - unitScore (W (coord 1)) (-1) = 2 ∧
      unitScore (W' (coord 1)) 1 - unitScore (W' (coord 1)) (-1) = -2 := by
  have inner01 : ⟪coord 0, coord 1⟫_ℝ = 0 := by
    norm_num [coord, EuclideanSpace.inner_single_left, EuclideanSpace.single_apply]
  have inner10 : ⟪coord 1, coord 0⟫_ℝ = 0 := by
    rw [real_inner_comm]
    exact inner01
  have self (i : Fin 2) : ⟪coord i, coord i⟫_ℝ = 1 := by
    norm_num [real_inner_self_eq_norm_sq, coord, Real.norm_eq_abs]
  let W := rankOne (coord 0 + coord 1) (1 : ℝ)
  let W' := W + rankOne (coord 1) (-2 : ℝ)
  have ortho : coord 1 ∈ (ℝ ∙ coord 0)ᗮ := mem_orthogonal_singleton_iff_inner_left.mpr inner10
  have train : W (coord 0) = 1 := by
    simp [W, inner_add_left, self, inner10]
  have train' : W' (coord 0) = 1 := by simp [W', train, inner10]
  have test : W (coord 1) = 1 := by
    simp [W, inner_add_left, self, inner01]
  have test' : W' (coord 1) = -1 := by norm_num [W', test, self, smul_eq_mul]
  refine ⟨W, W', fun _ hx => preserves_span _ W ortho _ hx, train, train', test, test', ?_, ?_⟩
  · norm_num [test, unitScore, Real.norm_eq_abs]
  · norm_num [test', unitScore, Real.norm_eq_abs]

/-- A scalar step preserves any linear span containing the direction. -/
theorem scalar_step_stays_in_span {E : Type*} [AddCommGroup E] [Module ℝ E]
    (S : Submodule ℝ E) {gradient : E} (inSpan : gradient ∈ S) (step : ℝ) :
    step • gradient ∈ S :=
  S.smul_mem step inSpan

/-- A diagonal rescaling of the two coordinates of (1,1) preserves its span
exactly when the two scales agree. In particular unequal positive scales can leave it. -/
theorem diagonal_step_in_span_iff (a b : ℝ) :
    ((a * 1, b * 1) : ℝ × ℝ) ∈ (ℝ ∙ ((1, 1) : ℝ × ℝ)) ↔ a = b := by
  constructor
  · intro inside
    obtain ⟨c, hc⟩ := mem_span_singleton.mp inside
    have first := congrArg Prod.fst hc
    have second := congrArg Prod.snd hc
    simp at first second
    exact first.symm.trans second
  · rintro rfl
    apply mem_span_singleton.mpr
    exact ⟨a, by simp⟩

end KAM.QuerySpanIdentifiability
