import RankingCone
import Mathlib.Tactic.FinCases

open scoped BigOperators InnerProductSpace

namespace KAM.RankingMargin

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- A norm bound limits how much the residual can oppose a held comparison. -/
theorem residual_lower (w r : E) (B : ℝ) (limit : ‖w‖ ≤ B) :
    -(B * ‖r‖) ≤ ⟪w,r⟫_ℝ := by
  have h : ⟪w,-r⟫_ℝ ≤ B * ‖r‖ := calc
    _ ≤ ‖w‖ * ‖-r‖ := real_inner_le_norm _ _
    _ = ‖w‖ * ‖r‖ := by rw [norm_neg]
    _ ≤ B * ‖r‖ := mul_le_mul_of_nonneg_right limit (norm_nonneg _)
  rw [inner_neg_right] at h
  linarith

/-- Lower held margin from registered training margins, nonnegative weights and a residual. -/
theorem held_margin_lower {I : Type*} (D : Finset I) (x : I → E) (a γ : I → ℝ)
    (z r w : E) (B : ℝ) (decomp : z = (∑ i ∈ D, a i • x i) + r)
    (weights : ∀ i ∈ D, 0 ≤ a i) (train : ∀ i ∈ D, γ i ≤ ⟪w,x i⟫_ℝ)
    (limit : ‖w‖ ≤ B) :
    (∑ i ∈ D, a i * γ i) - B * ‖r‖ ≤ ⟪w,z⟫_ℝ := by
  have hsum : (∑ i ∈ D, a i * γ i) ≤ ∑ i ∈ D, a i * ⟪w,x i⟫_ℝ :=
    Finset.sum_le_sum fun i hi => mul_le_mul_of_nonneg_left (train i hi) (weights i hi)
  rw [decomp, inner_add_right, inner_sum]
  simp_rw [real_inner_smul_right]
  simpa only [sub_eq_add_neg] using add_le_add hsum (residual_lower w r B limit)

/-- Strictly positive surplus yields a strict held ranking. -/
theorem positive_surplus_certifies {I : Type*} (D : Finset I) (x : I → E) (a γ : I → ℝ)
    (z r w : E) (B : ℝ) (decomp : z = (∑ i ∈ D, a i • x i) + r)
    (weights : ∀ i ∈ D, 0 ≤ a i) (train : ∀ i ∈ D, γ i ≤ ⟪w,x i⟫_ℝ)
    (limit : ‖w‖ ≤ B) (surplus : B * ‖r‖ < ∑ i ∈ D, a i * γ i) :
    0 < ⟪w,z⟫_ℝ :=
  lt_of_lt_of_le (sub_pos.mpr surplus) (held_margin_lower D x a γ z r w B decomp weights train limit)

/-- Certified absolute measurement errors subtract from the registered training margins. -/
theorem measured_training_margin_lower {I : Type*} (D : Finset I) (x : I → E) (a m ε : I → ℝ)
    (z r w : E) (B : ℝ) (decomp : z = (∑ i ∈ D, a i • x i) + r)
    (weights : ∀ i ∈ D, 0 ≤ a i) (observed : ∀ i ∈ D, |m i - ⟪w,x i⟫_ℝ| ≤ ε i)
    (limit : ‖w‖ ≤ B) :
    (∑ i ∈ D, a i * (m i - ε i)) - B * ‖r‖ ≤ ⟪w,z⟫_ℝ := by
  apply held_margin_lower D x a (fun i => m i - ε i) z r w B decomp weights _ limit
  intro i hi
  have h := (le_abs_self (m i - ⟪w,x i⟫_ℝ)).trans (observed i hi)
  linarith

/-- Coordinates in an actual Euclidean two-dimensional space. -/
noncomputable def pair (a b : ℝ) : EuclideanSpace ℝ (Fin 2) :=
  WithLp.toLp 2 fun i => if i = 0 then a else b

theorem pair_inner (a b c d : ℝ) :
    ⟪pair a b,pair c d⟫_ℝ = a*c + b*d := by
  rw [PiLp.inner_apply, Fin.sum_univ_two]
  change (⟪a,c⟫_ℝ + ⟪b,d⟫_ℝ) = _
  rw [RCLike.inner_apply, RCLike.inner_apply, RCLike.conj_to_real, RCLike.conj_to_real]
  ring

theorem pair_norm_sq (a b : ℝ) : ‖pair a b‖^2 = a^2 + b^2 := by
  rw [EuclideanSpace.norm_sq_eq, Fin.sum_univ_two]
  change ‖a‖ ^ 2 + ‖b‖ ^ 2 = _
  rw [Real.norm_eq_abs, Real.norm_eq_abs, sq_abs, sq_abs]

theorem pair_add (a b c d : ℝ) : pair a b + pair c d = pair (a+c) (b+d) := by
  ext i
  fin_cases i <;> rfl

/-- The coefficient B on the residual is attained with positive training and held margins. -/
theorem sharp_nonzero_residual :
    let w := pair 3 4
    let x := pair 1 1
    let r := pair (-3/5) (-4/5)
    let z := pair (2/5) (1/5)
    ‖w‖ = 5 ∧ ‖r‖ = 1 ∧ z = x + r ∧
      ⟪w,x⟫_ℝ = 7 ∧ ⟪w,z⟫_ℝ = 2 ∧ ⟪w,z⟫_ℝ = ⟪w,x⟫_ℝ - ‖w‖ * ‖r‖ := by
  dsimp only
  have hw : ‖pair 3 4‖ = 5 := by
    have hp := pair_norm_sq 3 4
    nlinarith [norm_nonneg (pair 3 4)]
  have hr : ‖pair (-3/5) (-4/5)‖ = 1 := by
    have hp := pair_norm_sq (-3/5) (-4/5)
    nlinarith [norm_nonneg (pair (-3/5) (-4/5))]
  refine ⟨hw, hr, ?_, ?_, ?_, ?_⟩
  · rw [pair_add]
    norm_num
  · norm_num [pair_inner]
  · norm_num [pair_inner]
  · rw [hw, hr]
    norm_num [pair_inner]

/-- At exactly zero certificate surplus, a nonzero held direction can tie. -/
theorem zero_surplus_can_tie :
    let w := pair 3 4
    let x := pair 1 1
    let r := pair (-21/25) (-28/25)
    let z := pair (4/25) (-3/25)
    ‖w‖ = 5 ∧ ‖r‖ = 7/5 ∧ z = x + r ∧ ⟪w,x⟫_ℝ = ‖w‖ * ‖r‖ ∧ ⟪w,z⟫_ℝ = 0 := by
  dsimp only
  have hw : ‖pair 3 4‖ = 5 := by
    have hp := pair_norm_sq 3 4
    nlinarith [norm_nonneg (pair 3 4)]
  have hr : ‖pair (-21/25) (-28/25)‖ = 7/5 := by
    have hp := pair_norm_sq (-21/25) (-28/25)
    nlinarith [norm_nonneg (pair (-21/25) (-28/25))]
  refine ⟨hw, hr, ?_, ?_, ?_⟩
  · rw [pair_add]
    norm_num
  · rw [hw, hr]
    norm_num [pair_inner]
  · norm_num [pair_inner]

/-- The same sharp held direction lies outside the strict-label training cone. -/
theorem example_outside_training_cone :
    ¬ KAM.RankingCone.InCone ({pair 1 1} : Finset (EuclideanSpace ℝ (Fin 2))) (pair (2/5) (1/5)) := by
  rintro ⟨a, _, ha⟩
  rw [Finset.sum_singleton] at ha
  have h₀ := congrArg (fun x : EuclideanSpace ℝ (Fin 2) => x 0) ha
  have h₁ := congrArg (fun x : EuclideanSpace ℝ (Fin 2) => x 1) ha
  change a (pair 1 1) * 1 = 2/5 at h₀
  change a (pair 1 1) * 1 = 1/5 at h₁
  linarith

/-- Keeping the norm budget but dropping the training margin to sign allows reversal. -/
theorem sign_only_sharp_example_can_reverse :
    let w := pair (-3) 4
    ‖w‖ = 5 ∧ 0 < ⟪w,pair 1 1⟫_ℝ ∧ ⟪w,pair (2/5) (1/5)⟫_ℝ < 0 := by
  dsimp only
  have hw : ‖pair (-3) 4‖ = 5 := by
    have h := pair_norm_sq (-3) 4
    nlinarith [norm_nonneg (pair (-3) 4)]
  exact ⟨hw, by norm_num [pair_inner], by norm_num [pair_inner]⟩

/-- Without a norm bound exact margins on a training ray cannot control an uncovered direction. -/
theorem exact_train_margin_without_norm_unbounded :
    ∀ t : ℝ, ∃ w : EuclideanSpace ℝ (Fin 2),
      ⟪w,pair 1 0⟫_ℝ = 1 ∧ ⟪w,pair 1 1⟫_ℝ = t := by
  intro t
  exact ⟨pair 1 (t-1), by simp [pair_inner], by simp [pair_inner]⟩

end KAM.RankingMargin
