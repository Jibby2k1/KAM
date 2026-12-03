import Mathlib.Analysis.InnerProductSpace.Adjoint
import Mathlib.Tactic.Abel
import Mathlib.Tactic.Linarith

namespace KAM.WriteShadowTangent

open scoped RealInnerProductSpace

variable {X Y : Type*} [NormedAddCommGroup X] [InnerProductSpace ℝ X]
  [NormedAddCommGroup Y] [InnerProductSpace ℝ Y]

/-- Weak duality on the unit ball needs only the adjoint pairing for the chosen vectors. -/
theorem trust_ball_dual_witness (apply : X → Y) (target u : Y) (a dual : X)
    (unitU : ‖u‖ ≤ 1) (unitA : ‖a‖ ≤ 1)
    (pairing : inner ℝ dual a = inner ℝ u (apply a)) :
    max 0 (inner ℝ u target - ‖dual‖) ≤ ‖target - apply a‖ := by
  apply max_le (norm_nonneg _)
  have support : inner ℝ u (apply a) ≤ ‖dual‖ := by
    rw [← pairing]
    calc
      _ ≤ ‖dual‖ * ‖a‖ := real_inner_le_norm _ _
      _ ≤ ‖dual‖ * 1 := mul_le_mul_of_nonneg_left unitA (norm_nonneg _)
      _ = _ := mul_one _
  calc
    _ ≤ inner ℝ u target - inner ℝ u (apply a) := sub_le_sub_left support _
    _ = inner ℝ u (target - apply a) := (inner_sub_right _ _ _).symm
    _ ≤ ‖u‖ * ‖target - apply a‖ := real_inner_le_norm _ _
    _ ≤ 1 * ‖target - apply a‖ := mul_le_mul_of_nonneg_right unitU (norm_nonneg _)
    _ = _ := one_mul _

/-- The primal-dual gap splits into residual alignment and unit-ball support slacks. -/
theorem trust_ball_primal_dual_gap (apply : X → Y) (target u : Y) (a dual : X)
    (pairing : inner ℝ dual a = inner ℝ u (apply a)) :
    ‖target - apply a‖ - (inner ℝ u target - ‖dual‖) =
      (‖target - apply a‖ - inner ℝ u (target - apply a)) +
      (‖dual‖ - inner ℝ dual a) := by
  rw [inner_sub_right, pairing]
  abel

noncomputable def trustDistance (apply : X → Y) (target : Y) : ℝ :=
  sInf {e : ℝ | ∃ a : X, ‖a‖ ≤ 1 ∧ e = ‖target - apply a‖}

/-- The dual witness and any feasible coefficient provide an exact interval for the optimum. -/
theorem trust_ball_optimum_bracket (apply : X → Y) (target u : Y) (dual feasible : X)
    (unitU : ‖u‖ ≤ 1) (unitFeasible : ‖feasible‖ ≤ 1)
    (pairing : ∀ a, inner ℝ dual a = inner ℝ u (apply a)) :
    max 0 (inner ℝ u target - ‖dual‖) ≤ trustDistance apply target ∧
    trustDistance apply target ≤ ‖target - apply feasible‖ := by
  let residuals := {e : ℝ | ∃ a : X, ‖a‖ ≤ 1 ∧ e = ‖target - apply a‖}
  have sample : ‖target - apply feasible‖ ∈ residuals := ⟨feasible, unitFeasible, rfl⟩
  have bounded : BddBelow residuals := by
    refine ⟨0, ?_⟩
    rintro e ⟨a, _, rfl⟩
    exact norm_nonneg _
  refine ⟨le_csInf ⟨_, sample⟩ ?_, csInf_le bounded sample⟩
  rintro e ⟨a, unitA, rfl⟩
  exact trust_ball_dual_witness apply target u a dual unitU unitA (pairing a)

theorem adjoint_trust_ball_optimum_bracket [CompleteSpace X] [CompleteSpace Y]
    (B : X →L[ℝ] Y) (target u : Y) (feasible : X)
    (unitU : ‖u‖ ≤ 1) (unitFeasible : ‖feasible‖ ≤ 1) :
    max 0 (inner ℝ u target - ‖B.adjoint u‖) ≤ trustDistance B target ∧
    trustDistance B target ≤ ‖target - B feasible‖ :=
  trust_ball_optimum_bracket B target u (B.adjoint u) feasible unitU unitFeasible
    (fun a => B.adjoint_inner_left a u)

/-- Registered finite Taylor remainders convert a tangent mismatch into finite-response bounds. -/
theorem finite_write_mismatch_bracket (target linearCandidate finiteTarget finiteCandidate : Y)
    (beta lower targetError candidateError : ℝ)
    (lowerBound : lower ≤ ‖target - linearCandidate‖)
    (targetRemainder : ‖finiteTarget - beta • target‖ ≤ targetError)
    (candidateRemainder : ‖finiteCandidate - beta • linearCandidate‖ ≤ candidateError) :
    max 0 (|beta| * lower - (targetError + candidateError)) ≤ ‖finiteTarget - finiteCandidate‖ ∧
    ‖finiteTarget - finiteCandidate‖ ≤
      |beta| * ‖target - linearCandidate‖ + (targetError + candidateError) := by
  have remainder :
      ‖(finiteTarget - finiteCandidate) - beta • (target - linearCandidate)‖ ≤
        targetError + candidateError := by
    rw [show (finiteTarget - finiteCandidate) - beta • (target - linearCandidate) =
        (finiteTarget - beta • target) - (finiteCandidate - beta • linearCandidate) by
      rw [smul_sub]
      abel]
    exact (norm_sub_le _ _).trans (add_le_add targetRemainder candidateRemainder)
  have scaled : ‖beta • (target - linearCandidate)‖ = |beta| * ‖target - linearCandidate‖ := by
    rw [norm_smul, Real.norm_eq_abs]
  have lowScaled := mul_le_mul_of_nonneg_left lowerBound (abs_nonneg beta)
  have forward := norm_sub_norm_le (finiteTarget - finiteCandidate) (beta • (target - linearCandidate))
  have reverse := norm_sub_norm_le (beta • (target - linearCandidate)) (finiteTarget - finiteCandidate)
  rw [norm_sub_rev (beta • (target - linearCandidate)) (finiteTarget - finiteCandidate)] at reverse
  rw [scaled] at forward reverse
  exact ⟨max_le (norm_nonneg _) (by linarith only [reverse, remainder, lowScaled]),
    by linarith only [forward, remainder]⟩

/-- A certified nonzero tangent miss survives any finite remainders smaller than its scaled bound. -/
theorem adjoint_finite_write_exclusion [CompleteSpace X] [CompleteSpace Y]
    (B : X →L[ℝ] Y) (target u finiteTarget finiteCandidate : Y) (a : X)
    (beta targetError candidateError : ℝ)
    (unitU : ‖u‖ ≤ 1) (unitA : ‖a‖ ≤ 1)
    (targetRemainder : ‖finiteTarget - beta • target‖ ≤ targetError)
    (candidateRemainder : ‖finiteCandidate - beta • B a‖ ≤ candidateError) :
    max 0 (|beta| * max 0 (inner ℝ u target - ‖B.adjoint u‖) -
      (targetError + candidateError)) ≤ ‖finiteTarget - finiteCandidate‖ :=
  (finite_write_mismatch_bracket target (B a) finiteTarget finiteCandidate beta _
    targetError candidateError
    (trust_ball_dual_witness B target u a (B.adjoint u) unitU unitA (B.adjoint_inner_left a u))
    targetRemainder candidateRemainder).1

end KAM.WriteShadowTangent
