import FixedReadLeastSquares

/-! The first step gives the farthest excursion for a non-expansive oscillating
least-squares residual. Strict separation at steps zero and one is exactly the
all-horizon positive affine-margin test for the fixed branch. -/

noncomputable section

namespace KAM.FixedReadSignedStep

open KAM.FixedReadLeastSquares
open scoped InnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Powers of a non-expansive, nonpositive factor stay between its first power
and one. Both endpoints occur, including when the factor is minus one. -/
theorem nonpositive_powers_in_first_step_envelope {q : ℝ} (lower : -1 ≤ q)
    (upper : q ≤ 0) (n : ℕ) : q ≤ q ^ n ∧ q ^ n ≤ 1 := by
  have absLe : |q| ≤ 1 := abs_le.mpr ⟨lower, upper.trans (by norm_num)⟩
  have powerUpper (m : ℕ) : q ^ m ≤ 1 := by
    refine (le_abs_self (q ^ m)).trans ?_
    rw [abs_pow]
    exact pow_le_one₀ (abs_nonneg q) absLe
  refine ⟨?_, powerUpper n⟩
  cases n with
  | zero => simpa using upper.trans (by norm_num : (0 : ℝ) ≤ 1)
  | succ m =>
      rw [pow_succ]
      simpa using mul_le_mul_of_nonpos_right (powerUpper m) upper

omit [InnerProductSpace ℝ E] in
/-- The exact path coordinate at time one is the plain step size. -/
theorem line_coefficient_first (a : E) (η : ℝ) (positive : 0 < ‖a‖ ^ 2) :
    lineCoefficient a η 1 = η := by
  unfold lineCoefficient shrink
  simp only [pow_one]
  rw [show 1 - (1 - η * ‖a‖ ^ 2) = η * ‖a‖ ^ 2 by ring]
  exact mul_div_cancel_right₀ η positive.ne'

omit [InnerProductSpace ℝ E] in
/-- With scaled step between one and two, all fixed-path coordinates stay
between the initial and first-step coordinates. -/
theorem signed_line_coefficient_envelope (a : E) (η : ℝ) (n : ℕ)
    (normPos : 0 < ‖a‖ ^ 2) (lower : 1 ≤ η * ‖a‖ ^ 2) (upper : η * ‖a‖ ^ 2 ≤ 2) :
    0 ≤ lineCoefficient a η n ∧ lineCoefficient a η n ≤ lineCoefficient a η 1 := by
  obtain ⟨powerLower, powerUpper⟩ := nonpositive_powers_in_first_step_envelope (q := shrink a η)
    (by unfold shrink; linarith) (by unfold shrink; linarith) n
  simpa only [lineCoefficient, pow_one] using And.intro
    (div_nonneg (sub_nonneg.mpr powerUpper) normPos.le)
    (div_le_div_of_nonneg_right (sub_le_sub_left powerLower 1) normPos.le)

/-- Two exact score checks suffice for every step of the oscillating fixed path. -/
theorem oscillating_affine_gap_positive_all_steps {I : Type*} (a : E) (y η : ℝ) (start : E)
    (probe : I → E) (bias : I → ℝ) (i j : I) (t : ℕ) (normPos : 0 < ‖a‖ ^ 2)
    (lower : 1 ≤ η * ‖a‖ ^ 2) (upper : η * ‖a‖ ^ 2 ≤ 2)
    (initial : affineScore probe bias start j < affineScore probe bias start i)
    (first : affineScore probe bias (fixedPath a y η start 1) j <
      affineScore probe bias (fixedPath a y η start 1) i) :
    affineScore probe bias (fixedPath a y η start t) j <
      affineScore probe bias (fixedPath a y η start t) i := by
  have firstGap := sub_pos.mpr first
  rw [affine_gap_along_path a y η start probe bias i j 1 normPos.ne'] at firstGap
  apply sub_pos.mp
  rw [affine_gap_along_path a y η start probe bias i j t normPos.ne']
  obtain ⟨nonneg, before⟩ := signed_line_coefficient_envelope a η t normPos lower upper
  let slope : ℝ := residual a y start * (⟪probe j, a⟫_ℝ - ⟪probe i, a⟫_ℝ)
  change 0 < (affineScore probe bias start i - affineScore probe bias start j) +
    lineCoefficient a η t * slope
  by_cases nonnegSlope : 0 ≤ slope
  · exact (sub_pos.mpr initial).trans_le (le_add_of_nonneg_right (mul_nonneg nonneg nonnegSlope))
  · exact firstGap.trans_le (add_le_add_left (mul_le_mul_of_nonpos_right before (le_of_not_ge nonnegSlope)) _)

/-- Step zero and step one are also necessary for strict all-horizon separation. -/
theorem oscillating_fixed_path_separation_iff {I : Type*} (a : E) (y η : ℝ) (start : E)
    (eligible keep : Finset I) (probe : I → E) (bias : I → ℝ) (normPos : 0 < ‖a‖ ^ 2)
    (lower : 1 ≤ η * ‖a‖ ^ 2) (upper : η * ‖a‖ ^ 2 ≤ 2) :
    (∀ t, separated eligible keep probe bias (fixedPath a y η start t)) ↔
      separated eligible keep probe bias start ∧
        separated eligible keep probe bias (fixedPath a y η start 1) := by
  constructor
  · intro all
    exact ⟨all 0, all 1⟩
  · rintro ⟨startSep, firstSep⟩ t i hi j hj outside
    exact oscillating_affine_gap_positive_all_steps a y η start probe bias i j t normPos lower upper
      (startSep i hi j hj outside) (firstSep i hi j hj outside)

/-- If the routed branch implements the fixed step, the same certified route is
used at all horizons despite oscillation. -/
theorem signed_routed_path_certified_from_first_step {I : Type*} (a : E) (y η : ℝ) (start : E)
    (eligible keep : Finset I) (probe : I → E) (bias : I → ℝ)
    (choose : E → Finset I) (routedStep : E → E)
    (normPos : 0 < ‖a‖ ^ 2) (lower : 1 ≤ η * ‖a‖ ^ 2) (upper : η * ‖a‖ ^ 2 ≤ 2)
    (initial : separated eligible keep probe bias start)
    (first : separated eligible keep probe bias (fixedPath a y η start 1))
    (sound : ∀ w, separated eligible keep probe bias w → choose w = keep)
    (correctBranch : ∀ w, choose w = keep → routedStep w = gradientStep a y η w) :
    ∀ t, path routedStep start t = fixedPath a y η start t ∧
      choose (path routedStep start t) = keep := by
  have sep := (oscillating_fixed_path_separation_iff a y η start eligible keep probe bias normPos lower upper).mpr
    ⟨initial, first⟩
  intro t
  induction t with
  | zero => exact ⟨rfl, sound start initial⟩
  | succ t ih =>
      have next : path routedStep start (t+1) = fixedPath a y η start (t+1) := by
        change routedStep (path routedStep start t) = gradientStep a y η (fixedPath a y η start t)
        rw [correctBranch _ ih.2, ih.1]
      exact ⟨next, next ▸ sound _ (sep (t+1))⟩

end KAM.FixedReadSignedStep
