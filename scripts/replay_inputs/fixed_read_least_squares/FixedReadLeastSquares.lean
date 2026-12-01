import Mathlib.Analysis.InnerProductSpace.LinearMap
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Comp
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.SpecificLimits.Normed
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Exact real-arithmetic descent for one fixed expert read and target.

The read coefficient vector includes the fixed support weights. The optimizer is
plain constant-step gradient descent on a single repeated scalar least-squares
objective. A second certificate addresses affine route scores and a routed
implementation whose selected branch really uses that same fixed read and update.
-/

noncomputable section

namespace KAM.FixedReadLeastSquares

open scoped BigOperators InnerProductSpace Topology
open Filter

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

def residual (a : E) (y : ℝ) (w : E) : ℝ := ⟪a, w⟫_ℝ - y

def loss (a : E) (y : ℝ) (w : E) : ℝ := (residual a y w) ^ 2 / 2

def gradientStep (a : E) (y η : ℝ) (w : E) : E :=
  w - (η * residual a y w) • a

def shrink (a : E) (η : ℝ) : ℝ := 1 - η * ‖a‖ ^ 2

def path (step : E → E) (start : E) : ℕ → E
  | 0 => start
  | n + 1 => step (path step start n)

def fixedPath (a : E) (y η : ℝ) (start : E) : ℕ → E :=
  path (gradientStep a y η) start

def lineCoefficient (a : E) (η : ℝ) (n : ℕ) : ℝ :=
  (1 - (shrink a η) ^ n) / ‖a‖ ^ 2

/-- The scalar residual times the fixed read vector is the ambient gradient. -/
theorem loss_derivative (a : E) (y : ℝ) (w : E) :
    HasFDerivAt (loss a y) (innerSL ℝ (residual a y w • a)) w := by
  have h : HasDerivAt (fun t : ℝ => (t-y)^2 / 2) (⟪a,w⟫_ℝ-y) ⟪a,w⟫_ℝ := by
    convert (((hasDerivAt_id ⟪a,w⟫_ℝ).sub_const y).pow 2).div_const 2 using 1
    simp only [id_eq]
    ring
  convert h.comp_hasFDerivAt w (innerSL ℝ a).hasFDerivAt using 1
  ext z
  simp [residual]

/-- The residual update is an exact scalar contraction factor. -/
theorem residual_after_step (a : E) (y η : ℝ) (w : E) :
    residual a y (gradientStep a y η w) = shrink a η * residual a y w := by
  simp only [residual, gradientStep, shrink, inner_sub_right, real_inner_smul_right, real_inner_self_eq_norm_sq]
  ring

/-- The strict real step interval allows contraction, including an oscillatory half. -/
theorem strict_residual_contraction (a : E) (y η : ℝ) (w : E)
    (lower : 0 < η * ‖a‖ ^ 2) (upper : η * ‖a‖ ^ 2 < 2)
    (nonzero : residual a y w ≠ 0) :
    |residual a y (gradientStep a y η w)| < |residual a y w| := by
  have h : |shrink a η| < 1 := by
    unfold shrink
    exact abs_lt.mpr ⟨by linarith, by linarith⟩
  rw [residual_after_step, abs_mul]
  simpa using mul_lt_mul_of_pos_right h (abs_pos.mpr nonzero)

/-- The residual is geometric at every iterate of the fixed update. -/
theorem residual_geometric (a : E) (y η : ℝ) (start : E) (n : ℕ) :
    residual a y (fixedPath a y η start n) = (shrink a η)^n * residual a y start := by
  induction n with
  | zero => simp [fixedPath, path]
  | succ n ih =>
      change residual a y (gradientStep a y η (fixedPath a y η start n)) = _
      rw [residual_after_step, ih, pow_succ]
      ring

/-- Residual convergence holds throughout the same strict step interval. -/
theorem residual_tends_to_zero (a : E) (y η : ℝ) (start : E)
    (lower : 0 < η * ‖a‖ ^ 2) (upper : η * ‖a‖ ^ 2 < 2) :
    Tendsto (fun n => residual a y (fixedPath a y η start n)) atTop (𝓝 0) := by
  have h : |shrink a η| < 1 := by
    unfold shrink
    exact abs_lt.mpr ⟨by linarith, by linarith⟩
  simp only [residual_geometric]
  simpa using (tendsto_pow_atTop_nhds_zero_of_abs_lt_one h).mul_const (residual a y start)

omit [InnerProductSpace ℝ E] in
private theorem line_coefficient_succ (a : E) (η : ℝ) (n : ℕ) (nonzero : ‖a‖ ^ 2 ≠ 0) :
    lineCoefficient a η (n+1) = lineCoefficient a η n + η*(shrink a η)^n := by
  unfold lineCoefficient
  rw [pow_succ]
  have h : (shrink a η)^n * shrink a η = (shrink a η)^n - η*(shrink a η)^n*‖a‖^2 := by
    nth_rw 2 [shrink]
    ring
  rw [h]
  apply (div_eq_iff nonzero).mpr
  rw [add_mul, div_mul_cancel₀ _ nonzero]
  ring

/-- The fixed-read parameters move along just the read direction. -/
theorem exact_path (a : E) (y η : ℝ) (start : E) (n : ℕ) (nonzero : ‖a‖ ^ 2 ≠ 0) :
    fixedPath a y η start n = start - (lineCoefficient a η n * residual a y start) • a := by
  induction n with
  | zero => simp [fixedPath, path, lineCoefficient]
  | succ n ih =>
      have atResidual := residual_geometric a y η start n
      change gradientStep a y η (fixedPath a y η start n) = _
      unfold gradientStep
      rw [atResidual, ih, line_coefficient_succ a η n nonzero, ← sub_add_eq_sub_sub, ← add_smul]
      congr 2
      ring

omit [InnerProductSpace ℝ E] in
private theorem line_coefficient_bounds (a : E) (η : ℝ) (t horizon : ℕ)
    (before : t ≤ horizon) (normPos : 0 < ‖a‖ ^ 2)
    (lower : 0 ≤ η * ‖a‖ ^ 2) (upper : η * ‖a‖ ^ 2 ≤ 1) :
    0 ≤ lineCoefficient a η t ∧ lineCoefficient a η t ≤ lineCoefficient a η horizon := by
  have qNonneg : 0 ≤ shrink a η := by unfold shrink; linarith
  have qUpper : shrink a η ≤ 1 := by unfold shrink; linarith
  have powerUp : (shrink a η)^t ≤ 1 := pow_le_one₀ qNonneg qUpper
  have powerOrder : (shrink a η)^horizon ≤ (shrink a η)^t := pow_le_pow_of_le_one qNonneg qUpper before
  exact ⟨div_nonneg (sub_nonneg.mpr powerUp) normPos.le,
    div_le_div_of_nonneg_right (sub_le_sub_left powerOrder _) normPos.le⟩

/-- In the nonoscillatory range the cumulative path length is exactly radial. -/
theorem cumulative_path_length (a : E) (y η : ℝ) (start : E) (n : ℕ)
    (normPos : 0 < ‖a‖ ^ 2) (stepNonneg : 0 ≤ η) (upper : η * ‖a‖ ^ 2 ≤ 1) :
    ∑ t ∈ Finset.range n, ‖fixedPath a y η start (t+1) - fixedPath a y η start t‖ =
      lineCoefficient a η n * |residual a y start| * ‖a‖ := by
  have qNonneg : 0 ≤ shrink a η := by unfold shrink; linarith
  induction n with
  | zero => simp [lineCoefficient]
  | succ n ih =>
      rw [Finset.sum_range_succ, ih, line_coefficient_succ _ _ _ normPos.ne']
      have h : fixedPath a y η start (n+1) - fixedPath a y η start n =
          -((η * residual a y (fixedPath a y η start n)) • a) := by
        change gradientStep a y η (fixedPath a y η start n) - fixedPath a y η start n = _
        unfold gradientStep
        abel
      rw [h, norm_neg, norm_smul, Real.norm_eq_abs, abs_mul, abs_of_nonneg stepNonneg,
        residual_geometric, abs_mul, abs_of_nonneg (pow_nonneg qNonneg _)]
      ring

def affineScore {I : Type*} (probe : I → E) (bias : I → ℝ) (w : E) (i : I) : ℝ :=
  bias i + ⟪probe i, w⟫_ℝ

/-- An affine score difference moves with a signed, measurable slope on the read line. -/
theorem affine_gap_along_path {I : Type*} (a : E) (y η : ℝ) (start : E)
    (probe : I → E) (bias : I → ℝ) (i j : I) (t : ℕ) (nonzero : ‖a‖ ^ 2 ≠ 0) :
    affineScore probe bias (fixedPath a y η start t) i - affineScore probe bias (fixedPath a y η start t) j =
      (affineScore probe bias start i - affineScore probe bias start j) +
        lineCoefficient a η t * (residual a y start * (⟪probe j, a⟫_ℝ - ⟪probe i, a⟫_ℝ)) := by
  rw [exact_path a y η start t nonzero]
  simp only [affineScore, inner_sub_right, real_inner_smul_right]
  ring

private theorem positive_on_interval (base slope t endpoint : ℝ) (nonneg : 0 ≤ t)
    (before : t ≤ endpoint) (initial : 0 < base) (terminal : 0 < base+endpoint*slope) :
    0 < base+t*slope := by
  by_cases h : 0 ≤ slope
  · exact lt_of_lt_of_le initial (le_add_of_nonneg_right (mul_nonneg nonneg h))
  · exact terminal.trans_le (add_le_add_left (mul_le_mul_of_nonpos_right before (le_of_not_ge h)) _)

/-- Check the initial and analytic terminal scores to certify every prefix margin. -/
theorem affine_gap_positive_through_horizon {I : Type*} (a : E) (y η : ℝ) (start : E)
    (probe : I → E) (bias : I → ℝ) (i j : I) (horizon t : ℕ) (before : t ≤ horizon)
    (normPos : 0 < ‖a‖ ^ 2) (lower : 0 ≤ η * ‖a‖ ^ 2) (upper : η * ‖a‖ ^ 2 ≤ 1)
    (initial : affineScore probe bias start j < affineScore probe bias start i)
    (terminal : affineScore probe bias (fixedPath a y η start horizon) j <
      affineScore probe bias (fixedPath a y η start horizon) i) :
    affineScore probe bias (fixedPath a y η start t) j <
      affineScore probe bias (fixedPath a y η start t) i := by
  have terminalGap := sub_pos.mpr terminal
  rw [affine_gap_along_path _ _ _ _ _ _ _ _ _ normPos.ne'] at terminalGap
  apply sub_pos.mp
  rw [affine_gap_along_path _ _ _ _ _ _ _ _ _ normPos.ne']
  obtain ⟨nonneg, range⟩ := line_coefficient_bounds a η t horizon before normPos lower upper
  exact positive_on_interval _ _ _ _ nonneg range (sub_pos.mpr initial) terminalGap

def separated {I : Type*} (eligible keep : Finset I) (probe : I → E) (bias : I → ℝ) (w : E) : Prop :=
  ∀ i ∈ keep, ∀ j ∈ eligible, j ∉ keep → affineScore probe bias w j < affineScore probe bias w i

/-- An actual routed trajectory follows the analytic fixed-read path through the
horizon when the selected fixed-width cell uses that gradient step. -/
theorem routed_path_certified_from_endpoints {I : Type*} (a : E) (y η : ℝ) (start : E)
    (eligible keep : Finset I) (probe : I → E) (bias : I → ℝ) (horizon : ℕ)
    (choose : E → Finset I) (routedStep : E → E)
    (normPos : 0 < ‖a‖ ^ 2) (lower : 0 ≤ η * ‖a‖ ^ 2) (upper : η * ‖a‖ ^ 2 ≤ 1)
    (initial : separated eligible keep probe bias start)
    (terminal : separated eligible keep probe bias (fixedPath a y η start horizon))
    (sound : ∀ w, separated eligible keep probe bias w → choose w = keep)
    (correctBranch : ∀ w, choose w = keep → routedStep w = gradientStep a y η w) :
    ∀ t ≤ horizon, path routedStep start t = fixedPath a y η start t ∧
      choose (path routedStep start t) = keep := by
  have sep (t : ℕ) (ht : t ≤ horizon) : separated eligible keep probe bias (fixedPath a y η start t) := by
    intro i hi j hj outside
    exact affine_gap_positive_through_horizon a y η start probe bias i j horizon t ht normPos lower upper
      (initial i hi j hj outside) (terminal i hi j hj outside)
  intro t
  induction t with
  | zero =>
      intro _
      exact ⟨rfl, sound start initial⟩
  | succ t ih =>
      intro ht
      obtain ⟨agrees, branch⟩ := ih (Nat.le_of_succ_le ht)
      have next : path routedStep start (t+1) = fixedPath a y η start (t+1) := by
        change routedStep (path routedStep start t) = gradientStep a y η (fixedPath a y η start t)
        rw [correctBranch _ branch, agrees]
      exact ⟨next, next ▸ sound _ (sep (t+1) ht)⟩

/-- A step can contract the residual while crossing an affine margin inside the
horizon. Positive endpoints alone are insufficient in the oscillatory range. -/
theorem oscillatory_contraction_can_cross_inside_horizon :
    let w := fixedPath (E := ℝ) 1 0 (3/2) 1
    let gap := fun x : ℝ => 1/10 + (9/10)*x
    |shrink (1:ℝ) (3/2)| < 1 ∧ 0 < gap (w 0) ∧ gap (w 1) < 0 ∧ 0 < gap (w 2) := by
  have innerOne (x : ℝ) : ⟪(1 : ℝ), x⟫_ℝ = x := by simp [RCLike.inner_apply]
  norm_num [fixedPath, path, gradientStep, residual, innerOne, shrink, smul_eq_mul]
  rw [abs_of_nonneg (by norm_num : 0 ≤ (1:ℝ)/2)]
  norm_num

end KAM.FixedReadLeastSquares
