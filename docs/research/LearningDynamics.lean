import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.LinearAlgebra.Matrix.Rank
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Linarith

/-!
The row is the positive Dirichlet pseudocount plus observed transition counts.
These statements verify normalization and single-transition updates of the
predictive row once the pseudocount representation is supplied.
-/

namespace KAM.LearningDynamics

noncomputable def predictive {State : Type*} [Fintype State] (weights : State → ℝ) (next : State) : ℝ :=
  weights next / ∑ j, weights j

theorem posterior_normalized {State : Type*} [Fintype State] [Nonempty State]
    (weights : State → ℝ) (positive : ∀ j, 0 < weights j) :
    ∑ j, predictive weights j = 1 := by
  unfold predictive
  simp only [div_eq_mul_inv, ← Finset.sum_mul]
  exact mul_inv_cancel₀ (Finset.sum_pos (fun j _ => positive j) Finset.univ_nonempty).ne'

theorem observation_increases_predictive (count total : ℝ)
    (positiveTotal : 0 < total) (otherMass : count < total) :
    count / total < (count + 1) / (total + 1) := by
  have newTotal : 0 < total + 1 := by linarith
  rw [div_lt_div_iff₀ positiveTotal newTotal]
  nlinarith

theorem other_successor_decreases_predictive (count total : ℝ)
    (positiveCount : 0 < count) (positiveTotal : 0 < total) :
    count / (total + 1) < count / total := by
  have newTotal : 0 < total + 1 := by linarith
  rw [div_lt_div_iff₀ newTotal positiveTotal]
  nlinarith

/-- Setting a scalar residual gate to zero makes its output constant in an
expert coordinate, holding the rest of the computation fixed. -/
theorem zero_gate_zero_expert_derivative (x theta : ℝ) (memory : ℝ → ℝ) :
    HasDerivAt (fun w : ℝ => x + 0 * memory w) 0 theta := by
  simpa using (hasDerivAt_const theta x)

/-- The derivative with respect to an independent scalar gate can be nonzero
even at zero gate. -/
theorem independent_gate_derivative (base memory gate : ℝ) :
    HasDerivAt (fun w : ℝ => base + w * memory) memory gate := by
  have linear : HasDerivAt (fun w : ℝ => w) 1 gate := hasDerivAt_id gate
  simpa using (linear.mul_const memory).const_add base

/-- Equal sufficient counts at the same current state yield the same predictive row. -/
theorem equal_predictive_from_current_row {State : Type*} [Fintype State]
    (prior : State → State → ℝ) (a b : State → State → ℝ) (current next : State)
    (counts : ∀ j, a current j = b current j) :
    predictive (fun j => prior current j + a current j) next =
      predictive (fun j => prior current j + b current j) next := by
  have same : (fun j => prior current j + a current j) = (fun j => prior current j + b current j) := by
    funext j
    rw [counts j]
  rw [same]

/-- For a two-state symmetric unit prior the paths 0,0,0 and 0,1,0
give successor-zero probabilities 3/4 and 1/3 from the same final
state and position. Any one local prediction errs on at least one. -/
theorem same_last_state_probability_floor (p : ℚ) :
    5 / 24 ≤ max |p - 3 / 4| |p - 1 / 3| := by
  have h1 : (3 : ℚ) / 4 - p ≤ |p - 3 / 4| := by
    simpa only [neg_sub] using (neg_le_abs (p - 3 / 4))
  have h2 : p - 1 / 3 ≤ |p - 1 / 3| := le_abs_self _
  have h3 := le_max_left |p - (3 : ℚ) / 4| |p - 1 / 3|
  have h4 := le_max_right |p - (3 : ℚ) / 4| |p - 1 / 3|
  linarith

/-- Centering a live read by a frozen value preserves the live derivative
multiplied by the gate. -/
theorem centered_expert_derivative (x gate theta md : ℝ) (memory : ℝ → ℝ)
    (law : HasDerivAt memory md theta) :
    HasDerivAt (fun w => x + gate * (memory w - memory theta)) (gate * md) theta := by
  exact ((law.sub_const (memory theta)).const_mul gate).const_add x

/-- With two identical read functions the entire centered residual is
the identity as a function of the shared input. -/
theorem centered_input_derivative (gate h : ℝ) (memory : ℝ → ℝ) :
    HasDerivAt (fun x : ℝ => x + gate * (memory x - memory x)) 1 h := by
  simpa using (hasDerivAt_id h)

/-- Conditional expected one-hot log loss differs from oracle self-loss by the
finite KL expression. Individual classes' probabilities are the given weights. -/
theorem soft_target_cross_entropy_gap {Label : Type*} [Fintype Label] (p q : Label → ℝ) :
    (∑ j, p j * (-Real.log (q j))) - (∑ j, p j * (-Real.log (p j))) =
      ∑ j, p j * (Real.log (p j) - Real.log (q j)) := by
  rw [← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro j _
  ring

noncomputable def projectedGradientMean {Label : Type*} [Fintype Label] (p g : Label → ℝ) : ℝ :=
  ∑ j, p j * g j

noncomputable def directionalFisher {Label : Type*} [Fintype Label] (p g : Label → ℝ) : ℝ :=
  ∑ j, p j * (g j - projectedGradientMean p g) ^ 2

theorem projected_gradient_mean_shift {Label : Type*} [Fintype Label] (p g : Label → ℝ)
    (normalized : ∑ j, p j = 1) (c : ℝ) :
    projectedGradientMean p (fun j => g j + c) = projectedGradientMean p g + c := by
  simp only [projectedGradientMean, mul_add, Finset.sum_add_distrib, ← Finset.sum_mul, normalized, one_mul]

/-- A common directional logit-gradient shift cancels in the categorical Fisher. -/
theorem fisher_common_shift_invariant {Label : Type*} [Fintype Label] (p g : Label → ℝ)
    (normalized : ∑ j, p j = 1) (c : ℝ) :
    directionalFisher p (fun j => g j + c) = directionalFisher p g := by
  unfold directionalFisher
  rw [projected_gradient_mean_shift p g normalized c]
  apply Finset.sum_congr rfl
  intro j _
  ring

/-- One sine-cosine pair has a translation-invariant positional Gram term.
This says nothing about token-position cross terms. -/
theorem sinusoidal_pair_common_phase (t u delta : ℝ) :
    Real.sin (t + delta) * Real.sin (u + delta) +
      Real.cos (t + delta) * Real.cos (u + delta) = Real.cos (t - u) := by
  rw [add_comm, ← Real.cos_sub]
  congr 1
  ring

/-- A longer prefix can be supervised at the identical absolute phase. -/
theorem delayed_label_same_phase (start target delay : ℤ) :
    (start - delay) + (target + delay) = start + target := by ring

/-- A coordinate-wise preconditioner keeps disjoint gradient supports orthogonal. -/
theorem disjoint_gradient_preconditioned_dot {Parameter : Type*} [Fintype Parameter]
    (p g h : Parameter → ℝ) (disjoint : ∀ i, g i = 0 ∨ h i = 0) :
    ∑ i, h i * (p i * g i) = 0 := by
  apply Finset.sum_eq_zero
  intro i _
  rcases disjoint i with hg | hh
  · simp [hg]
  · simp [hh]

/-- The sign of a current-gradient update and that of a momentum update can differ
when the same task gradient is applied, even under positive scalar preconditioning. -/
theorem momentum_can_reverse_alignment (rate scale : ℝ)
    (positiveRate : 0 < rate) (positiveScale : 0 < scale) :
    -rate * scale * 1 < 0 ∧ 0 < -rate * scale * ((9 / 10 : ℝ) * (-1) + (1 / 10 : ℝ) * 1) := by
  constructor
  · have h := mul_pos positiveRate positiveScale
    nlinarith
  · have h := mul_pos positiveRate positiveScale
    nlinarith

/-- Rotating two arbitrary feature pairs through the same angle preserves their
inner product. The identity can be applied after the separate Q and K rotations. -/
theorem rotary_pair_common_phase (a b c d t : ℝ) :
    (a * Real.cos t - b * Real.sin t) * (c * Real.cos t - d * Real.sin t) +
      (a * Real.sin t + b * Real.cos t) * (c * Real.sin t + d * Real.cos t) = a * c + b * d := by
  calc
    _ = (a * c + b * d) * (Real.sin t ^ 2 + Real.cos t ^ 2) := by ring
    _ = _ := by rw [Real.sin_sq_add_cos_sq, mul_one]

/-- Under a fixed support set, normalized weight derivatives sum to zero.
The constant value read therefore factors through its remaining value differences. -/
theorem fixed_read_jacobian_factors {m n : Type*} [Fintype m] [Fintype n] {k : ℕ}
    (v : Matrix m (Fin (k + 1)) ℝ) (dw : Matrix (Fin (k + 1)) n ℝ)
    (zeroSum : ∀ j, ∑ i, dw i j = 0) :
    v * dw =
      (Matrix.of fun i (r : Fin k) => v i r.succ - v i 0) *
        (Matrix.of fun (r : Fin k) j => dw r.succ j) := by
  ext i j
  have hz := zeroSum j
  rw [Fin.sum_univ_succ] at hz
  have h0 : dw 0 j = -(∑ r : Fin k, dw r.succ j) := by linarith
  simp only [Matrix.mul_apply, Matrix.of_apply]
  rw [Fin.sum_univ_succ, h0]
  simp only [sub_mul, Finset.sum_sub_distrib, ← Finset.mul_sum]
  ring

/-- A differentiable constant-value read with k+1 fixed supports has
correction Jacobian rank at most k. -/
theorem fixed_read_jacobian_rank {m n : Type*} [Fintype m] [Fintype n] {k : ℕ}
    (v : Matrix m (Fin (k + 1)) ℝ) (dw : Matrix (Fin (k + 1)) n ℝ)
    (zeroSum : ∀ j, ∑ i, dw i j = 0) :
    (v * dw).rank ≤ k := by
  rw [fixed_read_jacobian_factors v dw zeroSum]
  exact (Matrix.rank_mul_le_left _ _).trans <| by
    simpa using (Matrix.rank_le_card_width
      (Matrix.of fun i (r : Fin k) => v i r.succ - v i 0))

/-- An additional fixed output projection cannot increase the local rank bound. -/
theorem projected_fixed_read_rank {l m n : Type*} [Fintype l] [Fintype m] [Fintype n] {k : ℕ}
    (up : Matrix l m ℝ) (v : Matrix m (Fin (k + 1)) ℝ)
    (dw : Matrix (Fin (k + 1)) n ℝ) (zeroSum : ∀ j, ∑ i, dw i j = 0) :
    (up * (v * dw)).rank ≤ k :=
  (Matrix.rank_mul_le_right _ _).trans (fixed_read_jacobian_rank v dw zeroSum)

/-- Averaging normalized candidate predictives with normalized hypothesis weights
gives a normalized predictive distribution. -/
theorem normalized_predictive_mixture {H S : Type*} [Fintype H] [Fintype S]
    (w : H → ℝ) (p : H → S → ℝ)
    (weight : ∑ h, w h = 1) (rows : ∀ h, ∑ s, p h s = 1) :
    ∑ s, ∑ h, w h * p h s = 1 := by
  rw [Finset.sum_comm]
  simpa [← Finset.mul_sum, rows] using weight

/-- Normalizing current hypothesis weights before incorporating an observation
does not change the next normalized posterior. -/
theorem sequential_normalization_cancels {H : Type*} [Fintype H]
    (w likelihood : H → ℝ) (norm : ℝ) (hn : norm ≠ 0)
    (positive : (∑ h, w h * likelihood h) ≠ 0) (x : H) :
    ((w x / norm) * likelihood x) / (∑ h, (w h / norm) * likelihood h) =
      (w x * likelihood x) / (∑ h, w h * likelihood h) := by
  have redistribute (h : H) : (w h / norm) * likelihood h = (w h * likelihood h) / norm := by ring
  have common : (∑ h, (w h / norm) * likelihood h) = (∑ h, w h * likelihood h) / norm := by
    calc
      _ = ∑ h, (w h * likelihood h) * norm⁻¹ := by
        apply Finset.sum_congr rfl
        intro h _
        rw [redistribute, div_eq_mul_inv]
      _ = _ := by rw [← Finset.sum_mul, div_eq_mul_inv]
  rw [common, redistribute]
  field_simp

/-- Along each differentiable path inside a normalized routing region,
the selected weight derivatives must sum to zero. -/
theorem normalized_weight_derivatives_sum_zero {K : Type*} [Fintype K]
    (weight : K → ℝ → ℝ) (derivative : K → ℝ) (x : ℝ)
    (smooth : ∀ k, HasDerivAt (weight k) (derivative k) x)
    (normalized : ∀ t, ∑ k, weight k t = 1) :
    ∑ k, derivative k = 0 := by
  have summed : HasDerivAt (fun t => ∑ k, weight k t) (∑ k, derivative k) x :=
    HasDerivAt.fun_sum (u := Finset.univ) (fun k _ => smooth k)
  have constant : (fun t => ∑ k, weight k t) = fun _ => (1 : ℝ) := funext normalized
  rw [constant] at summed
  exact summed.unique (hasDerivAt_const x (1 : ℝ))

/-- A fixed low-rank read cannot by itself implement a full-width identity correction. -/
theorem fixed_read_cannot_match_identity {m n : Type*} [Fintype m] [Fintype n] [DecidableEq n] {k : ℕ}
    (up : Matrix n m ℝ) (v : Matrix m (Fin (k + 1)) ℝ)
    (dw : Matrix (Fin (k + 1)) n ℝ) (zeroSum : ∀ j, ∑ i, dw i j = 0)
    (wide : k < Fintype.card n) :
    up * (v * dw) ≠ 1 := by
  intro equal
  have bound := projected_fixed_read_rank up v dw zeroSum
  rw [equal, Matrix.rank_one] at bound
  exact (not_le_of_gt wide) bound

/-- Equal predictive laws can share one state. Adding their unnormalized
weights leaves the full mixture numerator and denominator unchanged. -/
theorem combine_equal_hypothesis_mass (a b probability accumulated total : ℝ) :
    (accumulated + a * probability + b * probability) / (total + a + b) =
      (accumulated + (a + b) * probability) / (total + (a + b)) := by
  congr 1 <;> ring

/-- Algebra for the coverage of an unordered pair with two ordered rows.
The supplied sampling probabilities use a fixed-size uniform draw. -/
theorem two_orientation_coverage_gain (rows selected : ℝ) (nonzero : rows ≠ 0)
    (support : rows - 1 ≠ 0) :
    1 - (rows - selected) * (rows - selected - 1) / (rows * (rows - 1)) -
        selected / rows =
      selected * (rows - selected) / (rows * (rows - 1)) := by
  field_simp
  ring

theorem two_orientation_coverage_exceeds_one (rows selected : ℝ) (support : 1 < rows)
    (positive : 0 < selected) (proper : selected < rows) :
    selected / rows <
      1 - (rows - selected) * (rows - selected - 1) / (rows * (rows - 1)) := by
  have hrows : 0 < rows := lt_trans zero_lt_one support
  have hdenom : 0 < rows - 1 := sub_pos.mpr support
  have gain := two_orientation_coverage_gain rows selected hrows.ne' hdenom.ne'
  have value : 0 < selected * (rows - selected) / (rows * (rows - 1)) :=
    div_pos (mul_pos positive (sub_pos.mpr proper)) (mul_pos hrows hdenom)
  linarith

/-- If the reference-to-projection residual is orthogonal to each allowed
direction, it is orthogonal to every finite combination of those directions. -/
theorem orthogonal_to_support_combination {D K : Type*} [Fintype D] [Fintype K]
    (residual : D → ℝ) (directions : D → K → ℝ) (coefficients : K → ℝ)
    (orthogonal : ∀ k, ∑ d, residual d * directions d k = 0) :
    ∑ d, residual d * (∑ k, coefficients k * directions d k) = 0 := by
  simp only [Finset.mul_sum]
  rw [Finset.sum_comm]
  apply Finset.sum_eq_zero
  intro k _
  calc
    _ = ∑ d, coefficients k * (residual d * directions d k) := by
      apply Finset.sum_congr rfl
      intro d _
      ring
    _ = 0 := by rw [← Finset.mul_sum, orthogonal, mul_zero]

/-- The squared mismatch separates into the unavoidable orthogonal component
and the error of approximating the projection within the allowed span. -/
theorem support_span_squared_error_split {D : Type*} [Fintype D]
    (reference projection candidate : D → ℝ)
    (orthogonal : ∑ d, (reference d - projection d) * (projection d - candidate d) = 0) :
    (∑ d, (reference d - candidate d) ^ 2) =
      (∑ d, (reference d - projection d) ^ 2) + (∑ d, (projection d - candidate d) ^ 2) := by
  calc
    _ = ∑ d, ((reference d - projection d) ^ 2 + (projection d - candidate d) ^ 2 +
        2 * ((reference d - projection d) * (projection d - candidate d))) := by
      apply Finset.sum_congr rfl
      intro d _
      ring
    _ = _ := by
      rw [Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.mul_sum, orthogonal, mul_zero, add_zero]

/-- For any fixed value-difference span, the reference residual outside the
span gives a columnwise squared-error lower bound for every candidate there. -/
theorem support_span_frobenius_error_bound {D K C : Type*} [Fintype D] [Fintype K] [Fintype C]
    (reference projection candidate : D → C → ℝ) (directions : D → K → ℝ)
    (coefficients : K → C → ℝ)
    (inSpan : ∀ d c, projection d c - candidate d c = ∑ k, coefficients k c * directions d k)
    (orthogonal : ∀ c k, ∑ d, (reference d c - projection d c) * directions d k = 0) :
    (∑ c, ∑ d, (reference d c - projection d c) ^ 2) ≤
      ∑ c, ∑ d, (reference d c - candidate d c) ^ 2 := by
  apply Finset.sum_le_sum
  intro c _
  have ho : ∑ d, (reference d c - projection d c) * (projection d c - candidate d c) = 0 := by
    simp only [inSpan]
    exact orthogonal_to_support_combination
      (fun d => reference d c - projection d c) directions (fun k => coefficients k c) (orthogonal c)
  rw [support_span_squared_error_split (fun d => reference d c) (fun d => projection d c)
    (fun d => candidate d c) ho]
  exact le_add_of_nonneg_right (Finset.sum_nonneg (fun d _ => sq_nonneg (projection d c - candidate d c)))

/-- Changing only a named subset of cases can increase the total retained
energy by at most the size of that subset times a per-case upper bound. -/
theorem support_repair_total_bound {Case : Type*} [Fintype Case] [DecidableEq Case]
    (changed : Finset Case) (before after : Case → ℝ) (cap : ℝ)
    (nonnegative : ∀ i, 0 ≤ before i) (limited : ∀ i ∈ changed, after i ≤ cap)
    (unchanged : ∀ i ∉ changed, after i = before i) :
    (∑ i, after i) ≤ (∑ i, before i) + (changed.card : ℝ) * cap := by
  have h : (∑ i, (after i - before i)) ≤ (∑ i, if i ∈ changed then cap else 0) := by
    apply Finset.sum_le_sum
    intro i _
    by_cases inside : i ∈ changed
    · simpa [inside] using (sub_le_self (after i) (nonnegative i)).trans (limited i inside)
    · simp [inside, unchanged i inside]
  have count : (∑ i, if i ∈ changed then cap else 0) = (changed.card : ℝ) * cap := by
    rw [← Finset.sum_filter]
    have equal : Finset.univ.filter (fun i => i ∈ changed) = changed := by ext i; simp
    simp [equal, nsmul_eq_mul]
  rw [Finset.sum_sub_distrib, count] at h
  linarith

end KAM.LearningDynamics
