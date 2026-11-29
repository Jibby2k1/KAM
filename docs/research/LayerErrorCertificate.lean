import Mathlib.Analysis.Normed.Group.Basic
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
### Local certificates for differences between two exact stack executions

Each layer has a reference map and an alternate map. The comparison can be
local to the reference state and can have a different radius at each layer.
A hard router can supply such a local radius from a strict selection gap.
Actual floating-point errors and layer gains must be established separately.
-/

namespace KAM.LayerErrorCertificate

structure Layer (State : Type*) where
  reference : State → State
  alternate : State → State
  gain : ℝ
  innovation : ℝ
  radius : ℝ

variable {State : Type*}

def run (choose : Layer State → State → State) : List (Layer State) → State → State
  | [], state => state
  | step :: rest, state => run choose rest (choose step state)

def Layer.nextBudget (step : Layer State) (budget : ℝ) : ℝ :=
  step.gain * budget + step.innovation

def propagate : List (Layer State) → ℝ → ℝ
  | [], budget => budget
  | step :: rest, budget => propagate rest (step.nextBudget budget)

def totalGain : List (Layer State) → ℝ
  | [] => 1
  | step :: rest => totalGain rest * step.gain

def totalInnovation : List (Layer State) → ℝ
  | [] => 0
  | step :: rest => totalGain rest * step.innovation + totalInnovation rest

/-- Contributions from a layer are multiplied only by gains of downstream layers. -/
theorem propagated_budget_formula (steps : List (Layer State)) (initial : ℝ) :
    propagate steps initial = totalGain steps * initial + totalInnovation steps := by
  induction steps generalizing initial with
  | nil => simp [propagate, totalGain, totalInnovation]
  | cons step rest ih =>
      rw [propagate, ih]
      simp only [Layer.nextBudget, totalGain, totalInnovation]
      ring

theorem run_append (choose : Layer State → State → State) (first rest : List (Layer State))
    (initial : State) : run choose (first ++ rest) initial = run choose rest (run choose first initial) := by
  induction first generalizing initial with
  | nil => rfl
  | cons step tail ih => exact ih (choose step initial)

theorem budget_append (first rest : List (Layer State)) (initial : ℝ) :
    propagate (first ++ rest) initial = propagate rest (propagate first initial) := by
  induction first generalizing initial with
  | nil => rfl
  | cons step tail ih => exact ih (step.nextBudget initial)

section Normed

variable [SeminormedAddCommGroup State]

def Layer.validAt (step : Layer State) (anchor : State) (budget : ℝ) : Prop :=
  0 ≤ step.gain ∧ budget ≤ step.radius ∧
    (∀ y, ‖y - anchor‖ ≤ step.radius →
      ‖step.reference y - step.reference anchor‖ ≤ step.gain * ‖y - anchor‖) ∧
    (∀ y, ‖y - anchor‖ ≤ step.radius → ‖step.alternate y - step.reference y‖ ≤ step.innovation)

def checked : List (Layer State) → State → ℝ → Prop
  | [], _, _ => True
  | step :: rest, anchor, budget =>
    step.validAt anchor budget ∧ checked rest (step.reference anchor) (step.nextBudget budget)

/-- Drift stays bounded by the certified local variation plus the layer's implementation error. -/
theorem one_layer_error (step : Layer State) (anchor active : State) (budget : ℝ)
    (certificate : step.validAt anchor budget) (inRange : ‖active - anchor‖ ≤ budget) :
    ‖step.alternate active - step.reference anchor‖ ≤ step.nextBudget budget := by
  obtain ⟨gain, radius, reference, alternate⟩ := certificate
  have inside := inRange.trans radius
  calc
    _ ≤ ‖step.alternate active - step.reference active‖ + ‖step.reference active - step.reference anchor‖ :=
      by simpa only [dist_eq_norm] using
        dist_triangle (step.alternate active) (step.reference active) (step.reference anchor)
    _ ≤ step.innovation + step.gain * ‖active - anchor‖ := add_le_add (alternate _ inside) (reference _ inside)
    _ ≤ step.nextBudget budget := by
      rw [Layer.nextBudget]
      linarith [mul_le_mul_of_nonneg_left inRange gain]

/-- A complete stack certificate is checked along the reference path, layer by layer. -/
theorem stack_error (steps : List (Layer State)) (anchor active : State) (budget : ℝ)
    (certificate : checked steps anchor budget) (inRange : ‖active - anchor‖ ≤ budget) :
    ‖run Layer.alternate steps active - run Layer.reference steps anchor‖ ≤ propagate steps budget := by
  induction steps generalizing anchor active budget with
  | nil => exact inRange
  | cons step rest ih =>
      exact ih (step.reference anchor) (step.alternate active) (step.nextBudget budget)
        certificate.2 (one_layer_error step anchor active budget certificate.1 inRange)

/-- Adjacent certified segments can be composed using the first segment's output and budget. -/
theorem checked_append (first rest : List (Layer State)) (anchor : State) (budget : ℝ) :
    checked (first ++ rest) anchor budget ↔ checked first anchor budget ∧
      checked rest (run Layer.reference first anchor) (propagate first budget) := by
  induction first generalizing anchor budget with
  | nil => simp [checked, run, propagate]
  | cons step tail ih =>
      simp only [List.cons_append, checked, run, propagate, ih, and_assoc]

/-- A residual update adds at most the incoming error to the nonlinear branch error. -/
theorem residual_error (reference alternate : State → State) (anchor active : State)
    (gain addError budget : ℝ) (incoming : ‖active - anchor‖ ≤ budget)
    (branch : ‖alternate active - reference anchor‖ ≤ gain * budget + addError) :
    ‖(active + alternate active) - (anchor + reference anchor)‖ ≤ (1 + gain) * budget + addError := by
  have reordered : (active + alternate active) - (anchor + reference anchor) =
      (active - anchor) + (alternate active - reference anchor) := by abel
  rw [reordered]
  calc
    _ ≤ ‖active - anchor‖ + ‖alternate active - reference anchor‖ := norm_add_le _ _
    _ ≤ budget + (gain * budget + addError) := add_le_add incoming branch
    _ = _ := by ring

/-- A layer-by-layer budget and a final pairwise logit sensitivity certify a unique output token. -/
theorem stack_preserves_winner {Token : Type*} (steps : List (Layer State)) (anchor active : State)
    (budget : ℝ) (certificate : checked steps anchor budget) (inRange : ‖active - anchor‖ ≤ budget)
    (logit : State → Token → ℝ) (winner : Token) (sensitivity : ℝ) (nonnegative : 0 ≤ sensitivity)
    (localMargin : ∀ a b t, t ≠ winner →
      |(logit a winner - logit a t) - (logit b winner - logit b t)| ≤ sensitivity * ‖a - b‖)
    (strict : ∀ t, t ≠ winner → sensitivity * propagate steps budget <
      logit (run Layer.reference steps anchor) winner - logit (run Layer.reference steps anchor) t) :
    ∀ t, t ≠ winner → logit (run Layer.alternate steps active) t < logit (run Layer.alternate steps active) winner := by
  intro t other
  have drift := stack_error steps anchor active budget certificate inRange
  have margin := abs_le.mp (localMargin (run Layer.alternate steps active) (run Layer.reference steps anchor) t other)
  have limit := mul_le_mul_of_nonneg_left drift nonnegative
  linarith [margin.1, strict t other]

end Normed

end KAM.LayerErrorCertificate
