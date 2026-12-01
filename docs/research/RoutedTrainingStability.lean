import Mathlib.Algebra.BigOperators.Intervals
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Topology.MetricSpace.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
### Conditional error propagation through a finite routed training run

State can include weights, optimizer moments and any other persistent numerical
state. The time-indexed maps can hold the shared batches and learning-rate
schedule. The cell label can hold every hard routing decision needed by the
update at that step. The hypotheses concern the chosen metric and the common
branch map, with separately bounded same-input implementation defects.

`ProtectedShortlist.lean` gives one-step layer drift and induction through an
arbitrary supplied budget. `HardRouterStability.lean` certifies an exact top-k
set from a strict score margin. This module gives the closed-form trajectory
budget and couples it to a simultaneous finite route-cell certificate.
-/

namespace KAM.RoutedTrainingStability

open scoped BigOperators

variable {State Cell : Type*}

/-- A routed update has a discrete branch choice and a per-branch transition. -/
structure RoutedUpdate (State Cell : Type*) where
  cell : ℕ → State → Cell
  step : ℕ → Cell → State → State

/-- Run the same time-indexed update repeatedly from one starting state. -/
def trajectory (update : RoutedUpdate State Cell) (start : State) : ℕ → State
  | 0 => start
  | t + 1 =>
    let current := trajectory update start t
    update.step t (update.cell t current) current

/-- The local error at time `t` first contributes to the state at `t+1`. -/
noncomputable def errorBudget (L defect : ℕ → ℝ) (initial : ℝ) : ℕ → ℝ
  | 0 => initial
  | t + 1 => L t * errorBudget L defect initial t + defect t

/-- Earlier errors are multiplied only by the subsequent local amplification factors. -/
theorem error_budget_eq_product_sum (L defect : ℕ → ℝ) (initial : ℝ) (t : ℕ) :
    errorBudget L defect initial t =
      initial * (∏ j ∈ Finset.range t, L j) +
        ∑ i ∈ Finset.range t, defect i * (∏ j ∈ Finset.Ico (i+1) t, L j) := by
  induction t with
  | zero => simp [errorBudget]
  | succ t ih =>
    have shift :
        (∑ i ∈ Finset.range t, defect i * (∏ j ∈ Finset.Ico (i+1) (t+1), L j)) =
          (∑ i ∈ Finset.range t, defect i * (∏ j ∈ Finset.Ico (i+1) t, L j)) * L t := by
      rw [Finset.sum_mul]
      apply Finset.sum_congr rfl
      intro i hi
      rw [Finset.prod_Ico_succ_top (Finset.mem_range.mp hi)]
      ring
    rw [errorBudget, ih, Finset.prod_range_succ, Finset.sum_range_succ, shift]
    simp only [Finset.Ico_self, Finset.prod_empty, mul_one]
    ring

/-- For a nonexpansive prefix, a uniform per-step defect gives a linear bound. -/
theorem nonexpansive_budget_bound (L defect : ℕ → ℝ) (initial cap : ℝ)
    (hi : 0 ≤ initial) (hc : 0 ≤ cap) (t : ℕ)
    (factor : ∀ j < t, 0 ≤ L j ∧ L j ≤ 1)
    (defects : ∀ j < t, defect j ≤ cap) :
    errorBudget L defect initial t ≤ initial + (t : ℝ) * cap := by
  induction t with
  | zero => simp [errorBudget]
  | succ t ih =>
    have prior := ih (fun j hj => factor j (Nat.lt.step hj)) (fun j hj => defects j (Nat.lt.step hj))
    have ft := factor t (Nat.lt_succ_self t)
    have dt := defects t (Nat.lt_succ_self t)
    have bound_nonnegative : 0 ≤ initial + (t : ℝ)*cap :=
      add_nonneg hi (mul_nonneg (Nat.cast_nonneg t) hc)
    have old := mul_le_mul_of_nonneg_left prior ft.1
    have factor_one := mul_le_mul_of_nonneg_right ft.2 bound_nonnegative
    simp only [errorBudget, Nat.cast_succ]
    linarith

section Metric

variable [PseudoMetricSpace State]

/-- The reference and alternate update agree on which branch can be compared inside
    the tube. The two distance hypotheses below concern the same branch: the
    reference map's local variation and the alternative's defect at one input. -/
structure LocalBranchBounds (reference alternate : RoutedUpdate State Cell)
    (ref : ℕ → State) (horizon : ℕ) (radius L defect : ℕ → ℝ) where
  nonnegative_factor : ∀ t < horizon, 0 ≤ L t
  on_shared_branch : ∀ t < horizon, ∀ z : State,
    dist (ref t) z ≤ radius t →
    alternate.cell t z = reference.cell t (ref t) →
    let chosen := reference.cell t (ref t)
    dist (reference.step t chosen (ref t)) (reference.step t chosen z) ≤ L t * dist (ref t) z ∧
    dist (reference.step t chosen z) (alternate.step t chosen z) ≤ defect t

/-- A positive alternate margin certifies the candidate cell. The loss in that signed
    margin is bounded on the reference tube, with independent state sensitivity and
    a same-input score discrepancy. For top-k, the margin can be the least selected
    score minus excluded score over the routing calls represented by the cell. -/
structure LocalMarginBounds (reference alternate : RoutedUpdate State Cell)
    (ref : ℕ → State) (horizon : ℕ) (radius : ℕ → ℝ) where
  ref_margin : ℕ → State → Cell → ℝ
  alt_margin : ℕ → State → Cell → ℝ
  sensitivity : ℕ → ℝ
  score_defect : ℕ → ℝ
  nonnegative_sensitivity : ∀ t < horizon, 0 ≤ sensitivity t
  margin_sound : ∀ t < horizon, ∀ z c, 0 < alt_margin t z c → alternate.cell t z = c
  loss_bound : ∀ t < horizon, ∀ z : State, dist (ref t) z ≤ radius t →
    let chosen := reference.cell t (ref t)
    ref_margin t (ref t) chosen ≤ alt_margin t z chosen + sensitivity t * dist (ref t) z + score_defect t
  margin_budget : ∀ t < horizon,
    sensitivity t * radius t + score_defect t < ref_margin t (ref t) (reference.cell t (ref t))

/-- The declared score margin certifies every state inside the current tube. -/
theorem cell_matches_in_tube {reference alternate : RoutedUpdate State Cell}
    {ref : ℕ → State} {horizon : ℕ} {radius : ℕ → ℝ}
    (cert : LocalMarginBounds reference alternate ref horizon radius)
    (t : ℕ) (ht : t < horizon) (z : State) (hz : dist (ref t) z ≤ radius t) :
    alternate.cell t z = reference.cell t (ref t) := by
  apply cert.margin_sound t ht
  have loss := cert.loss_bound t ht z hz
  have cap := mul_le_mul_of_nonneg_left hz (cert.nonnegative_sensitivity t ht)
  have gap := cert.margin_budget t ht
  linarith

/-- Given a route certificate on the reference tube, the error recursion keeps both
    actual trajectories within that tube through the checked horizon. -/
theorem finite_horizon_error_from_cell_certificate (reference alternate : RoutedUpdate State Cell)
    (referenceStart alternateStart : State) (horizon : ℕ) (L defect : ℕ → ℝ) (initial : ℝ)
    (start : dist referenceStart alternateStart ≤ initial)
    (localBounds : LocalBranchBounds reference alternate (trajectory reference referenceStart)
      horizon (errorBudget L defect initial) L defect)
    (sameCell : ∀ t < horizon, ∀ z : State,
      dist (trajectory reference referenceStart t) z ≤ errorBudget L defect initial t →
      alternate.cell t z = reference.cell t (trajectory reference referenceStart t)) :
    ∀ t ≤ horizon, dist (trajectory reference referenceStart t) (trajectory alternate alternateStart t) ≤
      errorBudget L defect initial t := by
  intro t
  induction t with
  | zero =>
    intro _
    exact start
  | succ t ih =>
    intro hnext
    have ht : t < horizon := hnext
    let x := trajectory reference referenceStart t
    let y := trajectory alternate alternateStart t
    let c := reference.cell t x
    have old : dist x y ≤ errorBudget L defect initial t := ih ht.le
    have hc : alternate.cell t y = c := sameCell t ht y old
    obtain ⟨variation, mismatch⟩ := localBounds.on_shared_branch t ht y old hc
    change dist (reference.step t c x) (reference.step t c y) ≤ L t * dist x y at variation
    change dist (reference.step t c y) (alternate.step t c y) ≤ defect t at mismatch
    have triangle := dist_triangle (reference.step t c x) (reference.step t c y) (alternate.step t c y)
    change dist (reference.step t c x) (alternate.step t (alternate.cell t y) y) ≤
      L t * errorBudget L defect initial t + defect t
    rw [hc]
    exact triangle.trans ((add_le_add variation mismatch).trans
      (add_le_add_right (mul_le_mul_of_nonneg_left old (localBounds.nonnegative_factor t ht)) (defect t)))

/-- The route and state claims are simultaneous. Every guarded step has the same branch,
    and all states through the horizon obey the explicit product-and-sum error budget. -/
theorem finite_horizon_error_and_route_stability (reference alternate : RoutedUpdate State Cell)
    (referenceStart alternateStart : State) (horizon : ℕ) (L defect : ℕ → ℝ) (initial : ℝ)
    (start : dist referenceStart alternateStart ≤ initial)
    (localBounds : LocalBranchBounds reference alternate (trajectory reference referenceStart)
      horizon (errorBudget L defect initial) L defect)
    (margins : LocalMarginBounds reference alternate (trajectory reference referenceStart)
      horizon (errorBudget L defect initial)) :
    (∀ t < horizon, alternate.cell t (trajectory alternate alternateStart t) =
        reference.cell t (trajectory reference referenceStart t)) ∧
      (∀ t ≤ horizon, dist (trajectory reference referenceStart t) (trajectory alternate alternateStart t) ≤
        initial * (∏ j ∈ Finset.range t, L j) +
          ∑ i ∈ Finset.range t, defect i * (∏ j ∈ Finset.Ico (i+1) t, L j)) := by
  have sameCell := cell_matches_in_tube margins
  have bound := finite_horizon_error_from_cell_certificate reference alternate referenceStart alternateStart
    horizon L defect initial start localBounds sameCell
  refine ⟨fun t ht => sameCell t ht _ (bound t ht.le), ?_⟩
  intro t ht
  rw [← error_budget_eq_product_sum]
  exact bound t ht

end Metric

end KAM.RoutedTrainingStability
