import Mathlib.Data.Real.Basic
import Mathlib.Logic.Relation
import Mathlib.Tactic.Linarith

/-! A uniform distance error controls when labelled pairs can become connected. -/

namespace KAM.ProfileConnectivity

variable {V : Type*}

def Edge (d : V → V → ℝ) (threshold : ℝ) (a b : V) : Prop :=
  d a b ≤ threshold

def Connected (d : V → V → ℝ) (threshold : ℝ) (a b : V) : Prop :=
  Relation.ReflTransGen (Edge d threshold) a b

/-- The same path fits in the other threshold graph after increasing the threshold. -/
theorem path_transport (before after : V → V → ℝ) {threshold ε : ℝ}
    (bound : ∀ a b, |after a b - before a b| ≤ ε) {x y : V}
    (path : Connected before threshold x y) : Connected after (threshold + ε) x y := by
  change Relation.ReflTransGen (Edge before threshold) x y at path
  induction path with
  | refl => exact .refl
  | tail prior edge transferred =>
    rename_i a b
    have increase := (abs_le.mp (bound a b)).2
    have source : before a b ≤ threshold := edge
    have target : Edge after (threshold + ε) a b := by
      unfold Edge
      linarith
    exact Relation.ReflTransGen.tail transferred target

/-- Whenever the two minimum merger thresholds characterize connectivity,
the same error bounds their difference. -/
theorem connection_threshold_error (before after : V → V → ℝ) {ε early late : ℝ} {x y : V}
    (bound : ∀ a b, |after a b - before a b| ≤ ε)
    (early_min : ∀ t, Connected before t x y ↔ early ≤ t)
    (late_min : ∀ t, Connected after t x y ↔ late ≤ t) : |late - early| ≤ ε := by
  have reversed (a b : V) : |before a b - after a b| ≤ ε := by
    rw [abs_sub_comm]
    exact bound a b
  have later : late ≤ early + ε :=
    (late_min _).mp (path_transport before after bound ((early_min _).mpr le_rfl))
  have earlier : early ≤ late + ε :=
    (early_min _).mp (path_transport after before reversed ((late_min _).mpr le_rfl))
  apply abs_le.mpr
  constructor <;> linarith

#print axioms path_transport
#print axioms connection_threshold_error

end KAM.ProfileConnectivity
