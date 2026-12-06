import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring

namespace FeedbackState

def update (decay previous observation : ℝ) : ℝ :=
  decay * previous + (1-decay) * observation

/-- The state starts before any observed loss and advances only when given an observation. -/
def trace (decay initial : ℝ) (observations : List ℝ) : ℝ :=
  observations.foldl (update decay) initial

/-- Along a fixed action's shared sequence of observations, two initial
feedback scores differ after n steps by the initial gap times decay^n. -/
theorem forget_initialization (decay x y : ℝ) (observations : List ℝ) :
    trace decay x observations - trace decay y observations =
      decay ^ observations.length * (x-y) := by
  induction observations generalizing x y with
  | nil => simp [trace]
  | cons head tail ih =>
    simp only [trace, List.foldl_cons, List.length_cons]
    change trace decay (update decay x head) tail - trace decay (update decay y head) tail =
      decay ^ (tail.length + 1) * (x-y)
    rw [ih, pow_succ]
    unfold update
    ring

/-- An action-independent shift in all observations cancels in the comparisons
between two separate action states updated with the same decay. -/
theorem common_offset_comparison (decay x y u v offset : ℝ) :
    update decay x (u+offset) - update decay y (v+offset) =
      update decay x u - update decay y v := by
  unfold update
  ring

#print axioms forget_initialization
#print axioms common_offset_comparison

end FeedbackState
