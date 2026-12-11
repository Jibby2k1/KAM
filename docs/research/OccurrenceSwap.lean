import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring

namespace OccurrenceSwap

/-- One coordinate of the read, with the contribution from all other slots fixed. -/
def readPair (background a b x y : ℝ) : ℝ := background + a*x + b*y

/-- Swapping which value receives each weight gives the same read as swapping weights. -/
theorem value_swap_eq_weight_swap (background a b x y : ℝ) :
    readPair background a b y x = readPair background b a x y := by
  unfold readPair
  ring

/-- The intervention vanishes when either attention weights or values coincide. -/
theorem swap_effect (background a b x y : ℝ) :
    readPair background a b y x - readPair background a b x y =
      (a-b)*(y-x) := by
  unfold readPair
  ring

/-- Swapping weights and values together is just a permutation of the same read. -/
theorem coupled_swap (background a b x y : ℝ) :
    readPair background b a y x = readPair background a b x y := by
  unfold readPair
  ring

/-- A same-token marginal remains invariant even though its contextual write can change. -/
theorem token_mass_preserved (a b : ℝ) : a+b = b+a := by
  exact add_comm a b

/-- A token-only read factors through total mass for every split exactly when its
two occurrence values coincide. Real inputs can use the two unit allocations. -/
theorem aggregate_mass_sufficient_iff (background x y : ℝ) :
    (∀ a b : ℝ, readPair background a b x y = background + (a+b)*x) ↔ x = y := by
  constructor
  · intro h
    have equal := h 0 1
    unfold readPair at equal
    simp at equal
    exact equal.symm
  · intro h a b
    rw [← h]
    unfold readPair
    ring

#print axioms value_swap_eq_weight_swap
#print axioms swap_effect
#print axioms coupled_swap
#print axioms token_mass_preserved
#print axioms aggregate_mass_sufficient_iff

end OccurrenceSwap
