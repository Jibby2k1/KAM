import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring

namespace KAM.CausalLayerAccess

/-- One causal two-stream block. Older output has no recent input.
A closed recent block has no older input. -/
structure Block (Old Recent : Type*) where
  older : Old → Old
  closed : Recent → Recent
  opened : Old → Recent → Recent

def run {Old Recent : Type*} :
    List (Block Old Recent × Bool) → Old → Recent → Old × Recent
  | [], a, b => (a, b)
  | (layer, access) :: rest, a, b =>
      run rest (layer.older a) (if access then layer.opened a b else layer.closed b)

/-- A suffix change cannot propagate to older states, even with
an arbitrary layer-access schedule. -/
theorem olderIndependent {Old Recent : Type*} (schedule : List (Block Old Recent × Bool))
    (a : Old) (b c : Recent) :
    (run schedule a b).1 = (run schedule a c).1 := by
  induction schedule generalizing a b c with
  | nil => rfl
  | cons pair tail ih =>
    rcases pair with ⟨layer, access⟩
    simp only [run]
    exact ih _ _ _

/-- When all access is closed, the recent stream is independent
of the older input throughout the stack. -/
theorem allClosedIndependent {Old Recent : Type*} (layers : List (Block Old Recent))
    (a b : Old) (recent : Recent) :
    (run (layers.map fun layer => (layer, false)) a recent).2 =
    (run (layers.map fun layer => (layer, false)) b recent).2 := by
  induction layers generalizing a b recent with
  | nil => rfl
  | cons layer rest ih =>
    simp only [List.map_cons, run, Bool.false_eq_true, if_false]
    exact ih _ _ _

/-- In the three-group restoration game, permutation-averaged
marginals partition the joint gain, including interaction effects. -/
theorem shapleyTotal (v0 vA vB vC vAB vAC vBC vABC : ℝ) :
    ((vA - v0) / 3 + (vAB - vB + (vAC - vC)) / 6 + (vABC - vBC) / 3) +
    ((vB - v0) / 3 + (vAB - vA + (vBC - vC)) / 6 + (vABC - vAC) / 3) +
    ((vC - v0) / 3 + (vAC - vA + (vBC - vB)) / 6 + (vABC - vAB) / 3) =
      vABC - v0 := by ring

end KAM.CausalLayerAccess

#print axioms KAM.CausalLayerAccess.olderIndependent
#print axioms KAM.CausalLayerAccess.allClosedIndependent
#print axioms KAM.CausalLayerAccess.shapleyTotal
