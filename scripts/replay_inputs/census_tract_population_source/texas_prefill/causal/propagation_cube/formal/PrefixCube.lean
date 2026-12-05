import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith

namespace PrefixCube

structure Cube where
  y000 : ℝ
  y001 : ℝ
  y010 : ℝ
  y011 : ℝ
  y100 : ℝ
  y101 : ℝ
  y110 : ℝ
  y111 : ℝ

def observed (f : Cube) : ℝ × ℝ × ℝ × ℝ × ℝ × ℝ :=
  (f.y000, f.y001, f.y010, f.y011, f.y100, f.y111)

def colonPrompt (f : Cube) : ℝ :=
  f.y110 - f.y100 - f.y010 + f.y000

def colonBridge (f : Cube) : ℝ :=
  f.y101 - f.y100 - f.y001 + f.y000

def promptBridgeStock (f : Cube) : ℝ :=
  f.y011 - f.y010 - f.y001 + f.y000

def promptBridgeEdited (f : Cube) : ℝ :=
  f.y111 - f.y110 - f.y101 + f.y100

def thirdOrder (f : Cube) : ℝ :=
  promptBridgeEdited f - promptBridgeStock f

def colonComplement (f : Cube) : ℝ :=
  f.y111 - f.y100 - f.y011 + f.y000

/-- Moving all complement states together combines three separate interactions. -/
theorem bundled_interaction (f : Cube) :
    colonComplement f = colonPrompt f + colonBridge f + thirdOrder f := by
  unfold colonComplement colonPrompt colonBridge thirdOrder promptBridgeEdited promptBridgeStock
  linarith

/-- The two unobserved mixed corners leave their pairwise interactions freely specifiable. -/
theorem free_pairwise_completion (f : Cube) (prompt bridge : ℝ) :
    ∃ g : Cube, observed g = observed f ∧ colonPrompt g = prompt ∧ colonBridge g = bridge ∧
      thirdOrder g = colonComplement f - prompt - bridge := by
  let g : Cube := { f with
    y110 := prompt + f.y100 + f.y010 - f.y000
    y101 := bridge + f.y100 + f.y001 - f.y000 }
  refine ⟨g, rfl, ?_, ?_, ?_⟩
  · unfold colonPrompt g
    dsimp
    linarith
  · unfold colonBridge g
    dsimp
    linarith
  · unfold thirdOrder colonComplement promptBridgeEdited promptBridgeStock g
    dsimp
    linarith

/-- Even the sign of the third-order interaction can vary while six scalars stay fixed. -/
theorem arbitrary_third_order (f : Cube) (desired : ℝ) :
    ∃ g : Cube, observed g = observed f ∧ thirdOrder g = desired := by
  obtain ⟨g, hObserved, _hPrompt, _hBridge, hThird⟩ :=
    free_pairwise_completion f (colonComplement f - desired) 0
  exact ⟨g, hObserved, by linarith only [hThird]⟩

end PrefixCube

#print axioms PrefixCube.bundled_interaction
#print axioms PrefixCube.free_pairwise_completion
#print axioms PrefixCube.arbitrary_third_order
