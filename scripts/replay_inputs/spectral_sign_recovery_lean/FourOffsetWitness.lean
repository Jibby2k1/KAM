import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Data.Fintype.Fin

namespace KAM.FourOffsetWitness

open scoped BigOperators

abbrev Fold := Fin 8
abbrev Mat := Fold → Fold → ℤ

def signedBank (offset : Fin 4) (i j : Fold) : ℤ :=
  if (j.val + 8 - i.val) % 8 < 4 then
    if i.val = 0 ∧ j.val = offset.val then -1 else 1
  else 0

def swap (A : Mat) : Mat := fun i j => A j i

def pmul (A B : Mat) : Mat := fun i j => ∑ k : Fold, A i k * B k j

def cube (A : Mat) : Mat := pmul (pmul A A) A

def leftGram (offset : Fin 4) : Mat := pmul (signedBank offset) (swap (signedBank offset))
def rightGram (offset : Fin 4) : Mat := pmul (swap (signedBank offset)) (signedBank offset)

set_option maxHeartbeats 0 in
set_option maxRecDepth 20000 in
theorem all_left_gram_cubes_strict : ∀ d : Fin 4, ∀ i j : Fold, 0 < cube (leftGram d) i j := by
  decide

set_option maxHeartbeats 0 in
set_option maxRecDepth 20000 in
theorem all_right_gram_cubes_strict : ∀ d : Fin 4, ∀ i j : Fold, 0 < cube (rightGram d) i j := by
  decide

end KAM.FourOffsetWitness
