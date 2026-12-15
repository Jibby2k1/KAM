import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
namespace Restore
noncomputable def branch (raw fit scale : ℝ) := (raw-fit)/scale

theorem restore (raw fit₀ fit₁ s t : ℝ) (hs : s ≠ 0) (ht : t ≠ 0) :
    (t/s) * branch raw fit₁ t + (fit₁-fit₀)/s = branch raw fit₀ s := by
  unfold branch
  field_simp
  ring

theorem bypass (x m n b c s : ℝ) :
    ((m*x+b)-(n*x+c))/s = ((m-n)/s)*x+(b-c)/s := by ring

theorem equiv (raw fit₀ fit₁ s t a : ℝ) (hs : s ≠ 0) (ht : t ≠ 0) :
    a + branch raw fit₀ s = (a+(fit₁-fit₀)/s) + (t/s) * branch raw fit₁ t := by
  rw [← restore raw fit₀ fit₁ s t hs ht]
  ring

theorem contrast (nn nb bn bb : ℝ) :
    nn - bb = ((nn-bn)+(nb-bb))/2 + ((nn-nb)+(bn-bb))/2 := by ring
end Restore
#print axioms Restore.restore
#print axioms Restore.bypass
#print axioms Restore.equiv
#print axioms Restore.contrast
