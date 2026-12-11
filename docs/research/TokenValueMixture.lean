import Mathlib.Data.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

namespace TokenValueMixture

/-- Outside the copy support, every base probability is reduced by
the same multiplicative factor. -/
theorem outside_support (base copy a : ℝ) (hc : copy = 0) :
    (1-a)*base+a*copy = (1-a)*base := by
  rw [hc, mul_zero, add_zero]

/-- Inside the copy support, normalize again to write the effect as a
mixture with a different weight. Here m is the local mass of the
whole support and the copy is normalized there. -/
theorem inside_support (base copy m a : ℝ) (hm : 0 < m) (ha : 0 ≤ a)
    (ha1 : a < 1) :
    let newMass := (1-a)*m+a
    let innerWeight := a/newMass
    ((1-a)*base+a*copy)/newMass =
      (1-innerWeight)*(base/m)+innerWeight*copy := by
  dsimp
  have hp : 0 < (1-a)*m+a :=
    add_pos_of_pos_of_nonneg (mul_pos (sub_pos.mpr ha1) hm) ha
  field_simp [hm.ne', hp.ne']
  ring

/-- Normalizing two token votes after summing repeated labels does not
change the total available mass. -/
theorem two_key_duplicate (left right : ℝ) (h : left + right ≠ 0) :
    left / (left+right) + right / (left+right) = 1 := by
  rw [← add_div, div_self h]

end TokenValueMixture

#print axioms TokenValueMixture.outside_support
#print axioms TokenValueMixture.inside_support
#print axioms TokenValueMixture.two_key_duplicate
