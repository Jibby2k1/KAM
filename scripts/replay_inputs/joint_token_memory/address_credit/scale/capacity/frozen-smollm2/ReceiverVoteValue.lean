import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace ReceiverVoteValue

noncomputable section

/-- Difference in log probability between two target-vote masses. -/
def gain (base scale old new : ℝ) : ℝ :=
  Real.log (base + scale * new) - Real.log (base + scale * old)

/-- Moving the same positive amount of probability toward the correct token has
a strictly larger log-probability effect in a weaker receiver. -/
theorem stronger_receiver_smaller_gain {low high scale old new : ℝ}
    (hlo : 0 < low) (hlh : low < high) (hs : 0 < scale)
    (ho : 0 ≤ old) (hom : old < new) :
    gain high scale old new < gain low scale old new := by
  have hn : 0 ≤ new := ho.trans hom.le
  have hh : 0 < high := hlo.trans hlh
  have a : 0 < high + scale * new := add_pos_of_pos_of_nonneg hh (mul_nonneg hs.le hn)
  have b : 0 < high + scale * old := add_pos_of_pos_of_nonneg hh (mul_nonneg hs.le ho)
  have c : 0 < low + scale * new := add_pos_of_pos_of_nonneg hlo (mul_nonneg hs.le hn)
  have d : 0 < low + scale * old := add_pos_of_pos_of_nonneg hlo (mul_nonneg hs.le ho)
  unfold gain
  rw [← Real.log_div a.ne' b.ne', ← Real.log_div c.ne' d.ne']
  apply Real.log_lt_log (div_pos a b)
  apply (div_lt_div_iff₀ b d).2
  calc
    (high + scale * new) * (low + scale * old) <
        (high + scale * new) * (low + scale * old) + scale * (high - low) * (new - old) :=
      lt_add_of_pos_right _ (mul_pos (mul_pos hs (sub_pos.mpr hlh)) (sub_pos.mpr hom))
    _ = (low + scale * new) * (high + scale * old) := by ring

/-- A common no-hit cost can affect comparison to lexical but cancels between heads. -/
theorem no_hit_common_cost (base lexical scale : ℝ) :
    gain base scale 0 0 = 0 ∧
    Real.log (base + scale * 0) - Real.log lexical = Real.log base - Real.log lexical := by
  simp [gain]

end

#print axioms ReceiverVoteValue.stronger_receiver_smaller_gain
#print axioms ReceiverVoteValue.no_hit_common_cost

end ReceiverVoteValue
