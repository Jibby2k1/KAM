import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp

namespace KAM.ReceiverOdds

noncomputable def massAfterTilt (nativeMass multiplier : ℝ) : ℝ :=
  nativeMass * multiplier / (1 + nativeMass * (multiplier - 1))

/-- A weight used to rerank tokens inside a shortlist has a
conditional normalization factor z. Subtracting log z from the
token logits cancels exactly its contribution to shortlist odds. -/
theorem conditionalNormalizationCancels (nativeMass shift z : ℝ) (hz : 0 < z) :
    massAfterTilt nativeMass (Real.exp (shift - Real.log z) * z) =
      massAfterTilt nativeMass (Real.exp shift) := by
  unfold massAfterTilt
  rw [Real.exp_sub, Real.exp_log hz, div_mul_cancel₀ _ hz.ne']

/-- With membership odds fixed, conditional reranking preserves
the native probability of every token outside the shortlist. -/
theorem conditionalPreservesOutside (p nativeMass : ℝ) :
    p / (1 + nativeMass * (Real.exp (0 : ℝ) - 1)) = p := by
  simp

/-- In a globally normalized exponential tilt, within-set
reranking alone changes outside probabilities whenever its
conditional normalizer differs from one. -/
theorem globalChangesOutside (p nativeMass z : ℝ)
    (hp : p ≠ 0) (hm : nativeMass ≠ 0) (hz : z ≠ 1)
    (hd : 1 + nativeMass * (z - 1) ≠ 0) :
    p / (1 + nativeMass * (z - 1)) ≠ p := by
  intro eq
  have h : p * (nativeMass * (z - 1)) = 0 := by
    have h' := (div_eq_iff hd).mp eq
    rw [mul_add, mul_one] at h'
    exact (add_left_cancel (show p + p * (nativeMass * (z - 1)) = p + 0 by simpa using h'.symm))
  exact (mul_ne_zero hp (mul_ne_zero hm (sub_ne_zero.mpr hz))) h

end KAM.ReceiverOdds

#print axioms KAM.ReceiverOdds.conditionalNormalizationCancels
#print axioms KAM.ReceiverOdds.conditionalPreservesOutside
#print axioms KAM.ReceiverOdds.globalChangesOutside
