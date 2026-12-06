import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity

namespace Occurrence

/-- A type prototype produces identical writes for occurrences of the same type. -/
theorem same_type_same_write {Token State : Type*} (write : Token → State)
    (one two : Token) (equal : one = two) : write one = write two := by
  rw [equal]

/-- Any deterministic encoder of a prefix ending before the record value is causal. -/
theorem occurrence_prefix_independent {Token State : Type*} (write : List Token → State)
    (earlier after₁ after₂ : List Token) (i : Nat) (hi : i ≤ earlier.length) :
    write ((earlier ++ after₁).take i) = write ((earlier ++ after₂).take i) := by
  simp only [List.take_append_of_le_length hi]

/-- Two equiprobable, opposite targets sharing one prediction require at least log 2
    nats average loss, even when the vocabulary contains additional tokens. -/
theorem collapsed_pair_loss (p q : ℝ) (hp : 0 < p) (hq : 0 < q) (total : p+q ≤ 1) :
    Real.log 2 ≤ (-Real.log p - Real.log q)/2 := by
  have h : p*q ≤ (1/4 : ℝ) := by
    have hs : 0 ≤ (1-(p+q))*(1+(p+q)) := mul_nonneg (by linarith) (by linarith)
    nlinarith [sq_nonneg (p-q)]
  have bound := Real.log_le_log (mul_pos hp hq) h
  rw [Real.log_mul hp.ne' hq.ne'] at bound
  have quarter : Real.log (1/4 : ℝ) = -2*Real.log 2 := by
    rw [show (1/4 : ℝ) = (2^2 : ℝ)⁻¹ by norm_num, Real.log_inv, Real.log_pow]
    ring
  rw [quarter] at bound
  linarith

end Occurrence

#print axioms Occurrence.same_type_same_write
#print axioms Occurrence.occurrence_prefix_independent
#print axioms Occurrence.collapsed_pair_loss
