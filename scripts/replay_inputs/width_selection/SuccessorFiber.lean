import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.FieldSimp

open scoped BigOperators

namespace SuccessorFiber

variable {Record Token : Type*} [DecidableEq Token]

def fiber (records : Finset Record) (emits : Record → Token) (y : Token) :
    Finset Record := records.filter (fun i => emits i = y)

def mass (records : Finset Record) (emits : Record → Token) (w : Record → ℝ)
    (y : Token) : ℝ :=
  ∑ i ∈ fiber records emits y, w i

/-- Arbitrary positive aggregate class mass is realized by a common scale
on each positive-mass fiber, preserving all ratios inside that fiber. -/
theorem realize_token_mass (records : Finset Record) (emits : Record → Token)
    (w : Record → ℝ) (wanted : Token → ℝ) (y : Token)
    (h_mass : 0 < mass records emits w y) :
    mass records emits
      (fun i => (wanted (emits i) / mass records emits w (emits i)) * w i) y = wanted y := by
  change (∑ i ∈ fiber records emits y,
    (wanted (emits i) / mass records emits w (emits i)) * w i) = wanted y
  calc
    _ = ∑ i ∈ fiber records emits y, (wanted y / mass records emits w y) * w i := by
      apply Finset.sum_congr rfl
      intro i hi
      have hm : emits i = y := (Finset.mem_filter.mp hi).2
      rw [hm]
    _ = wanted y := by
      rw [← Finset.mul_sum]
      change (wanted y / mass records emits w y) * mass records emits w y = wanted y
      field_simp [h_mass.ne']

end SuccessorFiber

#print axioms SuccessorFiber.realize_token_mass
