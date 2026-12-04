import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring

namespace ResidualTelescope

open scoped BigOperators

variable {V : Type*} [AddCommGroup V]

/-- The exact additive discrepancy of a stored merge from an ideal merge. -/
def mergeError (x write issued : V) : V := issued - (x + write)

/-- Read the two sublayer outputs and their two represented merge discrepancies at one fixed direction. -/
theorem block_readout (read : V →+ ℝ) (x attention y mlp z : V) :
    read attention + read mlp + read (mergeError x attention y) +
      read (mergeError y mlp z) = read (z - x) := by
  simp only [mergeError, map_sub, map_add]
  ring

/-- The fixed readout applied to adjacent cuts telescopes exactly. -/
theorem path_readout (read : V →+ ℝ) (state : ℕ → V) (n : ℕ) :
    ∑ i ∈ Finset.range n, read (state (i + 1) - state i) = read (state n - state 0) := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [Finset.sum_range_succ, ih]
    simp only [map_sub]
    ring

/-- With common starting readout rows, no initial-offset term remains in a paired path. -/
theorem paired_path_of_common_start (read : V →+ ℝ) (edited stock : ℕ → V)
    (n : ℕ) (same : edited 0 = stock 0) :
    (∑ i ∈ Finset.range n, read (edited (i + 1) - edited i)) -
      (∑ i ∈ Finset.range n, read (stock (i + 1) - stock i)) =
        read (edited n - stock n) := by
  rw [path_readout, path_readout, same]
  simp only [map_sub]
  ring

/-- Each stratum may sum its own blocks before reconstructing the signed secant. -/
theorem signed_path (read : V →+ ℝ) (plus minus : ℕ → V) (n : ℕ) (dose : ℝ)
    (same : plus 0 = minus 0) :
    ∑ i ∈ Finset.range n, (read (plus (i + 1) - plus i) - read (minus (i + 1) - minus i)) /
      (2 * dose) = read (plus n - minus n) / (2 * dose) := by
  have divide (f : ℕ → ℝ) (count : ℕ) :
      (∑ i ∈ Finset.range count, f i / (2 * dose)) =
        (∑ i ∈ Finset.range count, f i) / (2 * dose) := by
    induction count with
    | zero => simp
    | succ k ih =>
      rw [Finset.sum_range_succ, Finset.sum_range_succ, ih, add_div]
  rw [divide, Finset.sum_sub_distrib, paired_path_of_common_start read plus minus n same]

#print axioms block_readout
#print axioms path_readout
#print axioms paired_path_of_common_start
#print axioms signed_path

end ResidualTelescope
