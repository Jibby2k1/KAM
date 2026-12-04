import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Data.Fintype.Card
import Mathlib.Data.Fin.Tuple.Basic
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
## Pairing and sign bookkeeping for a clause signed moment

These are finite exact-real statements. The bag identities apply entrywise
to a feature matrix. The conditional expectation and concentration assumptions
are supplied by the separate analytic derivation.
-/

namespace KAM.ClauseSignedMoment

open scoped BigOperators

section Pairing

variable {I : Type*} [Fintype I]

noncomputable def paired (x y : I → ℝ) (p : Equiv.Perm I) : ℝ :=
  (∑ i, x i * y (p i)) -
    (∑ i, x i) * (∑ i, y (p i)) / (Fintype.card I : ℝ)

noncomputable def contrast (x y : I → ℝ) (p q : Equiv.Perm I) (scale : ℝ) : ℝ :=
  scale * (paired x y p - paired x y q)

/-- The centered product of the bag totals cancels from the two candidates. -/
theorem common_bag_cancel (x y : I → ℝ) (p q : Equiv.Perm I) (scale : ℝ) :
    contrast x y p q scale = scale * ∑ i, x i * (y (p i) - y (q i)) := by
  have hp : (∑ i, y (p i)) = ∑ i, y i := Equiv.sum_comp p y
  have hq : (∑ i, y (q i)) = ∑ i, y i := Equiv.sum_comp q y
  unfold contrast paired
  rw [hp, hq]
  have expand : (∑ i, x i * (y (p i) - y (q i))) =
      (∑ i, x i * y (p i)) - ∑ i, x i * y (q i) := by
    simp only [mul_sub, Finset.sum_sub_distrib]
  rw [expand]
  ring

/-- Joint numbering of all displayed rows preserves the difference statistic. -/
theorem joint_numbering (x first second : I → ℝ) (r : Equiv.Perm I) (scale : ℝ) :
    scale * (∑ i, x (r i) * (first (r i) - second (r i))) =
      scale * (∑ i, x i * (first i - second i)) := by
  rw [Equiv.sum_comp r (fun i => x i * (first i - second i))]

/-- Swapping the candidates negates the raw difference. -/
theorem swap_candidates (x y : I → ℝ) (p q : Equiv.Perm I) (scale : ℝ) :
    contrast x y q p scale = -contrast x y p q scale := by
  unfold contrast
  ring

/-- Retagging the correct candidate when swapping candidates preserves the
signed feature exactly. -/
theorem swap_candidates_signed (x y : I → ℝ) (p q : Equiv.Perm I) (scale label : ℝ) :
    (-label) * contrast x y q p scale = label * contrast x y p q scale := by
  rw [swap_candidates]
  ring

end Pairing

section LabelNoise

variable {I : Type*} [Fintype I]

noncomputable def flipMass (gap : I → ℝ) (flip : I → Bool) : ℝ :=
  ∑ i, if flip i then gap i else 0

noncomputable def signedMass (gap : I → ℝ) (flip : I → Bool) : ℝ :=
  ∑ i, if flip i then -gap i else gap i

/-- The teacher component loses twice each flipped gap, even if the selected
families were chosen deterministically. -/
theorem signed_mass_eq (gap : I → ℝ) (flip : I → Bool) :
    signedMass gap flip = (∑ i, gap i) - 2 * flipMass gap flip := by
  unfold signedMass flipMass
  rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl ?_
  intro i _
  cases flip i
  · simp
  · simp
    ring

/-- Weighted flips preserve positive projection exactly when they carry less
than half the original total teacher gap. -/
theorem weighted_flip_positive_iff (gap : I → ℝ) (flip : I → Bool) :
    0 < signedMass gap flip ↔ flipMass gap flip < (∑ i, gap i) / 2 := by
  rw [signed_mass_eq]
  constructor <;> intro h <;> linarith only [h]

/-- Weighted equality yields zero projection, including the no-signal case. -/
theorem weighted_flip_zero_iff (gap : I → ℝ) (flip : I → Bool) :
    signedMass gap flip = 0 ↔ flipMass gap flip = (∑ i, gap i) / 2 := by
  rw [signed_mass_eq]
  constructor <;> intro h <;> linarith only [h]

/-- An independent flip with probability p attenuates the signed coefficient
by one minus twice p. This is the two-point expectation identity. -/
theorem constant_flip_attenuation (gap p : ℝ) :
    (1 - p) * gap + p * (-gap) = (1 - 2 * p) * gap := by ring

/-- Gap-dependent flip probabilities retain statistical weighting by the
original |T|, rather than weighting each family by one. -/
theorem variable_flip_attenuation (gap probability : I → ℝ) :
    (∑ i, ((1 - probability i) * gap i + probability i * (-gap i))) =
      (∑ i, gap i) - 2 * ∑ i, probability i * gap i := by
  rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl (by intro i _; ring)

/-- Three realizable gap values 1, 1, 3. Flip only the last family.
One of three families flips, but the signed teacher coefficient is negative. -/
theorem minority_largest_gap_reversal :
    let gap : Fin 3 → ℝ := fun i => if i = 2 then 3 else 1
    let flip : Fin 3 → Bool := fun i => decide (i = 2)
    flipMass (fun _ => 1) flip = 1 ∧ (1 : ℝ) < 3 / 2 ∧
      (∑ i, gap i) = 5 ∧ flipMass gap flip = 3 ∧ signedMass gap flip = -1 := by
  have h0 : (0 : Fin 3) ≠ 2 := by decide
  have h1 : (1 : Fin 3) ≠ 2 := by decide
  norm_num [flipMass, signedMass, Fin.sum_univ_three, h0, h1]

end LabelNoise

#print axioms common_bag_cancel
#print axioms joint_numbering
#print axioms swap_candidates
#print axioms swap_candidates_signed
#print axioms signed_mass_eq
#print axioms weighted_flip_positive_iff
#print axioms weighted_flip_zero_iff
#print axioms constant_flip_attenuation
#print axioms variable_flip_attenuation
#print axioms minority_largest_gap_reversal

end KAM.ClauseSignedMoment
