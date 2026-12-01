import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Affine noise dependence under uniform distractors, and a symmetric softmax optimum. -/

namespace KAM.NoisyAddressMass

open scoped BigOperators

noncomputable def mass
    (uniform wrong targetWeight : ℝ) : ℝ :=
  (1 - wrong) * targetWeight + uniform * (1 - targetWeight)

/-- All distractors contribute the same marginal match rate. -/
theorem normalized_mass (uniform wrong targetWeight : ℝ) :
    mass uniform wrong targetWeight = uniform + (1 - wrong - uniform) * targetWeight := by
  unfold mass
  ring

theorem strictly_increasing_below_chance
    (uniform wrong a b : ℝ) (signal : uniform < 1 - wrong) :
    mass uniform wrong a < mass uniform wrong b ↔ a < b := by
  rw [normalized_mass, normalized_mass]
  exact (add_lt_add_iff_left uniform).trans
    (mul_lt_mul_iff_of_pos_left (sub_pos.mpr signal))

theorem constant_at_chance (uniform wrong a b : ℝ) (atChance : 1 - wrong = uniform) :
    mass uniform wrong a = mass uniform wrong b := by
  rw [normalized_mass, normalized_mass, atChance]
  ring

theorem strictly_decreasing_beyond_chance
    (uniform wrong a b : ℝ) (signal : 1 - wrong < uniform) :
    mass uniform wrong a < mass uniform wrong b ↔ b < a := by
  rw [normalized_mass, normalized_mass]
  have pos : 0 < -(1 - wrong - uniform) := by linarith
  constructor
  · intro h
    apply (mul_lt_mul_iff_of_pos_left pos).mp
    linarith
  · intro h
    linarith [mul_lt_mul_of_pos_left h pos]

variable {I : Type} [DecidableEq I]

theorem weighted_match_rate
    (support : Finset I) (target : I) (weight : I → ℝ)
    (uniform wrong : ℝ) (h : target ∈ support) (sum_one : ∑ i ∈ support, weight i = 1) :
    (∑ i ∈ support, weight i * (if i = target then 1 - wrong else uniform))
      = mass uniform wrong (weight target) := by
  rw [← Finset.sum_erase_add _ _ h]
  have missing : ∑ i ∈ support.erase target, weight i = 1 - weight target := by
    linarith [Finset.sum_erase_add support weight h]
  have constant :
      (∑ i ∈ support.erase target, weight i * (if i = target then 1 - wrong else uniform))
      = ∑ i ∈ (support.erase target), weight i * uniform := by
    apply Finset.sum_congr rfl
    intro i hi
    simp [(Finset.mem_erase.mp hi).1]
  rw [constant, ← Finset.sum_mul, missing]
  simp only [ite_true, mass]
  ring

variable {J : Type}

/-- The denominator of the isolated target weight with symmetric off-target keys. -/
noncomputable def denom (support : Finset J) (base slope : J → ℝ) (shift : ℝ) : ℝ :=
  1 + ∑ j ∈ support, base j * (Real.exp (slope j * shift) + Real.exp (-slope j * shift))

theorem paired_exp_gap (z : ℝ) :
    Real.exp z + Real.exp (-z) - 2 = (Real.exp z - 1)^2 / Real.exp z := by
  have h := Real.exp_ne_zero z
  rw [Real.exp_neg]
  field_simp
  ring

theorem center_pair_nondecrease (z : ℝ) : 2 ≤ Real.exp z + Real.exp (-z) := by
  have h : 0 ≤ (Real.exp z - 1)^2 / Real.exp z :=
    div_nonneg (sq_nonneg _) (Real.exp_pos z).le
  linarith [paired_exp_gap z]

theorem center_pair_strict (z : ℝ) (ne : z ≠ 0) : 2 < Real.exp z + Real.exp (-z) := by
  have exp_ne : Real.exp z ≠ 1 := by
    intro he
    exact ne (Real.exp_injective (he.trans Real.exp_zero.symm))
  have h : 0 < (Real.exp z - 1)^2 / Real.exp z :=
    div_pos (sq_pos_of_ne_zero (sub_ne_zero.mpr exp_ne)) (Real.exp_pos z)
  linarith [paired_exp_gap z]

theorem center_minimizes_denom (support : Finset J) (base slope : J → ℝ)
    (nonnegative : ∀ j ∈ support, 0 ≤ base j) (shift : ℝ) :
    denom support base slope 0 ≤ denom support base slope shift := by
  simp only [denom, mul_zero, Real.exp_zero, neg_mul]
  apply add_le_add_left
  apply Finset.sum_le_sum
  intro j hj
  simpa only [one_add_one_eq_two] using
    (mul_le_mul_of_nonneg_left (center_pair_nondecrease (slope j * shift)) (nonnegative j hj))

theorem center_uniquely_minimizes_denom (support : Finset J) (base slope : J → ℝ)
    (nonnegative : ∀ j ∈ support, 0 ≤ base j)
    {j : J} (active : j ∈ support) (positive : 0 < base j) (nonzero : slope j ≠ 0)
    (shift : ℝ) (hne : shift ≠ 0) :
    denom support base slope 0 < denom support base slope shift := by
  simp only [denom, mul_zero, Real.exp_zero, neg_mul]
  apply add_lt_add_left
  apply Finset.sum_lt_sum
  · intro i hi
    simpa only [one_add_one_eq_two] using
      (mul_le_mul_of_nonneg_left (center_pair_nondecrease (slope i * shift)) (nonnegative i hi))
  · refine ⟨j, active, ?_⟩
    simpa only [one_add_one_eq_two] using
      (mul_lt_mul_of_pos_left (center_pair_strict (slope j * shift) (mul_ne_zero nonzero hne)) positive)

end KAM.NoisyAddressMass
