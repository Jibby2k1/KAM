import Mathlib.Analysis.Normed.Module.Basic
import Mathlib.Algebra.Module.BigOperators
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
## Read variation and the diameter of the values that gain or lose weight

On a common finite bank, equal total weight makes the excess and deficit
measures have the same mass. The difference between the two reads is the
weighted average of their cross-value displacements, times that mass. Only
pairs carrying positive excess and deficit matter. This applies to two
distinct sets of weights even if they have exactly the same support.
-/

open scoped BigOperators

namespace KAM.ReadVariationDiameter

variable {I : Type*}

noncomputable def excess (p q : I → ℝ) (i : I) : ℝ := max (p i - q i) 0

noncomputable def deficit (p q : I → ℝ) (i : I) : ℝ := max (q i - p i) 0

noncomputable def variation (bank : Finset I) (p q : I → ℝ) : ℝ :=
  (∑ i ∈ bank, |p i - q i|) / 2

private theorem signed_and_absolute_parts (p q : I → ℝ) (i : I) :
    excess p q i - deficit p q i = p i - q i ∧
    excess p q i + deficit p q i = |p i - q i| := by
  rcases le_total (q i) (p i) with order | order
  · rw [excess, deficit, max_eq_left (sub_nonneg.mpr order), max_eq_right (sub_nonpos.mpr order),
      abs_of_nonneg (sub_nonneg.mpr order)]
    simp
  · rw [excess, deficit, max_eq_right (sub_nonpos.mpr order), max_eq_left (sub_nonneg.mpr order),
      abs_of_nonpos (sub_nonpos.mpr order)]
    constructor <;> ring

/-- The two signed masses each equal half of the L1 change for equal-total weights. -/
theorem excess_and_deficit_mass (bank : Finset I) (p q : I → ℝ)
    (equalTotal : (∑ i ∈ bank, p i) = ∑ i ∈ bank, q i) :
    (∑ i ∈ bank, excess p q i) = variation bank p q ∧
    (∑ i ∈ bank, deficit p q i) = variation bank p q := by
  have signedSum : (∑ i ∈ bank, excess p q i) - (∑ i ∈ bank, deficit p q i) = 0 := by
    rw [← Finset.sum_sub_distrib]
    simp_rw [(signed_and_absolute_parts p q _).1]
    rw [Finset.sum_sub_distrib, equalTotal, sub_self]
  have absoluteSum : (∑ i ∈ bank, excess p q i) + (∑ i ∈ bank, deficit p q i) =
      ∑ i ∈ bank, |p i - q i| := by
    rw [← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl (fun i _ => (signed_and_absolute_parts p q i).2)
  unfold variation
  constructor <;> linarith

section Read

variable {V : Type*} [SeminormedAddCommGroup V] [NormedSpace ℝ V]

noncomputable def read (bank : Finset I) (weight : I → ℝ) (value : I → V) : V :=
  ∑ i ∈ bank, weight i • value i

theorem signed_read_difference (bank : Finset I) (p q : I → ℝ) (value : I → V) :
    read bank (fun i => p i - q i) value = read bank p value - read bank q value := by
  simp only [read, sub_smul, Finset.sum_sub_distrib]

/-- Zero variation forces identical weights at every bank key, and hence identical reads. -/
theorem zero_variation_same_read (bank : Finset I) (p q : I → ℝ) (value : I → V)
    (zeroVariation : variation bank p q = 0) : read bank p value = read bank q value := by
  have zeroAbs : (∑ i ∈ bank, |p i - q i|) = 0 := by
    unfold variation at zeroVariation
    linarith
  unfold read
  apply Finset.sum_congr rfl
  intro i hi
  have individual : |p i - q i| ≤ ∑ j ∈ bank, |p j - q j| :=
    Finset.single_le_sum (fun j _ => abs_nonneg (p j - q j)) hi
  rw [zeroAbs] at individual
  rw [sub_eq_zero.mp (abs_eq_zero.mp (le_antisymm individual (abs_nonneg _)))]

private theorem cross_read (bank : Finset I) (a b : I → ℝ) (value : I → V) :
    (∑ i ∈ bank, ∑ j ∈ bank, (a i * b j) • (value i - value j)) =
      (∑ j ∈ bank, b j) • read bank a value - (∑ i ∈ bank, a i) • read bank b value := by
  simp only [smul_sub, Finset.sum_sub_distrib, read]
  congr 1
  · rw [Finset.smul_sum]
    apply Finset.sum_congr rfl
    intro i _
    rw [Finset.sum_smul]
    apply Finset.sum_congr rfl
    intro j _
    rw [mul_comm, mul_smul]
  · simp only [mul_smul, ← Finset.smul_sum, ← Finset.sum_smul]

/-- Exact signed transport identity. Its right side uses the product of
excess and deficit masses without dividing by their common mass. -/
theorem signed_transport_identity (bank : Finset I) (p q : I → ℝ) (value : I → V)
    (equalTotal : (∑ i ∈ bank, p i) = ∑ i ∈ bank, q i) :
    variation bank p q • (∑ i ∈ bank, (p i - q i) • value i) =
      ∑ i ∈ bank, ∑ j ∈ bank, (excess p q i * deficit p q j) • (value i - value j) := by
  obtain ⟨positive, negative⟩ := excess_and_deficit_mass bank p q equalTotal
  rw [cross_read, positive, negative, ← smul_sub]
  congr 1
  simp only [read, ← Finset.sum_sub_distrib, ← sub_smul, (signed_and_absolute_parts p q _).1]

/-- Only distances from positive excess to positive deficit contribute to
this read bound. The zero-variation case has exactly equal reads. -/
theorem read_change_le_variation_mul_diameter (bank : Finset I) (p q : I → ℝ) (value : I → V)
    (equalTotal : (∑ i ∈ bank, p i) = ∑ i ∈ bank, q i) (diameter : ℝ) (nonnegDiameter : 0 ≤ diameter)
    (bounded : ∀ i ∈ bank, ∀ j ∈ bank, 0 < excess p q i → 0 < deficit p q j → ‖value i - value j‖ ≤ diameter) :
    ‖read bank p value - read bank q value‖ ≤ variation bank p q * diameter := by
  by_cases zero : variation bank p q = 0
  · rw [zero_variation_same_read bank p q value zero, sub_self, norm_zero]
    exact mul_nonneg (le_of_eq zero.symm) nonnegDiameter
  obtain ⟨positive, negative⟩ := excess_and_deficit_mass bank p q equalTotal
  have excessNonneg (i : I) : 0 ≤ excess p q i := le_max_right _ _
  have deficitNonneg (i : I) : 0 ≤ deficit p q i := le_max_right _ _
  have massPos : 0 < variation bank p q := lt_of_le_of_ne
    (positive ▸ Finset.sum_nonneg (fun i _ => excessNonneg i)) (Ne.symm zero)
  have localBound (i : I) (hi : i ∈ bank) (j : I) (hj : j ∈ bank) :
      ‖(excess p q i * deficit p q j) • (value i - value j)‖ ≤
        (excess p q i * deficit p q j) * diameter := by
    rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (mul_nonneg (excessNonneg i) (deficitNonneg j))]
    by_cases excessZero : excess p q i = 0
    · simp [excessZero]
    by_cases deficitZero : deficit p q j = 0
    · simp [deficitZero]
    exact mul_le_mul_of_nonneg_left (bounded i hi j hj
      (lt_of_le_of_ne (excessNonneg i) (Ne.symm excessZero)) (lt_of_le_of_ne (deficitNonneg j) (Ne.symm deficitZero)))
      (mul_nonneg (excessNonneg i) (deficitNonneg j))
  have crossBound : ‖∑ i ∈ bank, ∑ j ∈ bank, (excess p q i * deficit p q j) • (value i - value j)‖ ≤
      variation bank p q * (variation bank p q * diameter) := by
    calc
      _ ≤ ∑ i ∈ bank, ‖∑ j ∈ bank, (excess p q i * deficit p q j) • (value i - value j)‖ := norm_sum_le _ _
      _ ≤ ∑ i ∈ bank, ∑ j ∈ bank, (excess p q i * deficit p q j) * diameter := by
        apply Finset.sum_le_sum
        intro i hi
        exact (norm_sum_le _ _).trans (Finset.sum_le_sum (fun j hj => localBound i hi j hj))
      _ = _ := by
        simp_rw [mul_assoc, ← Finset.mul_sum, ← Finset.sum_mul, positive, negative]
  rw [← signed_transport_identity bank p q value equalTotal, ← read, signed_read_difference,
    norm_smul, Real.norm_eq_abs, abs_of_pos massPos] at crossBound
  exact (mul_le_mul_iff_of_pos_left massPos).mp crossBound

end Read

/-- The bound is attained on two keys even when both probability vectors
give strictly positive weight to both keys. -/
theorem bound_attained_with_same_two_key_support (diameter : ℝ) (nonnegDiameter : 0 ≤ diameter) :
    ∃ p q value : Bool → ℝ, (∀ i, 0 < p i ∧ 0 < q i) ∧ (∑ i, p i) = 1 ∧ (∑ i, q i) = 1 ∧
      (∀ i j, ‖value i - value j‖ ≤ diameter) ∧ variation Finset.univ p q = 1 / 2 ∧
      ‖read Finset.univ p value - read Finset.univ q value‖ = variation Finset.univ p q * diameter := by
  let p : Bool → ℝ := fun i => if i then 3 / 4 else 1 / 4
  let q : Bool → ℝ := fun i => if i then 1 / 4 else 3 / 4
  let value : Bool → ℝ := fun i => if i then diameter else 0
  have mass : variation Finset.univ p q = 1 / 2 := by
    norm_num [variation, Fintype.sum_bool, p, q]
  refine ⟨p, q, value, ?_, ?_, ?_, ?_, mass, ?_⟩
  · intro i
    cases i <;> norm_num [p, q]
  · norm_num [Fintype.sum_bool, p]
  · norm_num [Fintype.sum_bool, q]
  · intro i j
    cases i <;> cases j <;> simp [value, Real.norm_eq_abs, abs_of_nonneg nonnegDiameter, nonnegDiameter]
  · have difference : read Finset.univ p value - read Finset.univ q value = diameter / 2 := by
      simp [read, smul_eq_mul, p, q, value]
      ring
    rw [difference, mass, Real.norm_eq_abs, abs_of_nonneg (div_nonneg nonnegDiameter (by norm_num))]
    ring

#print axioms excess_and_deficit_mass
#print axioms signed_read_difference
#print axioms zero_variation_same_read
#print axioms signed_transport_identity
#print axioms read_change_le_variation_mul_diameter
#print axioms bound_attained_with_same_two_key_support

end KAM.ReadVariationDiameter
