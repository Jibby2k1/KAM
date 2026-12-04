import Mathlib.Algebra.BigOperators.Field
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.BigOperators.Group.Finset.Sigma
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
## Balanced controls for finite clause pairing

Each control permutes the second matcher's partners while keeping the two
lists of matcher scores fixed. For a balanced ensemble, each anchor sees
each possible partner exactly once. The result concerns the ensemble mean of
the centered covariance over real scores. It gives no guarantee about a
single control or about a downstream nonlinear score.
-/

open scoped BigOperators

namespace KAM.ClausePairRotations

noncomputable def mean {I : Type*} [Fintype I] (a : I → ℝ) : ℝ :=
  (∑ i, a i) / (Fintype.card I : ℝ)

noncomputable def centered {I : Type*} [Fintype I] (a : I → ℝ) (i : I) : ℝ :=
  a i - mean a

/-- The first matcher uses the anchor index and the second uses its assigned partner. -/
noncomputable def covariance {I : Type*} [Fintype I] (a b : I → ℝ) (partner : Equiv.Perm I) : ℝ :=
  mean (fun i => centered a i * centered b (partner i))

/-- Each partner permutation preserves the second matcher's marginal mean. -/
theorem mean_permute {I : Type*} [Fintype I] (a : I → ℝ) (p : Equiv.Perm I) :
    mean (fun i => a (p i)) = mean a := by
  unfold mean
  rw [Equiv.sum_comp p a]

/-- The original pairing is unchanged if both matchers are reindexed together. -/
theorem covariance_joint_reindex {I : Type*} [Fintype I] (a b : I → ℝ) (p : Equiv.Perm I) :
    covariance (fun i => a (p i)) (fun i => b (p i)) (Equiv.refl I) =
      covariance a b (Equiv.refl I) := by
  have reindex (x : I → ℝ) (i : I) : centered (fun j => x (p j)) i = centered x (p i) := by
    simp only [centered, mean_permute]
  simp only [covariance, Equiv.refl_apply, reindex]
  unfold mean
  rw [Equiv.sum_comp p (fun i => centered a i * centered b i)]

theorem sum_centered_eq_zero {I : Type*} [Fintype I] [Nonempty I] (a : I → ℝ) :
    (∑ i, centered a i) = 0 := by
  have hc : (Fintype.card I : ℝ) ≠ 0 := by
    exact_mod_cast Fintype.card_ne_zero
  simp only [centered, Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  unfold mean
  rw [mul_div_cancel₀ _ hc, sub_self]

/-- Fully balanced partners cancel in the mean, with no assumption on the matchers. -/
theorem balanced_mean_covariance_eq_zero {I R : Type*} [Fintype I] [Nonempty I] [Fintype R]
    (a b : I → ℝ) (partners : R → Equiv.Perm I)
    (balanced : ∀ i, Function.Bijective (fun r => partners r i)) :
    mean (fun r => covariance a b (partners r)) = 0 := by
  have hPartner (i : I) : (∑ r, centered b (partners r i)) = 0 := calc
    _ = ∑ j, centered b j := (Equiv.ofBijective _ (balanced i)).sum_comp (centered b)
    _ = 0 := sum_centered_eq_zero b
  unfold covariance mean
  simp only [← Finset.sum_div]
  rw [Finset.sum_comm]
  simp only [← Finset.mul_sum, hPartner, mul_zero, Finset.sum_const_zero, zero_div]

/-- All translations give an explicit balanced ensemble on any finite additive group. -/
theorem translation_mean_covariance_eq_zero {I : Type*} [Fintype I] [AddGroup I] (a b : I → ℝ) :
    mean (fun r => covariance a b (Equiv.addLeft r)) = 0 := by
  apply balanced_mean_covariance_eq_zero
  intro i
  exact (Equiv.addRight i).bijective

/-- Withhold one control and the remaining covariances sum to its negative.
For at least two controls, divide by their remaining count to get the
mean offset. Withholding the original pairing can break mean cancellation. -/
theorem remaining_sum_covariance {I R : Type*} [Fintype I] [Nonempty I]
    [Fintype R] [Nonempty R] [DecidableEq R] (a b : I → ℝ) (partners : R → Equiv.Perm I)
    (balanced : ∀ i, Function.Bijective (fun r => partners r i)) (withheld : R) :
    (∑ r ∈ Finset.univ.erase withheld, covariance a b (partners r)) =
      -covariance a b (partners withheld) := by
  have hc : (Fintype.card R : ℝ) ≠ 0 := by
    exact_mod_cast Fintype.card_ne_zero
  have h := balanced_mean_covariance_eq_zero a b partners balanced
  unfold mean at h
  have hSum := (div_eq_zero_iff.mp h).resolve_right hc
  have hSplit := Finset.sum_erase_add Finset.univ
    (fun r => covariance a b (partners r)) (Finset.mem_univ withheld)
  rw [hSum] at hSplit
  rw [eq_neg_of_add_eq_zero_left hSplit]

def swap : Equiv.Perm Bool :=
  ⟨Bool.not, Bool.not, Bool.not_not, Bool.not_not⟩

/-- The finite-family covariance specializes to the two-clause difference product. -/
theorem two_clause_difference_product (a b : Bool → ℝ) :
    covariance a b (Equiv.refl Bool) = (a true - a false) * (b true - b false) / 4 := by
  simp only [covariance, centered, mean, Equiv.refl_apply, Fintype.sum_bool, Fintype.card_bool, Nat.cast_ofNat]
  ring

/-- Two balanced partners can give opposite, nonzero individual covariances. -/
theorem two_nonzero_controls :
    let score : Bool → ℝ := fun i => if i then 1 else -1
    let partners : Bool → Equiv.Perm Bool := fun r => if r then swap else Equiv.refl Bool
    (∀ i, Function.Bijective (fun r => partners r i)) ∧
      covariance score score (partners false) = 1 ∧ covariance score score (partners true) = -1 := by
  dsimp only
  refine ⟨?_, ?_, ?_⟩
  · intro i
    cases i
    · convert (Equiv.refl Bool).bijective using 1
      funext r
      cases r <;> rfl
    · convert swap.bijective using 1
      funext r
      cases r <;> rfl
  · norm_num [two_clause_difference_product]
  · norm_num [covariance, centered, mean, Fintype.sum_bool, Fintype.card_bool, swap]

#print axioms mean_permute
#print axioms covariance_joint_reindex
#print axioms sum_centered_eq_zero
#print axioms balanced_mean_covariance_eq_zero
#print axioms translation_mean_covariance_eq_zero
#print axioms remaining_sum_covariance
#print axioms two_clause_difference_product
#print axioms two_nonzero_controls

end KAM.ClausePairRotations
