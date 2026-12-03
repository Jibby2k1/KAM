import Mathlib.Analysis.Normed.Module.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Module
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.FieldSimp

namespace KAM.RareGroupMass

def groupWrite {E : Type*} [Add E] [SMul ℝ E] (p : ℝ) (inside outside : E) : E :=
  p • inside + (1 - p) • outside

section Read

variable {E : Type*} [AddCommGroup E] [Module ℝ E]

theorem pinning_difference (p q : ℝ) (editedInside editedOutside : E) :
    groupWrite q editedInside editedOutside - groupWrite p editedInside editedOutside =
      (q - p) • (editedInside - editedOutside) := by
  unfold groupWrite
  module

theorem conditional_and_mass_decomposition (p q : ℝ)
    (stockInside stockOutside editedInside editedOutside : E) :
    groupWrite q editedInside editedOutside - groupWrite p stockInside stockOutside =
      p • (editedInside - stockInside) + (1 - p) • (editedOutside - stockOutside) +
        (q - p) • (editedInside - editedOutside) := by
  unfold groupWrite
  module

theorem conditional_decomposition_with_edited_weights (p q : ℝ)
    (stockInside stockOutside editedInside editedOutside : E) :
    groupWrite q editedInside editedOutside - groupWrite p stockInside stockOutside =
      q • (editedInside - stockInside) + (1 - q) • (editedOutside - stockOutside) +
        (q - p) • (stockInside - stockOutside) := by
  unfold groupWrite
  module

theorem conditional_mass_interaction (p q : ℝ)
    (stockInside stockOutside editedInside editedOutside : E) :
    (groupWrite q editedInside editedOutside - groupWrite p editedInside editedOutside) -
      (groupWrite q stockInside stockOutside - groupWrite p stockInside stockOutside) =
      (q - p) • ((editedInside - editedOutside) - (stockInside - stockOutside)) := by
  unfold groupWrite
  module

end Read

section Norm

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

theorem pinning_norm_exact (p q : ℝ) (editedInside editedOutside : E) :
    ‖groupWrite q editedInside editedOutside - groupWrite p editedInside editedOutside‖ =
      |q - p| * ‖editedInside - editedOutside‖ := by
  rw [pinning_difference, norm_smul, Real.norm_eq_abs]

theorem pinning_norm_bound (p q ε D : ℝ) (editedInside editedOutside : E)
    (massBound : |q - p| ≤ ε) (contrastBound : ‖editedInside - editedOutside‖ ≤ D) :
    ‖groupWrite q editedInside editedOutside - groupWrite p editedInside editedOutside‖ ≤ ε * D := by
  rw [pinning_norm_exact]
  exact mul_le_mul massBound contrastBound (norm_nonneg _) ((abs_nonneg _).trans massBound)

end Norm

noncomputable def tiltedMass (p inside outside : ℝ) : ℝ :=
  p * inside / (p * inside + (1 - p) * outside)

noncomputable def logit (p : ℝ) : ℝ := Real.log (p / (1 - p))

private theorem denominator_pos {p inside outside : ℝ}
    (pPos : 0 < p) (pLt : p < 1) (insidePos : 0 < inside) (outsidePos : 0 < outside) :
    0 < p * inside + (1 - p) * outside :=
  add_pos (mul_pos pPos insidePos) (mul_pos (sub_pos.mpr pLt) outsidePos)

theorem tilted_complement {p inside outside : ℝ}
    (pPos : 0 < p) (pLt : p < 1) (insidePos : 0 < inside) (outsidePos : 0 < outside) :
    1 - tiltedMass p inside outside =
      (1 - p) * outside / (p * inside + (1 - p) * outside) := by
  unfold tiltedMass
  field_simp [(denominator_pos pPos pLt insidePos outsidePos).ne']
  ring

theorem tilted_mass_open {p inside outside : ℝ}
    (pPos : 0 < p) (pLt : p < 1) (insidePos : 0 < inside) (outsidePos : 0 < outside) :
    0 < tiltedMass p inside outside ∧ tiltedMass p inside outside < 1 := by
  have denom := denominator_pos pPos pLt insidePos outsidePos
  refine ⟨div_pos (mul_pos pPos insidePos) denom, sub_pos.mp ?_⟩
  rw [tilted_complement pPos pLt insidePos outsidePos]
  exact div_pos (mul_pos (sub_pos.mpr pLt) outsidePos) denom

theorem tilted_log_odds {p inside outside : ℝ}
    (pPos : 0 < p) (pLt : p < 1) (insidePos : 0 < inside) (outsidePos : 0 < outside) :
    logit (tiltedMass p inside outside) = logit p + Real.log inside - Real.log outside := by
  unfold logit
  have denom := denominator_pos pPos pLt insidePos outsidePos
  rw [tilted_complement pPos pLt insidePos outsidePos]
  change Real.log ((p * inside / (p * inside + (1 - p) * outside)) /
    ((1 - p) * outside / (p * inside + (1 - p) * outside))) = _
  rw [div_div_div_cancel_right₀ denom.ne']
  have pOther : 1 - p ≠ 0 := (sub_pos.mpr pLt).ne'
  rw [Real.log_div (mul_ne_zero pPos.ne' insidePos.ne')
    (mul_ne_zero pOther outsidePos.ne'), Real.log_mul pPos.ne' insidePos.ne',
    Real.log_mul pOther outsidePos.ne', Real.log_div pPos.ne' pOther]
  ring

theorem tilted_mass_change {p inside outside : ℝ}
    (pPos : 0 < p) (pLt : p < 1) (insidePos : 0 < inside) (outsidePos : 0 < outside) :
    tiltedMass p inside outside - p =
      p * (1 - p) * (inside - outside) / (p * inside + (1 - p) * outside) := by
  unfold tiltedMass
  field_simp [(denominator_pos pPos pLt insidePos outsidePos).ne']
  ring

theorem tilt_increases_mass_iff {p inside outside : ℝ}
    (pPos : 0 < p) (pLt : p < 1) (insidePos : 0 < inside) (outsidePos : 0 < outside) :
    p < tiltedMass p inside outside ↔ outside < inside := by
  rw [← sub_pos, tilted_mass_change pPos pLt insidePos outsidePos]
  have pFactor : 0 < p * (1 - p) := mul_pos pPos (sub_pos.mpr pLt)
  have denom := denominator_pos pPos pLt insidePos outsidePos
  constructor
  · intro increase
    by_contra! other
    have n := div_nonpos_of_nonpos_of_nonneg
      (mul_nonpos_of_nonneg_of_nonpos pFactor.le (sub_nonpos.mpr other)) denom.le
    exact (not_lt.mpr n) increase
  · intro other
    exact div_pos (mul_pos pFactor (sub_pos.mpr other)) denom

section FiniteBank

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

noncomputable def mass (slots : Finset ι) (weights : ι → ℝ) : ℝ :=
  ∑ i ∈ slots, weights i

noncomputable def conditionalMean {E : Type*} [AddCommGroup E] [Module ℝ E]
    (slots : Finset ι) (weights : ι → ℝ) (values : ι → E) : E :=
  (mass slots weights)⁻¹ • ∑ i ∈ slots, weights i • values i

theorem finite_read_is_group_write {E : Type*} [AddCommGroup E] [Module ℝ E]
    (slots : Finset ι) (weights : ι → ℝ) (values : ι → E)
    (normalized : (∑ i, weights i) = 1)
    (inNonzero : mass slots weights ≠ 0) (outNonzero : mass slotsᶜ weights ≠ 0) :
    groupWrite (mass slots weights)
      (conditionalMean slots weights values) (conditionalMean slotsᶜ weights values) =
      ∑ i, weights i • values i := by
  have split : mass slots weights + mass slotsᶜ weights = 1 :=
    (Finset.sum_add_sum_compl slots weights).trans normalized
  have outside : 1 - mass slots weights = mass slotsᶜ weights := by linarith only [split]
  unfold groupWrite conditionalMean
  rw [outside, smul_inv_smul₀ inNonzero, smul_inv_smul₀ outNonzero]
  exact Finset.sum_add_sum_compl slots (fun i => weights i • values i)

noncomputable def conditionalPartition (slots : Finset ι) (weights scores : ι → ℝ) : ℝ :=
  mass slots (fun i => weights i * Real.exp (scores i)) / mass slots weights

noncomputable def softmaxTiltedGroupMass (slots : Finset ι) (weights scores : ι → ℝ) : ℝ :=
  mass slots (fun i => weights i * Real.exp (scores i)) /
    (∑ i, weights i * Real.exp (scores i))

theorem finite_tilt_factors (slots : Finset ι) (weights scores : ι → ℝ)
    (normalized : (∑ i, weights i) = 1)
    (inNonzero : mass slots weights ≠ 0) (outNonzero : mass slotsᶜ weights ≠ 0) :
    softmaxTiltedGroupMass slots weights scores =
      tiltedMass (mass slots weights)
        (conditionalPartition slots weights scores) (conditionalPartition slotsᶜ weights scores) := by
  have weightSplit : mass slots weights + mass slotsᶜ weights = 1 :=
    (Finset.sum_add_sum_compl slots weights).trans normalized
  have outside : 1 - mass slots weights = mass slotsᶜ weights := by linarith only [weightSplit]
  unfold softmaxTiltedGroupMass tiltedMass conditionalPartition
  rw [outside, mul_div_cancel₀ _ inNonzero, mul_div_cancel₀ _ outNonzero]
  have sumTilt := Finset.sum_add_sum_compl slots (fun i => weights i * Real.exp (scores i))
  exact congrArg (fun denominator => mass slots (fun i => weights i * Real.exp (scores i)) / denominator)
    sumTilt.symm

theorem finite_group_tilt_log_odds (slots : Finset ι) (weights scores : ι → ℝ)
    (normalized : (∑ i, weights i) = 1) (weightsPos : ∀ i, 0 < weights i)
    (inNonempty : slots.Nonempty) (outNonempty : slotsᶜ.Nonempty) :
    logit (softmaxTiltedGroupMass slots weights scores) =
      logit (mass slots weights) + Real.log (conditionalPartition slots weights scores) -
        Real.log (conditionalPartition slotsᶜ weights scores) := by
  have weightPos (part : Finset ι) (nonempty : part.Nonempty) : 0 < mass part weights :=
    Finset.sum_pos (fun i _ => weightsPos i) nonempty
  have partitionPos (part : Finset ι) (nonempty : part.Nonempty) :
      0 < conditionalPartition part weights scores :=
    div_pos (Finset.sum_pos (fun i _ => mul_pos (weightsPos i) (Real.exp_pos _)) nonempty)
      (weightPos part nonempty)
  have inPos := weightPos slots inNonempty
  have outPos := weightPos slotsᶜ outNonempty
  have weightSplit : mass slots weights + mass slotsᶜ weights = 1 :=
    (Finset.sum_add_sum_compl slots weights).trans normalized
  have inLt : mass slots weights < 1 := by linarith only [weightSplit, outPos]
  rw [finite_tilt_factors slots weights scores normalized inPos.ne' outPos.ne']
  exact tilted_log_odds inPos inLt (partitionPos slots inNonempty) (partitionPos slotsᶜ outNonempty)

end FiniteBank

end KAM.RareGroupMass
