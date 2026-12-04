import Mathlib.Algebra.BigOperators.Field
import Mathlib.Algebra.Module.BigOperators
import Mathlib.Analysis.Normed.Module.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
## Restore evidence mass while retaining both conditional distributions

On a common finite bank, split the keys into evidence and its complement.
The original distribution must have positive mass in both groups. Give
evidence the prescribed mass `g` and keep both conditional distributions.
When `g` is zero or one, the group of zero new mass has no new conditional
distribution, but its original shape still defines the mixture formula.

These are ideal real-arithmetic identities. They do not establish native
route equality or the effects of numerical rounding.
-/

open scoped BigOperators

namespace KAM.EvidenceMassRestore

variable {I : Type*} [DecidableEq I]

noncomputable def groupMass (keys : Finset I) (q : I → ℝ) : ℝ := ∑ i ∈ keys, q i

noncomputable def conditionalShare (keys : Finset I) (q : I → ℝ) (i : I) : ℝ := q i / groupMass keys q

noncomputable def restored (bank evidence : Finset I) (q : I → ℝ) (g : ℝ) (i : I) : ℝ :=
  if i ∈ evidence then q i * (g / groupMass evidence q)
  else q i * ((1 - g) / groupMass (bank \ evidence) q)

private theorem sum_partition {A : Type*} [AddCommMonoid A] (bank evidence : Finset I)
    (subset : evidence ⊆ bank) (f : I → A) :
    (∑ i ∈ bank, f i) = (∑ i ∈ evidence, f i) + ∑ i ∈ bank \ evidence, f i := by
  rw [add_comm]
  exact (Finset.sum_sdiff subset).symm

/-- The assigned evidence mass multiplies the original conditional evidence share. -/
theorem restored_evidence_share (bank evidence : Finset I) (q : I → ℝ) (g : ℝ) {i : I} (hi : i ∈ evidence) :
    restored bank evidence q g i = g * conditionalShare evidence q i := by
  simp only [restored, if_pos hi, conditionalShare, div_eq_mul_inv]
  ring

/-- The remaining mass multiplies the original conditional complement share. -/
theorem restored_complement_share (bank evidence : Finset I) (q : I → ℝ) (g : ℝ) {i : I} (hi : i ∉ evidence) :
    restored bank evidence q g i = (1 - g) * conditionalShare (bank \ evidence) q i := by
  simp only [restored, if_neg hi, conditionalShare, div_eq_mul_inv]
  ring

omit [DecidableEq I] in
private theorem sum_scaled_shares (keys : Finset I) (q : I → ℝ) (m : ℝ) (nonzero : groupMass keys q ≠ 0) :
    (∑ i ∈ keys, m * conditionalShare keys q i) = m := by
  simp only [conditionalShare, ← Finset.mul_sum, ← Finset.sum_div]
  change m * (groupMass keys q / groupMass keys q) = m
  rw [div_self nonzero, mul_one]

/-- The assignment achieves the specified masses in both groups. -/
theorem restored_group_masses (bank evidence : Finset I) (q : I → ℝ) (g : ℝ)
    (evidencePositive : 0 < groupMass evidence q) (complementPositive : 0 < groupMass (bank \ evidence) q) :
    groupMass evidence (restored bank evidence q g) = g ∧
    groupMass (bank \ evidence) (restored bank evidence q g) = 1 - g := by
  constructor
  · unfold groupMass
    calc
      _ = ∑ i ∈ evidence, g * conditionalShare evidence q i :=
        Finset.sum_congr rfl (fun _ hi => restored_evidence_share bank evidence q g hi)
      _ = _ := sum_scaled_shares evidence q g evidencePositive.ne'
  · unfold groupMass
    calc
      _ = ∑ i ∈ bank \ evidence, (1 - g) * conditionalShare (bank \ evidence) q i :=
        Finset.sum_congr rfl (fun _ hi => restored_complement_share bank evidence q g (Finset.mem_sdiff.mp hi).2)
      _ = _ := sum_scaled_shares (bank \ evidence) q (1 - g) complementPositive.ne'

/-- For `g` in `[0, 1]`, the restored weights form a probability distribution on the bank. -/
theorem restored_nonnegative_normalized (bank evidence : Finset I) (subset : evidence ⊆ bank)
    (q : I → ℝ) (nonnegative : ∀ i ∈ bank, 0 ≤ q i) (g : ℝ) (gNonnegative : 0 ≤ g) (gLeOne : g ≤ 1)
    (evidencePositive : 0 < groupMass evidence q) (complementPositive : 0 < groupMass (bank \ evidence) q) :
    (∀ i ∈ bank, 0 ≤ restored bank evidence q g i) ∧ groupMass bank (restored bank evidence q g) = 1 := by
  constructor
  · intro i hi
    by_cases inEvidence : i ∈ evidence
    · rw [restored, if_pos inEvidence]
      exact mul_nonneg (nonnegative i hi) (div_nonneg gNonnegative evidencePositive.le)
    · rw [restored, if_neg inEvidence]
      exact mul_nonneg (nonnegative i hi) (div_nonneg (sub_nonneg.mpr gLeOne) complementPositive.le)
  · obtain ⟨left, right⟩ := restored_group_masses bank evidence q g evidencePositive complementPositive
    calc
      groupMass bank (restored bank evidence q g) = groupMass evidence (restored bank evidence q g) +
          groupMass (bank \ evidence) (restored bank evidence q g) := sum_partition bank evidence subset _
      _ = 1 := by rw [left, right]; ring

/-- Provided the new evidence mass is positive, the normalized evidence shares are unchanged. -/
theorem restored_evidence_conditionals (bank evidence : Finset I) (q : I → ℝ) (g : ℝ)
    (evidencePositive : 0 < groupMass evidence q) (complementPositive : 0 < groupMass (bank \ evidence) q)
    (gPositive : 0 < g) {i : I} (hi : i ∈ evidence) :
    conditionalShare evidence (restored bank evidence q g) i = conditionalShare evidence q i := by
  have mass := (restored_group_masses bank evidence q g evidencePositive complementPositive).1
  calc
    conditionalShare evidence (restored bank evidence q g) i = restored bank evidence q g i / g := by
      simp only [conditionalShare, mass]
    _ = conditionalShare evidence q i := by rw [restored_evidence_share bank evidence q g hi]; field_simp [gPositive.ne']

/-- Provided the new complement mass is positive, the normalized complement shares are unchanged. -/
theorem restored_complement_conditionals (bank evidence : Finset I) (q : I → ℝ) (g : ℝ)
    (evidencePositive : 0 < groupMass evidence q) (complementPositive : 0 < groupMass (bank \ evidence) q)
    (gLtOne : g < 1) {i : I} (hi : i ∈ bank \ evidence) :
    conditionalShare (bank \ evidence) (restored bank evidence q g) i = conditionalShare (bank \ evidence) q i := by
  have mass := (restored_group_masses bank evidence q g evidencePositive complementPositive).2
  calc
    conditionalShare (bank \ evidence) (restored bank evidence q g) i = restored bank evidence q g i / (1 - g) := by
      simp only [conditionalShare, mass]
    _ = conditionalShare (bank \ evidence) q i := by
      rw [restored_complement_share bank evidence q g (Finset.mem_sdiff.mp hi).2]
      field_simp [(sub_pos.mpr gLtOne).ne']

section Vector

variable {V : Type*} [SeminormedAddCommGroup V] [NormedSpace ℝ V]

noncomputable def write (keys : Finset I) (q : I → ℝ) (value : I → V) : V :=
  ∑ i ∈ keys, q i • value i

noncomputable def conditionalMean (keys : Finset I) (q : I → ℝ) (value : I → V) : V :=
  write keys (conditionalShare keys q) value

omit [DecidableEq I] in
private theorem mass_smul_conditional_mean (keys : Finset I) (q : I → ℝ) (value : I → V)
    (nonzero : groupMass keys q ≠ 0) : groupMass keys q • conditionalMean keys q value = write keys q value := by
  simp only [conditionalMean, write, Finset.smul_sum, smul_smul, conditionalShare]
  apply Finset.sum_congr rfl
  intro i _
  have factors : groupMass keys q * (q i / groupMass keys q) = q i := by field_simp [nonzero]
  rw [factors]

/-- The new read is the prescribed mixture of the original conditional means. -/
theorem restored_write_mixture (bank evidence : Finset I) (subset : evidence ⊆ bank)
    (q : I → ℝ) (g : ℝ) (value : I → V) :
    write bank (restored bank evidence q g) value =
      g • conditionalMean evidence q value + (1 - g) • conditionalMean (bank \ evidence) q value := by
  simp only [conditionalMean, write, Finset.smul_sum, smul_smul]
  rw [sum_partition bank evidence subset]
  congr 1
  · apply Finset.sum_congr rfl
    intro i hi
    rw [restored_evidence_share bank evidence q g hi]
  · apply Finset.sum_congr rfl
    intro i hi
    rw [restored_complement_share bank evidence q g (Finset.mem_sdiff.mp hi).2]

/-- The ideal write change is the change in evidence mass times the contrast
between the two original conditional means. -/
theorem write_delta_is_mass_times_mean_contrast (bank evidence : Finset I) (subset : evidence ⊆ bank)
    (q : I → ℝ) (normalized : groupMass bank q = 1) (g : ℝ) (value : I → V)
    (evidencePositive : 0 < groupMass evidence q) (complementPositive : 0 < groupMass (bank \ evidence) q) :
    write bank (restored bank evidence q g) value - write bank q value =
      (g - groupMass evidence q) • (conditionalMean evidence q value - conditionalMean (bank \ evidence) q value) := by
  have complementMass : groupMass (bank \ evidence) q = 1 - groupMass evidence q := by
    have partition : groupMass bank q = groupMass evidence q + groupMass (bank \ evidence) q :=
      sum_partition bank evidence subset q
    linarith
  have oldWrite : write bank q value =
      groupMass evidence q • conditionalMean evidence q value +
      (1 - groupMass evidence q) • conditionalMean (bank \ evidence) q value := by
    rw [← complementMass, mass_smul_conditional_mean _ _ _ evidencePositive.ne',
      mass_smul_conditional_mean _ _ _ complementPositive.ne']
    exact sum_partition bank evidence subset _
  rw [restored_write_mixture bank evidence subset, oldWrite, add_sub_add_comm, ← sub_smul, ← sub_smul]
  rw [show (1 - g) - (1 - groupMass evidence q) = -(g - groupMass evidence q) by ring,
    neg_smul, ← sub_eq_add_neg, ← smul_sub]

/-- The displacement norm factors exactly into the scalar mass change and
the distance between the original conditional means. -/
theorem write_delta_norm (bank evidence : Finset I) (subset : evidence ⊆ bank)
    (q : I → ℝ) (normalized : groupMass bank q = 1) (g : ℝ) (value : I → V)
    (evidencePositive : 0 < groupMass evidence q) (complementPositive : 0 < groupMass (bank \ evidence) q) :
    ‖write bank (restored bank evidence q g) value - write bank q value‖ =
      |g - groupMass evidence q| * ‖conditionalMean evidence q value - conditionalMean (bank \ evidence) q value‖ := by
  rw [write_delta_is_mass_times_mean_contrast bank evidence subset q normalized g value evidencePositive complementPositive,
    norm_smul, Real.norm_eq_abs]

end Vector

#print axioms restored_evidence_share
#print axioms restored_complement_share
#print axioms restored_group_masses
#print axioms restored_nonnegative_normalized
#print axioms restored_evidence_conditionals
#print axioms restored_complement_conditionals
#print axioms restored_write_mixture
#print axioms write_delta_is_mass_times_mean_contrast
#print axioms write_delta_norm

end KAM.EvidenceMassRestore
