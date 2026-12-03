import EdgeMass

/-! Conditional attention writes with independently controlled sender mass and sender mean. -/

open scoped BigOperators

namespace KAM.EdgeFactorial

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

def outside (S : Finset ι) : Finset ι := Finset.univ \ S

noncomputable def groupMass (S : Finset ι) (w : ι → ℝ) : ℝ := ∑ i ∈ S, w i

noncomputable def conditionalMean (S : Finset ι) (w v : ι → ℝ) : ℝ :=
  (∑ i ∈ S, w i * v i) / groupMass S w

noncomputable def mix (m complement sender : ℝ) : ℝ := (1 - m) * complement + m * sender

/-- Keep the recipient complement shape and choose the sender shape and total mass. -/
noncomputable def weights (S : Finset ι) (recipient sender : ι → ℝ) (m : ℝ) (i : ι) : ℝ :=
  if i ∈ S then m * (sender i / groupMass S sender)
  else (1 - m) * (recipient i / groupMass (outside S) recipient)

private theorem sum_partition (S : Finset ι) (f : ι → ℝ) :
    (∑ i, f i) = (∑ i ∈ outside S, f i) + ∑ i ∈ S, f i := by
  unfold outside
  exact (Finset.sum_sdiff (Finset.subset_univ S)).symm

theorem complement_mass (S : Finset ι) (w : ι → ℝ) (hw : ∑ i, w i = 1) :
    groupMass (outside S) w = 1 - groupMass S w := by
  unfold groupMass
  linarith [sum_partition S w]

omit [Fintype ι] [DecidableEq ι] in
private theorem mass_mul_conditional (S : Finset ι) (w v : ι → ℝ) (h : groupMass S w ≠ 0) :
    groupMass S w * conditionalMean S w v = ∑ i ∈ S, w i * v i := by
  unfold conditionalMean
  field_simp [h]

theorem normalized_read_decomposes (S : Finset ι) (w v : ι → ℝ) (hw : ∑ i, w i = 1)
    (hpos : 0 < groupMass S w) (hlt : groupMass S w < 1) :
    EdgeMass.write w v = mix (groupMass S w)
      (conditionalMean (outside S) w v) (conditionalMean S w v) := by
  have hcomplement := complement_mass S w hw
  have hn : groupMass (outside S) w ≠ 0 := by rw [hcomplement]; linarith
  unfold mix EdgeMass.write
  rw [← hcomplement, mass_mul_conditional _ _ _ hn, mass_mul_conditional _ _ _ hpos.ne']
  exact sum_partition S (fun i => w i * v i)

omit [Fintype ι] [DecidableEq ι] in
private theorem scaled_group_read (S : Finset ι) (w v : ι → ℝ) (m : ℝ) :
    (∑ i ∈ S, m * (w i / groupMass S w) * v i) = m * conditionalMean S w v := by
  simp only [conditionalMean, mul_div_assoc, Finset.sum_div, Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro i _
  ring

theorem controlled_write (S : Finset ι) (recipient sender v : ι → ℝ) (m : ℝ) :
    EdgeMass.write (weights S recipient sender m) v =
      mix m (conditionalMean (outside S) recipient v) (conditionalMean S sender v) := by
  unfold EdgeMass.write mix
  rw [sum_partition S (fun i => weights S recipient sender m i * v i)]
  congr 1
  · rw [← scaled_group_read]
    apply Finset.sum_congr rfl
    intro i hi
    have hn : i ∉ S := (Finset.mem_sdiff.mp hi).2
    simp [weights, hn]
  · rw [← scaled_group_read]
    apply Finset.sum_congr rfl
    intro i hi
    simp [weights, hi]

omit [Fintype ι] [DecidableEq ι] in
theorem conditional_constant (S : Finset ι) (w v : ι → ℝ) (c : ℝ)
    (hw : groupMass S w ≠ 0) (hv : ∀ i ∈ S, v i = c) : conditionalMean S w v = c := by
  unfold conditionalMean
  have h : (∑ i ∈ S, w i * v i) = groupMass S w * c := by
    rw [groupMass, Finset.sum_mul]
    exact Finset.sum_congr rfl fun i hi => by rw [hv i hi]
  rw [h]
  field_simp [hw]

theorem controlled_mass (S : Finset ι) (recipient sender : ι → ℝ) (m : ℝ)
    (hrecipient : groupMass (outside S) recipient ≠ 0) (hsender : groupMass S sender ≠ 0) :
    ∑ i, weights S recipient sender m i = 1 := by
  have h := controlled_write S recipient sender (fun _ => 1) m
  rw [conditional_constant _ _ _ 1 hrecipient (by simp), conditional_constant _ _ _ 1 hsender (by simp)] at h
  simp only [EdgeMass.write, mul_one, mix] at h
  linarith

theorem controlled_nonnegative (S : Finset ι) (recipient sender : ι → ℝ) (m : ℝ)
    (hm0 : 0 ≤ m) (hm1 : m ≤ 1) (hr : ∀ i, 0 ≤ recipient i) (hs : ∀ i, 0 ≤ sender i)
    (hrecipient : 0 < groupMass (outside S) recipient) (hsender : 0 < groupMass S sender) (i : ι) :
    0 ≤ weights S recipient sender m i := by
  by_cases hi : i ∈ S
  · simpa [weights, hi] using mul_nonneg hm0 (div_nonneg (hs i) hsender.le)
  · simpa [weights, hi] using mul_nonneg (sub_nonneg.mpr hm1) (div_nonneg (hr i) hrecipient.le)

theorem mass_only (m₀ m₁ complement sender : ℝ) :
    mix m₁ complement sender - mix m₀ complement sender = (m₁ - m₀) * (sender - complement) := by
  unfold mix
  ring

theorem within_sender_only (m complement sender₀ sender₁ : ℝ) :
    mix m complement sender₁ - mix m complement sender₀ = m * (sender₁ - sender₀) := by
  unfold mix
  ring

theorem factorial_interaction (m₀ m₁ complement sender₀ sender₁ : ℝ) :
    (mix m₁ complement sender₁ - mix m₁ complement sender₀) -
      (mix m₀ complement sender₁ - mix m₀ complement sender₀) = (m₁ - m₀) * (sender₁ - sender₀) := by
  unfold mix
  ring

theorem joint_change (m₀ m₁ complement sender₀ sender₁ : ℝ) :
    mix m₁ complement sender₁ - mix m₀ complement sender₀ =
      (m₁ - m₀) * (sender₀ - complement) + m₀ * (sender₁ - sender₀) + (m₁ - m₀) * (sender₁ - sender₀) := by
  unfold mix
  ring

theorem constant_sender_weighting_inert (S : Finset ι) (recipient sender₀ sender₁ v : ι → ℝ) (m c : ℝ)
    (h₀ : groupMass S sender₀ ≠ 0) (h₁ : groupMass S sender₁ ≠ 0) (hv : ∀ i ∈ S, v i = c) :
    EdgeMass.write (weights S recipient sender₀ m) v = EdgeMass.write (weights S recipient sender₁ m) v := by
  rw [controlled_write, controlled_write, conditional_constant _ _ _ _ h₀ hv, conditional_constant _ _ _ _ h₁ hv]

theorem equal_means_preserve_output (m c s : ℝ) (h : c = s) : mix m c s = c := by
  rw [← h]
  unfold mix
  ring

end KAM.EdgeFactorial

#print axioms KAM.EdgeFactorial.complement_mass
#print axioms KAM.EdgeFactorial.normalized_read_decomposes
#print axioms KAM.EdgeFactorial.controlled_write
#print axioms KAM.EdgeFactorial.conditional_constant
#print axioms KAM.EdgeFactorial.controlled_mass
#print axioms KAM.EdgeFactorial.controlled_nonnegative
#print axioms KAM.EdgeFactorial.mass_only
#print axioms KAM.EdgeFactorial.within_sender_only
#print axioms KAM.EdgeFactorial.factorial_interaction
#print axioms KAM.EdgeFactorial.joint_change
#print axioms KAM.EdgeFactorial.constant_sender_weighting_inert
#print axioms KAM.EdgeFactorial.equal_means_preserve_output
