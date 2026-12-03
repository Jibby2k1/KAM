import Mathlib.Algebra.BigOperators.Field
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Real-arithmetic identities for replacing selected attention value writes.
    Each real value can stand for one coordinate of a vector. -/

open scoped BigOperators

namespace KAM.EdgeMass

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

noncomputable def write (w v : ι → ℝ) : ℝ := ∑ i, w i * v i

noncomputable def hybrid (S : Finset ι) (p f : ι → ℝ) (i : ι) : ℝ :=
  if i ∈ S then f i else p i

noncomputable def deltaMass (S : Finset ι) (p f : ι → ℝ) : ℝ :=
  ∑ i ∈ S, (f i - p i)

noncomputable def deltaWrite (S : Finset ι) (p f v : ι → ℝ) : ℝ :=
  ∑ i ∈ S, (f i - p i) * v i

noncomputable def zeroOn (S : Finset ι) (v : ι → ℝ) (i : ι) : ℝ :=
  if i ∈ S then 0 else v i

noncomputable def normalized (S : Finset ι) (p f : ι → ℝ) (i : ι) : ℝ :=
  hybrid S p f i / ∑ j, hybrid S p f j

theorem hybrid_mass (S : Finset ι) (p f : ι → ℝ) (hp : ∑ i, p i = 1) :
    ∑ i, hybrid S p f i = 1 + deltaMass S p f := by
  calc
    (∑ i, hybrid S p f i) = ∑ i, (p i + if i ∈ S then f i - p i else 0) := by
      apply Finset.sum_congr rfl
      intro i _
      by_cases hi : i ∈ S <;> simp [hybrid, hi]
    _ = 1 + deltaMass S p f := by
      rw [Finset.sum_add_distrib, hp, deltaMass, Finset.sum_ite_mem]
      simp

theorem raw_restoration_delta (S : Finset ι) (p f v : ι → ℝ) :
    write (hybrid S p f) v - write p v = deltaWrite S p f v := by
  unfold write deltaWrite
  rw [← Finset.sum_sub_distrib]
  calc
    (∑ i, (hybrid S p f i * v i - p i * v i)) =
        ∑ i, (if i ∈ S then (f i - p i) * v i else 0) := by
      apply Finset.sum_congr rfl
      intro i _
      by_cases hi : i ∈ S <;> simp [hybrid, hi, sub_mul]
    _ = _ := by rw [Finset.sum_ite_mem]; simp

theorem zeroing_extracts_sender_write (S : Finset ι) (w v : ι → ℝ) :
    write w v - write w (zeroOn S v) = ∑ i ∈ S, w i * v i := by
  unfold write
  rw [← Finset.sum_sub_distrib]
  calc
    (∑ i, (w i * v i - w i * zeroOn S v i)) =
        ∑ i, (if i ∈ S then w i * v i else 0) := by
      apply Finset.sum_congr rfl
      intro i _
      by_cases hi : i ∈ S <;> simp [zeroOn, hi]
    _ = _ := by rw [Finset.sum_ite_mem]; simp

theorem restoration_uses_zeroed_reads (S : Finset ι) (p f v : ι → ℝ) :
    write (hybrid S p f) v = write p (zeroOn S v) + (write f v - write f (zeroOn S v)) := by
  have h := raw_restoration_delta S p f v
  rw [zeroing_extracts_sender_write]
  have hp := zeroing_extracts_sender_write S p v
  simp only [deltaWrite, sub_mul, Finset.sum_sub_distrib] at h
  linarith

theorem normalized_restoration_delta (S : Finset ι) (p f v : ι → ℝ)
    (hp : ∑ i, p i = 1) (hm : 1 + deltaMass S p f ≠ 0) :
    write (normalized S p f) v - write p v =
      (deltaWrite S p f v - write p v * deltaMass S p f) / (1 + deltaMass S p f) := by
  have hnorm : write (normalized S p f) v = write (hybrid S p f) v / (1 + deltaMass S p f) := by
    unfold write normalized
    simp_rw [hybrid_mass S p f hp, div_mul_eq_mul_div]
    rw [Finset.sum_div]
  have hraw : write (hybrid S p f) v = write p v + deltaWrite S p f v := by
    linarith [raw_restoration_delta S p f v]
  rw [hnorm, hraw]
  field_simp [hm]
  ring

theorem normalized_restoration_centered (S : Finset ι) (p f v : ι → ℝ)
    (hp : ∑ i, p i = 1) (hm : 1 + deltaMass S p f ≠ 0) :
    write (normalized S p f) v - write p v =
      (∑ i ∈ S, (f i - p i) * (v i - write p v)) / (1 + deltaMass S p f) := by
  rw [normalized_restoration_delta S p f v hp hm]
  simp_rw [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, deltaWrite, deltaMass, mul_comm (write p v)]

theorem constant_sender_only_mass (S : Finset ι) (p f v : ι → ℝ) (c : ℝ)
    (hc : ∀ i ∈ S, v i = c) :
    write (hybrid S p f) v - write p v = c * deltaMass S p f := by
  rw [raw_restoration_delta]
  unfold deltaWrite deltaMass
  rw [mul_comm c, Finset.sum_mul]
  exact Finset.sum_congr rfl fun i hi => by rw [hc i hi]

theorem constant_values_normalized_unchanged (S : Finset ι) (p f v : ι → ℝ) (c : ℝ)
    (hp : ∑ i, p i = 1) (hm : 1 + deltaMass S p f ≠ 0) (hc : ∀ i, v i = c) :
    write (normalized S p f) v = write p v := by
  have hrecipient : write p v = c := by
    unfold write
    simp_rw [hc]
    rw [← Finset.sum_mul, hp, one_mul]
  have h := normalized_restoration_delta S p f v hp hm
  have hconstant := constant_sender_only_mass S p f v c (fun i _ => hc i)
  rw [raw_restoration_delta] at hconstant
  rw [hconstant, hrecipient, sub_self, zero_div] at h
  linarith

end KAM.EdgeMass

#print axioms KAM.EdgeMass.hybrid_mass
#print axioms KAM.EdgeMass.raw_restoration_delta
#print axioms KAM.EdgeMass.zeroing_extracts_sender_write
#print axioms KAM.EdgeMass.restoration_uses_zeroed_reads
#print axioms KAM.EdgeMass.normalized_restoration_delta
#print axioms KAM.EdgeMass.normalized_restoration_centered
#print axioms KAM.EdgeMass.constant_sender_only_mass
#print axioms KAM.EdgeMass.constant_values_normalized_unchanged
