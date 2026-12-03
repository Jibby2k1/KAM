import MomentWrite
import BinaryKL

namespace KAM.FiniteMomentWrite

open scoped BigOperators

variable {ι X V : Type*} [Fintype ι]
variable [AddCommGroup X] [Module ℝ X]
variable [NormedAddCommGroup V] [NormedSpace ℝ V]

noncomputable def forwardKL (p r : ι → ℝ) : ℝ := ∑ i, klTerm (p i) (r i)

private theorem scaled_term_lower (p q P Q : ℝ)
    (hp : 0 < p) (hq : 0 < q) (hP : 0 < P) (hQ : 0 < Q) :
    p*(Real.log P-Real.log Q)+p-(P/Q)*q ≤ klTerm p q := by
  have h := Real.log_le_sub_one_of_pos (div_pos (mul_pos hq hP) (mul_pos hp hQ))
  rw [Real.log_div (mul_pos hq hP).ne' (mul_pos hp hQ).ne',
    Real.log_mul hq.ne' hP.ne',Real.log_mul hp.ne' hQ.ne'] at h
  have bound := mul_le_mul_of_nonneg_left h hp.le
  have ratio : p*(q*P/(p*Q)-1) = (P/Q)*q-p := by
    field_simp [hp.ne',hQ.ne']
  rw [ratio] at bound
  unfold klTerm
  linarith only [bound]

omit [Fintype ι] in
/-- Coarsening a positive finite bank into one block can only decrease its KL contribution. -/
theorem finite_log_sum_bound (s : Finset ι) (hs : s.Nonempty) (p r : ι → ℝ)
    (hp : ∀ i, 0 < p i) (hr : ∀ i, 0 < r i) :
    klTerm (∑ i ∈ s, p i) (∑ i ∈ s, r i) ≤ ∑ i ∈ s, klTerm (p i) (r i) := by
  let P := ∑ i ∈ s, p i
  let Q := ∑ i ∈ s, r i
  have hP : 0 < P := Finset.sum_pos (fun i _ => hp i) hs
  have hQ : 0 < Q := Finset.sum_pos (fun i _ => hr i) hs
  calc
    klTerm P Q =
        ∑ i ∈ s, (p i*(Real.log P-Real.log Q)+p i-(P/Q)*r i) := by
      rw [Finset.sum_sub_distrib,Finset.sum_add_distrib,← Finset.sum_mul,← Finset.mul_sum]
      change klTerm P Q = P*(Real.log P-Real.log Q)+P-(P/Q)*Q
      rw [div_mul_cancel₀ _ hQ.ne']
      unfold klTerm
      ring
    _ ≤ _ := Finset.sum_le_sum fun i _ => scaled_term_lower _ _ _ _ (hp i) (hr i) hP hQ

theorem finite_forward_KL_nonnegative (p r : ι → ℝ) (hp : ∀ i, 0 < p i)
    (hr : ∀ i, 0 < r i) (mass : ∑ i, p i = ∑ i, r i) : 0 ≤ forwardKL p r := by
  have point (i : ι) : p i-r i ≤ klTerm (p i) (r i) := by
    simpa using scaled_term_lower (p i) (r i) 1 1 (hp i) (hr i) (by norm_num) (by norm_num)
  have allRows : (∑ i, (p i-r i)) ≤ forwardKL p r :=
    Finset.sum_le_sum fun i _ => point i
  simpa only [Finset.sum_sub_distrib,mass,sub_self] using allRows

private theorem positive_set_gap (p r : ι → ℝ) (mass : ∑ i, p i = ∑ i, r i) :
    let S := Finset.univ.filter (fun i => r i < p i)
    (∑ i ∈ S, p i)-(∑ i ∈ S, r i) = variation p r := by
  classical
  dsimp only
  rw [← Finset.sum_sub_distrib,Finset.sum_filter,← (signed_parts_equal_variation p r mass).1]
  apply Finset.sum_congr rfl
  intro i _
  by_cases h : r i < p i
  · simp [h,rise,max_eq_left (sub_nonneg.mpr h.le)]
  · simp [h,rise,max_eq_right (sub_nonpos.mpr (le_of_not_gt h))]

/-- Natural-log Pinsker for finite strictly positive probability rows, using TV = half L1. -/
theorem finite_pinsker_squared (p r : ι → ℝ) (hp : ∀ i, 0 < p i) (hr : ∀ i, 0 < r i)
    (pm : ∑ i, p i = 1) (rm : ∑ i, r i = 1) :
    2*(variation p r)^2 ≤ forwardKL p r := by
  classical
  have mass := pm.trans rm.symm
  by_cases ht : variation p r = 0
  · simpa [ht] using finite_forward_KL_nonnegative p r hp hr mass
  let S := Finset.univ.filter (fun i => r i < p i)
  let T := Finset.univ.filter (fun i => ¬ r i < p i)
  let A := ∑ i ∈ S, p i
  let B := ∑ i ∈ S, r i
  have gap : A-B = variation p r := positive_set_gap p r mass
  have pTotal : A + (∑ i ∈ T, p i) = 1 := by
    exact (Finset.sum_filter_add_sum_filter_not Finset.univ _ _).trans pm
  have rTotal : B + (∑ i ∈ T, r i) = 1 := by
    exact (Finset.sum_filter_add_sum_filter_not Finset.univ _ _).trans rm
  have hS : S.Nonempty := by
    by_contra no
    have hEmpty := Finset.not_nonempty_iff_eq_empty.mp no
    dsimp only [A,B] at gap
    rw [hEmpty] at gap
    simp only [Finset.sum_empty,sub_zero] at gap
    exact ht gap.symm
  have hT : T.Nonempty := by
    by_contra no
    have hEmpty := Finset.not_nonempty_iff_eq_empty.mp no
    rw [hEmpty] at pTotal rTotal
    simp only [Finset.sum_empty,add_zero] at pTotal rTotal
    rw [pTotal,rTotal,sub_self] at gap
    exact ht gap.symm
  have Apos : 0 < A := Finset.sum_pos (fun i _ => hp i) hS
  have Bpos : 0 < B := Finset.sum_pos (fun i _ => hr i) hS
  have pT : 0 < ∑ i ∈ T, p i := Finset.sum_pos (fun i _ => hp i) hT
  have rT : 0 < ∑ i ∈ T, r i := Finset.sum_pos (fun i _ => hr i) hT
  have hh := binary_pinsker A B ⟨Apos,by linarith only [pTotal,pT]⟩
    ⟨Bpos,by linarith only [rTotal,rT]⟩
  have left := finite_log_sum_bound S hS p r hp hr
  have right := finite_log_sum_bound T hT p r hp hr
  have cp : ∑ i ∈ T, p i = 1 - A := by linarith only [pTotal]
  have cr : ∑ i ∈ T, r i = 1 - B := by linarith only [rTotal]
  rw [cp,cr] at right
  have whole : (∑ i ∈ S, klTerm (p i) (r i)) + (∑ i ∈ T, klTerm (p i) (r i)) =
      forwardKL p r := Finset.sum_filter_add_sum_filter_not Finset.univ _ _
  rw [gap] at hh
  exact hh.trans (by rw [← whole]; exact add_le_add left right)

theorem finite_pinsker (p r : ι → ℝ) (hp : ∀ i, 0 < p i) (hr : ∀ i, 0 < r i)
    (pm : ∑ i, p i = 1) (rm : ∑ i, r i = 1) :
    variation p r ≤ Real.sqrt (forwardKL p r/2) := by
  have h := finite_pinsker_squared p r hp hr pm rm
  have hpos : 0 ≤ forwardKL p r/2 :=
    div_nonneg (finite_forward_KL_nonnegative p r hp hr (pm.trans rm.symm)) (by norm_num)
  exact (Real.le_sqrt (variation_nonnegative p r) hpos).2 (by linarith only [h])

/-- Both inequalities in the fixed-key value transmission bound. -/
theorem moment_residual_KL_transmission (p r : ι → ℝ) (k : ι → X) (v : ι → V)
    (C : X →ₗ[ℝ] V) (c : V) (D : ℝ) (Dnonneg : 0 ≤ D)
    (hp : ∀ i, 0 < p i) (hr : ∀ i, 0 < r i)
    (pm : ∑ i, p i = 1) (rm : ∑ i, r i = 1) (moments : write p k = write r k)
    (diameter : ∀ i j, ‖(v i-c-C (k i))-(v j-c-C (k j))‖ ≤ D) :
    ‖write p v-write r v‖ ≤ D*variation p r ∧
    D*variation p r ≤ D*Real.sqrt (forwardKL p r/2) :=
  ⟨moment_residual_transmission p r k v C c D (pm.trans rm.symm) moments diameter,
   mul_le_mul_of_nonneg_left (finite_pinsker p r hp hr pm rm) Dnonneg⟩

end KAM.FiniteMomentWrite
