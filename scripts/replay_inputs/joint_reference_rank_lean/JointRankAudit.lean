import JointReferenceRank
import Mathlib.Data.Finset.Prod

namespace KAM.JointRankAudit

open KAM.JointReferenceRank
open scoped BigOperators
open Finset

variable {I : Type*} [Fintype I] [DecidableEq I]

def numOff (I : Type*) [Fintype I] : ℕ :=
  Fintype.card I * (Fintype.card I - 1)

noncomputable def sharpSquared (I : Type*) [Fintype I] (L : ℝ) : ℝ :=
  Fintype.card I + (numOff I : ℝ) / L

noncomputable def inverseWeights (L : ℝ) (i j : I) : ℝ :=
  if i=j then 1 else L⁻¹

theorem exact_off_count : (univ : Finset I).offDiag.card = numOff I := by
  rw [offDiag_card]
  simp [numOff, Nat.mul_sub_left_distrib]

theorem offSum_eq_offDiag (W : I → I → ℝ) :
    offSum W = ∑ p ∈ (univ : Finset I).offDiag, W p.1 p.2 := by
  unfold offSum
  have eq : ∀ p : I × I, off W p = if p.1 ≠ p.2 then W p.1 p.2 else 0 := by
    intro p
    by_cases h : p.1 = p.2 <;> simp [off,h]
  simp_rw [eq]
  rw [← Finset.sum_filter]
  apply sum_congr
  · ext p
    simp [mem_offDiag]
  · intros
    rfl

theorem offSq_eq_offDiag (W : I → I → ℝ) :
    offSq W = ∑ p ∈ (univ : Finset I).offDiag, (W p.1 p.2)^2 := by
  unfold offSq
  have eq : ∀ p : I × I, (off W p)^2 = if p.1 ≠ p.2 then (W p.1 p.2)^2 else 0 := by
    intro p
    by_cases h : p.1 = p.2 <;> simp [off,h]
  simp_rw [eq]
  rw [← Finset.sum_filter]
  apply sum_congr
  · ext p
    simp [mem_offDiag]
  · intros
    rfl

theorem off_sum_sharp_card_bound (W : I → I → ℝ) :
    (offSum W)^2 ≤ (numOff I : ℝ) * offSq W := by
  have h := Finset.sum_mul_sq_le_sq_mul_sq (univ : Finset I).offDiag (fun _ => (1 : ℝ))
    (fun p => W p.1 p.2)
  rw [offSum_eq_offDiag,offSq_eq_offDiag,← exact_off_count]
  simpa only [one_mul,one_pow,sum_const,nsmul_eq_mul,mul_one] using h

theorem rank_bound_from_trace (W : I → I → ℝ) (r L : ℝ) (hr : 0 < r) (hL : 1 < L)
    (hTrace : (diagSum W)^2 ≤ r * (diagSq W + offSq W)) :
    (margin W)^2 ≤ (r + (numOff I : ℝ)/(L-1)) * energy L W := by
  let l := L-1
  let m := (numOff I : ℝ)
  let a := Real.sqrt (offSq W)
  let b := Real.sqrt m
  let d := |diagSum W|
  have hl : 0 < l := sub_pos.mpr hL
  have hm : 0 ≤ m := Nat.cast_nonneg _
  have ha : a^2 = offSq W := Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)
  have hb : b^2 = m := Real.sq_sqrt hm
  have hd : d^2 = (diagSum W)^2 := sq_abs _
  have hOff : |offSum W| ≤ b*a := by
    apply le_of_sq_le_sq _ (mul_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _))
    rw [sq_abs,mul_pow,hb,ha]
    exact off_sum_sharp_card_bound W
  have hAbs : (margin W)^2 ≤ (d+b*a)^2 := by
    rw [← sq_abs (margin W)]
    apply pow_le_pow_left₀ (abs_nonneg _)
    exact (abs_add_le _ _).trans (add_le_add_left hOff d)
  have hPair : (d+b*a)^2 ≤ (r+m/l)*(d^2/r+l*a^2) := by
    rw [← hb]
    have hEq : (r+b^2/l)*(d^2/r+l*a^2)-(d+b*a)^2 = (b*d-r*l*a)^2/(r*l) := by
      field_simp [hr.ne',hl.ne']
      ring
    exact sub_nonneg.mp (hEq ▸ div_nonneg (sq_nonneg _) (mul_pos hr hl).le)
  have hDiag : d^2/r ≤ diagSq W + offSq W := by
    rw [hd,div_le_iff₀ hr,mul_comm]
    exact hTrace
  have hTotal : d^2/r+l*a^2 ≤ energy L W := by
    rw [ha,energy]
    dsimp [l]
    linarith
  exact hAbs.trans (hPair.trans (mul_le_mul_of_nonneg_left hTotal (by positivity)))

theorem energy_nonnegative (L : ℝ) (hL : 0 ≤ L) (W : I → I → ℝ) :
    0 ≤ energy L W := by
  unfold energy diagSq offSq
  positivity

theorem two_ray_identity (L t b : ℝ) (hL : L ≠ 0) (W : I → I → ℝ) :
    energy L (fun i j => t * inverseWeights L i j - b * W i j) =
      t^2 * sharpSquared I L - 2*t*b*margin W + b^2 * energy L W := by
  unfold energy margin sharpSquared diagSq diagSum
  rw [offSq_eq_offDiag, offSq_eq_offDiag, offSum_eq_offDiag]
  have hDiag (i : I) : inverseWeights L i i = 1 := by simp [inverseWeights]
  simp only [hDiag,mul_one]
  have diagTerm :
      (∑ i, (t - b * W i i)^2) =
        (Fintype.card I : ℝ) * t^2 - (2*t*b) * (∑ i, W i i) +
          b^2 * ∑ i, (W i i)^2 := by
    calc
      _ = ∑ i, (t^2 - (2*t*b)*W i i + b^2*(W i i)^2) := by
        apply sum_congr rfl
        intro i _
        ring
      _ = _ := by simp only [sum_add_distrib,sum_sub_distrib,sum_const,Finset.card_univ,nsmul_eq_mul,← mul_sum]
  have offTerm :
      L * (∑ p ∈ (univ : Finset I).offDiag,
              (t * inverseWeights L p.1 p.2 - b * W p.1 p.2)^2) =
        t^2 * ((numOff I : ℝ)/L) -
        (2*t*b) * (∑ p ∈ (univ : Finset I).offDiag, W p.1 p.2) +
        b^2 * (L * ∑ p ∈ (univ : Finset I).offDiag, (W p.1 p.2)^2) := by
    rw [mul_sum]
    calc
      _ = ∑ p ∈ (univ : Finset I).offDiag,
          (t^2/L - (2*t*b)*W p.1 p.2 + (b^2*L)*(W p.1 p.2)^2) := by
        apply sum_congr rfl
        intro p hp
        simp only [inverseWeights, if_neg (mem_offDiag.mp hp).2.2]
        field_simp
        ring
      _ = _ := by
        rw [sum_add_distrib,sum_sub_distrib,sum_const,nsmul_eq_mul,exact_off_count,← mul_sum,← mul_sum]
        ring
  rw [diagTerm,offTerm]
  ring

theorem sharp_unrestricted_upper (L : ℝ) (hL : 0 < L) (hI : 0 < Fintype.card I)
    (W : I → I → ℝ) :
    (margin W)^2 ≤ sharpSquared I L * energy L W := by
  let S := sharpSquared I L
  have p : 0 < S := by
    unfold S sharpSquared
    exact add_pos_of_pos_of_nonneg (by exact_mod_cast hI) (div_nonneg (Nat.cast_nonneg _) hL.le)
  have h := energy_nonnegative L hL.le (fun i j =>
    (margin W/S) * inverseWeights L i j - 1 * W i j)
  rw [two_ray_identity _ _ _ hL.ne' W] at h
  change 0 ≤ (margin W/S)^2 * S - 2*(margin W/S)*1*margin W + 1^2 * energy L W at h
  have q : (margin W/S)^2 * S - 2*(margin W/S)*1*margin W + 1^2 * energy L W =
        (S*energy L W - (margin W)^2)/S := by
    field_simp
    ring
  rw [q, le_div_iff₀ p, zero_mul, sub_nonneg] at h
  exact h

theorem inverse_weights_margin (L : ℝ) (t : ℝ) :
    margin (fun i j : I => t * inverseWeights L i j) = t * sharpSquared I L := by
  unfold margin diagSum
  rw [offSum_eq_offDiag]
  have hd : (∑ i : I, t * inverseWeights L i i) = (Fintype.card I : ℝ)*t := by
    simp [inverseWeights,nsmul_eq_mul]
  have ho : (∑ p ∈ (univ : Finset I).offDiag, t * inverseWeights L p.1 p.2) =
      (numOff I : ℝ)*(t*L⁻¹) := by
    rw [← exact_off_count, ← nsmul_eq_mul, ← sum_const]
    apply sum_congr rfl
    intro p hp
    simp [inverseWeights,(mem_offDiag.mp hp).2.2]
  rw [hd,ho]
  unfold sharpSquared
  rw [div_eq_mul_inv]
  ring

theorem sharp_unrestricted_attains (L : ℝ) (hL : 0 < L) (hI : 0 < Fintype.card I) :
    ∃ W : I → I → ℝ, energy L W = 1 ∧ margin W = Real.sqrt (sharpSquared I L) := by
  let S := sharpSquared I L
  have p : 0 < S := by
    unfold S sharpSquared
    exact add_pos_of_pos_of_nonneg (by exact_mod_cast hI) (div_nonneg (Nat.cast_nonneg _) hL.le)
  have hs := Real.sq_sqrt p.le
  have h0 : Real.sqrt S ≠ 0 := (Real.sqrt_pos.2 p).ne'
  refine ⟨fun i j => (Real.sqrt S)⁻¹ * inverseWeights L i j, ?_, ?_⟩
  · have h := two_ray_identity L (Real.sqrt S)⁻¹ 0 hL.ne' (fun i j : I => 0)
    have hh : energy L (fun i j : I => (Real.sqrt S)⁻¹ * inverseWeights L i j) =
        (Real.sqrt S)⁻¹ ^ 2 * S := by
      simpa [S] using h
    rw [hh,inv_pow,hs,inv_mul_cancel₀ p.ne']
  · rw [inverse_weights_margin]
    change (Real.sqrt S)⁻¹ * S = Real.sqrt S
    calc
      _ = (Real.sqrt S)⁻¹ * (Real.sqrt S)^2 := congrArg (fun x => (Real.sqrt S)⁻¹ * x) hs.symm
      _ = _ := by
        field_simp

theorem rank_bound_from_tail (L gap : ℝ) (hL : 0 < L) (W : I → I → ℝ)
    (hEnergy : 0 < energy L W)
    (tail : ∀ t : ℝ, gap ≤ energy L (fun i j => inverseWeights L i j - t * W i j)) :
    (margin W)^2 ≤ (sharpSquared I L-gap) * energy L W := by
  let E := energy L W
  let m := margin W
  let S := sharpSquared I L
  have hh := tail (m/E)
  have hi := two_ray_identity L 1 (m/E) hL.ne' W
  simp only [mul_one,one_mul,one_pow] at hi
  rw [hi] at hh
  change gap ≤ S - 2 * (m/E)*m + (m/E)^2*E at hh
  have hE : E ≠ 0 := hEnergy.ne'
  have hk : S - 2*(m/E)*m + (m/E)^2*E = (S*E - m^2)/E := by
    field_simp [hE]
    ring
  rw [hk,le_div_iff₀ hEnergy] at hh
  change m^2 ≤ (S-gap)*E
  linarith

section FactoredRank

open Matrix
open scoped Matrix

variable {K : Type*} [Fintype K] [DecidableEq K]

noncomputable def frobSq {H J : Type*} [Fintype H] [Fintype J] (W : Matrix H J ℝ) : ℝ :=
  ∑ i, ∑ j, (W i j)^2

theorem frobSq_trace {H J : Type*} [Fintype H] [Fintype J] (W : Matrix H J ℝ) :
    frobSq W = trace (Wᵀ * W) := by
  unfold frobSq trace
  simp only [diag_apply,mul_apply,transpose_apply,← pow_two]
  exact Finset.sum_comm

theorem factored_rank_trace (U : Matrix I K ℝ) (R : Matrix K I ℝ)
    (hu : Uᵀ * U = 1) :
    (diagSum (U*R))^2 ≤ (Fintype.card K : ℝ) *
      (diagSq (U*R) + offSq (U*R)) := by
  have hU : frobSq U = (Fintype.card K : ℝ) := by
    rw [frobSq_trace,hu]
    simp
  have hR : frobSq (U*R) = frobSq R := by
    rw [frobSq_trace,frobSq_trace,transpose_mul]
    have alg : (Rᵀ * Uᵀ) * (U * R) = Rᵀ * ((Uᵀ * U) * R) := by
      simp only [Matrix.mul_assoc]
    rw [alg,hu,Matrix.one_mul]
  have h := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (I × K))
    (fun s => U s.1 s.2) (fun s => R s.2 s.1)
  have hswap : (∑ i, ∑ k, (R k i)^2) = frobSq R := by
    exact Finset.sum_comm
  unfold diagSum
  simp only [Matrix.mul_apply,Fintype.sum_prod_type] at *
  rw [hswap] at h
  change _ ≤ frobSq U * frobSq R at h
  rw [squared_grid_eq]
  rw [← hR, hU] at h
  exact h

theorem orthonormally_factored_rank_bound (U : Matrix I K ℝ) (R : Matrix K I ℝ)
    (hu : Uᵀ * U = 1) (hk : 0 < Fintype.card K) (L : ℝ) (hL : 1 < L) :
    (margin (U*R))^2 ≤ ((Fintype.card K : ℝ) + (numOff I : ℝ)/(L-1)) * energy L (U*R) :=
  rank_bound_from_trace (U*R) _ L (by exact_mod_cast hk) hL (factored_rank_trace U R hu)

end FactoredRank

end KAM.JointRankAudit
