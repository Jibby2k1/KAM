import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

namespace KAM.FiniteMomentWrite

noncomputable def klTerm (a b : ℝ) : ℝ := a*(Real.log a-Real.log b)

noncomputable def binaryKL (a b : ℝ) : ℝ :=
  klTerm a b + klTerm (1-a) (1-b)

private noncomputable def binaryGap (b a : ℝ) : ℝ := binaryKL a b-2*(a-b)^2

noncomputable def binaryGapSlope (b a : ℝ) : ℝ :=
  (Real.log a-Real.log b)-(Real.log (1-a)-Real.log (1-b))-4*(a-b)

private theorem slope_derivative (b a : ℝ) (ha : a ∈ Set.Ioo (0:ℝ) 1) :
    HasDerivAt (binaryGapSlope b) (1/a+1/(1-a)-4) a := by
  have right : 0 < 1-a := sub_pos.mpr ha.2
  have hA := (Real.hasDerivAt_log ha.1.ne').sub_const (Real.log b)
  have hNot : HasDerivAt (fun t : ℝ => 1-t) (-1) a := (hasDerivAt_id a).const_sub 1
  have hB := (hNot.log right.ne').sub_const (Real.log (1-b))
  have hC := HasDerivAt.const_mul 4 ((hasDerivAt_id a).sub_const b)
  convert (hA.fun_sub hB).fun_sub hC using 1
  simp only [sub_neg_eq_add, mul_one,one_div,neg_div]

/-- The derivative of the slope of binary KL minus its candidate quadratic lower bound. -/
theorem binary_gap_slope_derivative (b a : ℝ) (ha : a ∈ Set.Ioo (0:ℝ) 1) :
    HasDerivAt (binaryGapSlope b) ((2*a-1)^2/(a*(1-a))) a := by
  convert slope_derivative b a ha using 1
  have h : 1-a ≠ 0 := (sub_pos.mpr ha.2).ne'
  field_simp [ha.1.ne',h]
  ring

private theorem gap_derivative (b a : ℝ) (ha : a ∈ Set.Ioo (0:ℝ) 1) :
    HasDerivAt (binaryGap b) (binaryGapSlope b a) a := by
  have positiveRight : 0 < 1-a := sub_pos.mpr ha.2
  have hA := (hasDerivAt_id a).mul ((Real.hasDerivAt_log ha.1.ne').sub_const (Real.log b))
  have comp : HasDerivAt (fun t : ℝ => 1-t) (-1) a := (hasDerivAt_id a).const_sub 1
  have hB := comp.mul ((comp.log positiveRight.ne').sub_const (Real.log (1-b)))
  have hC := HasDerivAt.const_mul 2 (((hasDerivAt_id a).sub_const b).pow 2)
  convert (hA.fun_add hB).fun_sub hC using 1
  simp only [binaryGapSlope,id_eq,Nat.reduceSub,Nat.cast_ofNat,pow_one,mul_one,one_mul,neg_div]
  field_simp [ha.1.ne',positiveRight.ne']
  ring

private theorem binary_slope_monotone (b : ℝ) : MonotoneOn (binaryGapSlope b) (Set.Ioo (0:ℝ) 1) := by
  apply monotoneOn_of_hasDerivWithinAt_nonneg (convex_Ioo (0:ℝ) 1)
    (f' := fun a => (2*a-1)^2/(a*(1-a)))
  · intro a ha
    exact (binary_gap_slope_derivative b a ha).continuousAt.continuousWithinAt
  · intro a ha
    rw [isOpen_Ioo.interior_eq] at ha
    exact (binary_gap_slope_derivative b a ha).hasDerivWithinAt
  · intro a ha
    rw [isOpen_Ioo.interior_eq] at ha
    exact div_nonneg (sq_nonneg _) (mul_nonneg ha.1.le (sub_nonneg.mpr ha.2.le))

private theorem binary_gap_secant (b x y : ℝ) (hx : x ∈ Set.Ioo (0:ℝ) 1)
    (hy : y ∈ Set.Ioo (0:ℝ) 1) (hxy : x < y) :
    ∃ c ∈ Set.Ioo x y, binaryGapSlope b c = (binaryGap b y-binaryGap b x)/(y-x) := by
  have h (z : ℝ) (hz : z ∈ Set.Icc x y) : z ∈ Set.Ioo (0:ℝ) 1 :=
    ⟨hx.1.trans_le hz.1,hz.2.trans_lt hy.2⟩
  apply exists_hasDerivAt_eq_slope _ _ hxy
  · intro z hz
    exact (gap_derivative b z (h z hz)).continuousAt.continuousWithinAt
  · intro z hz
    exact gap_derivative b z (h z ⟨hz.1.le,hz.2.le⟩)

theorem binary_pinsker (a b : ℝ) (ha : a ∈ Set.Ioo (0:ℝ) 1) (hb : b ∈ Set.Ioo (0:ℝ) 1) :
    2*(a-b)^2 ≤ binaryKL a b := by
  have b0 : binaryGap b b = 0 := by simp [binaryGap,binaryKL,klTerm]
  have bs : binaryGapSlope b b = 0 := by simp [binaryGapSlope]
  have mono := binary_slope_monotone b
  apply sub_nonneg.mp
  change 0 ≤ binaryGap b a
  rcases lt_trichotomy a b with hab | rfl | hba
  · obtain ⟨c,hc,e⟩ := binary_gap_secant b a b ha hb hab
    have ic : c ∈ Set.Ioo (0:ℝ) 1 := ⟨ha.1.trans hc.1,hc.2.trans hb.2⟩
    have s : binaryGapSlope b c ≤ 0 := (mono ic hb hc.2.le).trans_eq bs
    rw [e] at s
    have h := mul_nonpos_of_nonpos_of_nonneg s (sub_nonneg.mpr hab.le)
    rw [div_mul_cancel₀ _ (sub_ne_zero.mpr hab.ne'), b0] at h
    linarith only [h]
  · rw [b0]
  · obtain ⟨c,hc,e⟩ := binary_gap_secant b b a hb ha hba
    have ic : c ∈ Set.Ioo (0:ℝ) 1 := ⟨hb.1.trans hc.1,hc.2.trans ha.2⟩
    have s : 0 ≤ binaryGapSlope b c := bs.symm.trans_le (mono hb ic hc.1.le)
    rw [e] at s
    have h := mul_nonneg s (sub_nonneg.mpr hba.le)
    rwa [div_mul_cancel₀ _ (sub_ne_zero.mpr hba.ne'), b0,sub_zero] at h

end KAM.FiniteMomentWrite
