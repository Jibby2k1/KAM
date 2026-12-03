import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace KAM.RobustTilt

open scoped BigOperators

private theorem secant (a b x : ℝ) (ha : a ≤ 1) (hb : 1 ≤ b)
    (hlo : a ≤ x) (hhi : x ≤ b) :
    (b-a) * |x-1| ≤ (b-x)*(1-a) + (x-a)*(b-1) := by
  by_cases h : x ≤ 1
  · rw [abs_of_nonpos (sub_nonpos.mpr h)]
    nlinarith only [mul_nonneg (sub_nonneg.mpr hb) (sub_nonneg.mpr hlo)]
  · rw [abs_of_nonneg (sub_nonneg.mpr (le_of_lt (lt_of_not_ge h)))]
    nlinarith only [mul_nonneg (sub_nonneg.mpr ha) (sub_nonneg.mpr hhi)]

private theorem endpoint_inequality (a b rho : ℝ) (ha : a ≤ 1) (hb : 1 ≤ b)
    (hr : 1 ≤ rho) (hspread : b ≤ rho^2*a) :
    (rho+1)*(1-a)*(b-1) ≤ (rho-1)*(b-a) := by
  by_cases h : 0 ≤ (rho+1)*a-2
  · have c := mul_nonneg h (sub_nonneg.mpr hb)
    have d := mul_nonneg (sub_nonneg.mpr hr) (sub_nonneg.mpr ha)
    linarith only [show (rho-1)*(b-a) - (rho+1)*(1-a)*(b-1) =
        ((rho+1)*a-2)*(b-1) + (rho-1)*(1-a) by ring, c,d]
  · have c := mul_nonneg (sub_nonneg.mpr hspread) (neg_nonneg.mpr (le_of_lt (lt_of_not_ge h)))
    have d := mul_nonneg (by linarith : 0 ≤ rho+1) (sq_nonneg (rho*a-1))
    linarith only [show (rho-1)*(b-a) - (rho+1)*(1-a)*(b-1) =
        (rho^2*a-b)*(-((rho+1)*a-2)) + (rho+1)*(rho*a-1)^2 by ring, c,d]

/-- A ratio with mean one and range ratio at most rho squared has sharp absolute deviation. -/
theorem sharp_ratio_deviation {ι : Type*} [Fintype ι] (p x : ι → ℝ)
    (a b rho : ℝ) (hp : ∀ i, 0 ≤ p i) (hs : ∑ i, p i = 1)
    (hx : ∑ i, p i*x i = 1) (ha : a ≤ 1) (hb : 1 ≤ b)
    (hr : 1 ≤ rho) (hspread : b ≤ rho^2*a)
    (hlo : ∀ i, a ≤ x i) (hhi : ∀ i, x i ≤ b) :
    (∑ i, p i * |x i-1|) ≤ 2*(rho-1)/(rho+1) := by
  have rp : 0 < rho+1 := by linarith
  have ba : a ≤ b := ha.trans hb
  by_cases eq : a = b
  · have fixed (i : ι) : x i = 1 := by linarith only [ha,hb,eq,hlo i,hhi i]
    simp only [fixed, sub_self, abs_zero, mul_zero, Finset.sum_const_zero]
    exact div_nonneg (by linarith) rp.le
  have positive : 0 < b-a := sub_pos.mpr (lt_of_le_of_ne ba eq)
  let S := ∑ i, p i * |x i-1|
  have upper : (b-a)*S ≤ 2*(1-a)*(b-1) := by
    have left : (∑ i, p i * (b-x i)) = b-1 := by
      simp_rw [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, hs, hx, one_mul]
    have right : (∑ i, p i * (x i-a)) = 1-a := by
      simp_rw [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, hs, hx, one_mul]
    calc
      (b-a)*S = ∑ i, p i * ((b-a) * |x i-1|) := by
        dsimp only [S]
        rw [Finset.mul_sum]
        apply Finset.sum_congr rfl
        intro i _
        ring
      _ ≤ ∑ i, p i * ((b-x i)*(1-a)+(x i-a)*(b-1)) :=
        Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (secant a b (x i) ha hb (hlo i) (hhi i)) (hp i)
      _ = 2*(1-a)*(b-1) := by
        simp_rw [mul_add, Finset.sum_add_distrib, ← mul_assoc, ← Finset.sum_mul, left, right]
        ring
  have endp := endpoint_inequality a b rho ha hb hr hspread
  have step := mul_le_mul_of_nonneg_left upper rp.le
  apply (le_div_iff₀ rp).mpr
  apply le_of_mul_le_mul_left _ positive
  calc
    (b-a)*(S*(rho+1)) = (rho+1)*((b-a)*S) := by ring
    _ ≤ (rho+1)*(2*(1-a)*(b-1)) := step
    _ = 2*((rho+1)*(1-a)*(b-1)) := by ring
    _ ≤ 2*((rho-1)*(b-a)) := by linarith only [endp]
    _ = (b-a)*(2*(rho-1)) := by ring

theorem sharp_ratio_pairwise {ι : Type*} [Fintype ι] [Nonempty ι] (p x : ι → ℝ)
    (rho : ℝ) (hp : ∀ i, 0 ≤ p i) (hs : ∑ i, p i = 1)
    (hx : ∑ i, p i*x i = 1) (hr : 1 ≤ rho)
    (hspread : ∀ i j, x i ≤ rho^2*x j) :
    (∑ i, p i * |x i-1|) ≤ 2*(rho-1)/(rho+1) := by
  classical
  obtain ⟨i,_,lo⟩ := Finset.exists_min_image Finset.univ x Finset.univ_nonempty
  obtain ⟨j,_,hi⟩ := Finset.exists_max_image Finset.univ x Finset.univ_nonempty
  have ha : x i ≤ 1 := by
    calc
      x i = ∑ k, p k*x i := by rw [← Finset.sum_mul,hs,one_mul]
      _ ≤ _ := Finset.sum_le_sum fun k hk => mul_le_mul_of_nonneg_left (lo k hk) (hp k)
      _ = 1 := hx
  have hb : 1 ≤ x j := by
    calc
      1 = ∑ k, p k*x k := hx.symm
      _ ≤ ∑ k, p k*x j :=
        Finset.sum_le_sum fun k hk => mul_le_mul_of_nonneg_left (hi k hk) (hp k)
      _ = x j := by rw [← Finset.sum_mul,hs,one_mul]
  exact sharp_ratio_deviation p x (x i) (x j) rho hp hs hx ha hb hr (hspread j i)
    (fun k => lo k (Finset.mem_univ _)) (fun k => hi k (Finset.mem_univ _))

noncomputable def tilted {ι : Type*} [Fintype ι] (p d : ι → ℝ) (i : ι) : ℝ :=
  p i * Real.exp (d i) / ∑ j, p j * Real.exp (d j)

/-- A tilt whose score oscillation is at most omega changes probabilities in L1
by at most 2(exp(omega/2)-1)/(exp(omega/2)+1). -/
theorem sharp_tilt_oscillation {ι : Type*} [Fintype ι] [Nonempty ι] (p d : ι → ℝ)
    (omega : ℝ) (ho : 0 ≤ omega) (hp : ∀ i, 0 ≤ p i) (hs : ∑ i, p i = 1)
    (hd : ∀ i j, d i-d j ≤ omega) :
    (∑ i, |tilted p d i - p i|) ≤
      2*(Real.exp (omega/2)-1)/(Real.exp (omega/2)+1) := by
  let z := ∑ j, p j * Real.exp (d j)
  have hz : 0 < z := by
    obtain ⟨j,hj,hjp⟩ : ∃ j ∈ Finset.univ, 0 < p j := by
      by_contra hn
      push_neg at hn
      have hzero : (∑ j, p j) = 0 := Finset.sum_eq_zero fun j hj =>
        le_antisymm (hn j hj) (hp j)
      linarith
    exact lt_of_lt_of_le (mul_pos hjp (Real.exp_pos _))
      (Finset.single_le_sum (fun k _ => mul_nonneg (hp k) (Real.exp_pos _).le) hj)
  let x := fun i => Real.exp (d i) / z
  let rho := Real.exp (omega/2)
  have hx : ∑ i, p i * x i = 1 := by
    dsimp [x]
    simp_rw [← mul_div_assoc, div_eq_mul_inv, ← Finset.sum_mul]
    exact mul_inv_cancel₀ hz.ne'
  have hρ : 1 ≤ rho := by
    change 1 ≤ Real.exp (omega/2)
    rw [← Real.exp_zero]
    exact Real.exp_le_exp.mpr (by linarith)
  have hspread (i j : ι) : x i ≤ rho^2*x j := by
    change Real.exp (d i) / z ≤ (Real.exp (omega/2))^2 * (Real.exp (d j) / z)
    rw [pow_two, ← Real.exp_add, show omega/2+omega/2=omega by ring,
      ← mul_div_assoc, ← Real.exp_add]
    exact div_le_div_of_nonneg_right (Real.exp_le_exp.mpr (by linarith only [hd i j])) hz.le
  calc
    _ = ∑ i, p i * |x i-1| := by
      apply Finset.sum_congr rfl
      intro i _
      change |p i*Real.exp (d i)/z-p i| = p i * |Real.exp (d i)/z-1|
      rw [mul_div_assoc,
        show p i*(Real.exp (d i)/z)-p i = p i*(Real.exp (d i)/z-1) by ring,
        abs_mul, abs_of_nonneg (hp i)]
    _ ≤ _ := sharp_ratio_pairwise p x rho hp hs hx hρ hspread

/-- Two ratios attain the bound with reference masses rho/(rho+1) and 1/(rho+1). -/
theorem sharp_two_ratio_attainment (rho : ℝ) (hr : 1 ≤ rho) :
    rho/(rho+1) * (1/rho) + 1/(rho+1)*rho = 1 ∧
      rho/(rho+1) * |1/rho-1| + 1/(rho+1) * |rho-1| = 2*(rho-1)/(rho+1) := by
  have hrho : 0 < rho := by linarith
  have hden : 0 < rho+1 := by linarith
  constructor
  · field_simp [hrho.ne', hden.ne']
    ring
  · have hinv : 1/rho ≤ 1 := (div_le_iff₀ hrho).mpr (by simpa only [one_mul] using hr)
    rw [abs_of_nonpos (sub_nonpos.mpr hinv), abs_of_nonneg (sub_nonneg.mpr hr)]
    field_simp [hrho.ne', hden.ne']
    ring

end KAM.RobustTilt

#print axioms KAM.RobustTilt.sharp_ratio_deviation
#print axioms KAM.RobustTilt.sharp_ratio_pairwise
#print axioms KAM.RobustTilt.sharp_tilt_oscillation
#print axioms KAM.RobustTilt.sharp_two_ratio_attainment
