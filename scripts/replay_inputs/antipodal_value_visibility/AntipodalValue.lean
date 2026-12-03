import AntipodalFit
import Mathlib.Tactic.Abel
import Mathlib.Tactic.Module

namespace KAM.AntipodalValue

open KAM.AntipodalFit

noncomputable def xMass (p : Paired (Fin 2)) : ℝ := p.plus 0 + p.minus 0
noncomputable def yMass (p : Paired (Fin 2)) : ℝ := p.plus 1 + p.minus 1
noncomputable def xGap (p r : Paired (Fin 2)) : ℝ := xMass p - xMass r
noncomputable def productGap (p : Paired (Fin 2)) : ℝ :=
  p.plus 0*p.minus 0 - p.plus 1*p.minus 1

theorem unit_mass_blocks (p : Paired (Fin 2)) (hp : mass p = 1) :
    xMass p + yMass p = 1 := by
  simpa only [mass,Fin.sum_univ_two,xMass,yMass] using hp

theorem product_gap_identity (p : Paired (Fin 2)) (hp : mass p = 1) :
    2*productGap p = xMass p - blockX (signed p 0) (signed p 1) := by
  have hy : yMass p = 1-xMass p := by linarith only [unit_mass_blocks p hp]
  have xx : 4*(p.plus 0*p.minus 0) = (xMass p)^2-(signed p 0)^2 := by
    unfold xMass signed
    ring
  have yy : 4*(p.plus 1*p.minus 1) = (yMass p)^2-(signed p 1)^2 := by
    unfold yMass signed
    ring
  rw [hy] at yy
  unfold productGap blockX
  nlinarith only [xx,yy]

theorem matched_equal_product_gap (p r : Paired (Fin 2)) (hp : mass p = 1)
    (hr : mass r = 1) (matchX : signed p 0 = signed r 0) (matchY : signed p 1 = signed r 1)
    (equal : r.plus 0*r.minus 0 = r.plus 1*r.minus 1) :
    xGap p r = 2*productGap p := by
  have p_eq := product_gap_identity p hp
  have r_eq := product_gap_identity r hr
  rw [←matchX,←matchY, productGap,equal,sub_self,mul_zero] at r_eq
  unfold xGap
  linarith only [p_eq,r_eq]

theorem matched_probability_residual (p r : Paired (Fin 2)) (hp : mass p = 1)
    (hr : mass r = 1) (matchX : signed p 0 = signed r 0) (matchY : signed p 1 = signed r 1) :
    p.plus 0-r.plus 0 = xGap p r/2 ∧
    p.minus 0-r.minus 0 = xGap p r/2 ∧
    p.plus 1-r.plus 1 = -xGap p r/2 ∧
    p.minus 1-r.minus 1 = -xGap p r/2 := by
  have fitsP := unit_mass_blocks p hp
  have fitsR := unit_mass_blocks r hr
  unfold xGap xMass
  unfold signed at matchX matchY
  unfold xMass yMass at fitsP fitsR
  refine ⟨?_,?_,?_,?_⟩ <;> linarith only [fitsP,fitsR,matchX,matchY]

structure Payload (V : Type*) where
  xPlus : V
  xMinus : V
  yPlus : V
  yMinus : V

variable {V : Type*} [AddCommGroup V] [Module ℝ V]

noncomputable def read (p : Paired (Fin 2)) (payload : Payload V) : V :=
  p.plus 0 • payload.xPlus + p.minus 0 • payload.xMinus +
  p.plus 1 • payload.yPlus + p.minus 1 • payload.yMinus

def valueContrast (payload : Payload V) : V :=
  payload.xPlus + payload.xMinus - payload.yPlus - payload.yMinus

theorem matched_read_difference (p r : Paired (Fin 2)) (hp : mass p = 1)
    (hr : mass r = 1) (matchX : signed p 0 = signed r 0) (matchY : signed p 1 = signed r 1)
    (v : Payload V) :
    read p v - read r v = (xGap p r/2) • valueContrast v := by
  obtain ⟨a,b,c,d⟩ := matched_probability_residual p r hp hr matchX matchY
  calc
    _ = (p.plus 0-r.plus 0) • v.xPlus + (p.minus 0-r.minus 0) • v.xMinus +
        (p.plus 1-r.plus 1) • v.yPlus + (p.minus 1-r.minus 1) • v.yMinus := by
      unfold read
      module
    _ = _ := by
      rw [a,b,c,d]
      unfold valueContrast
      module

theorem scalar_read_invisible_iff (p r : Paired (Fin 2)) (hp : mass p = 1)
    (hr : mass r = 1) (matchX : signed p 0 = signed r 0) (matchY : signed p 1 = signed r 1)
    (v : Payload ℝ) :
    read p v = read r v ↔ xGap p r = 0 ∨ v.xPlus+v.xMinus = v.yPlus+v.yMinus := by
  have h := matched_read_difference p r hp hr matchX matchY v
  rw [smul_eq_mul] at h
  rw [←sub_eq_zero,h,mul_eq_zero]
  unfold valueContrast
  constructor
  · rintro (a|b)
    · exact Or.inl (by linarith only [a])
    · exact Or.inr (by linarith only [b])
  · rintro (a|b)
    · exact Or.inl (by linarith only [a])
    · exact Or.inr (by linarith only [b])

def affinePayload (bias x y : V) : Payload V :=
  ⟨bias+x,bias-x,bias+y,bias-y⟩

theorem affine_coordinate_values_hide (p r : Paired (Fin 2)) (hp : mass p = 1)
    (hr : mass r = 1) (matchX : signed p 0 = signed r 0) (matchY : signed p 1 = signed r 1)
    (bias x y : V) :
    read p (affinePayload bias x y) = read r (affinePayload bias x y) := by
  have h : valueContrast (affinePayload bias x y) = 0 := by
    unfold valueContrast affinePayload
    dsimp only
    abel
  apply sub_eq_zero.mp
  rw [matched_read_difference p r hp hr matchX matchY, h, smul_zero]

theorem key_coordinates_read_moments (p : Paired (Fin 2)) :
    read p (affinePayload (0 : ℝ × ℝ) (1,0) (0,1)) = (signed p 0,signed p 1) := by
  ext <;> simp [read,affinePayload,signed,smul_eq_mul] <;> ring

def indicatorX : Payload ℝ := ⟨1,1,0,0⟩
def indicatorY : Payload ℝ := ⟨0,0,1,1⟩
def signedOppositeX : Payload ℝ := ⟨-1,-1,0,0⟩

theorem axis_value_reads (p r : Paired (Fin 2)) (hp : mass p = 1) (hr : mass r = 1) :
    read p indicatorX - read r indicatorX = xGap p r ∧
    read p indicatorY - read r indicatorY = -xGap p r ∧
    read p signedOppositeX - read r signedOppositeX = -xGap p r := by
  have hp := unit_mass_blocks p hp
  have hr := unit_mass_blocks r hr
  unfold xMass yMass at hp hr
  refine ⟨?_,?_,?_⟩
  · simp [read,indicatorX,smul_eq_mul,xGap,xMass]
  · simp [read,indicatorY,smul_eq_mul,xGap,xMass]
    linarith only [hp,hr]
  · simp [read,signedOppositeX,smul_eq_mul,xGap,xMass]
    ring

theorem matched_total_variation (p r : Paired (Fin 2)) (hp : mass p = 1)
    (hr : mass r = 1) (matchX : signed p 0 = signed r 0) (matchY : signed p 1 = signed r 1) :
    (|p.plus 0-r.plus 0|+|p.minus 0-r.minus 0|+|p.plus 1-r.plus 1|+|p.minus 1-r.minus 1|)/2 =
      |xGap p r| := by
  obtain ⟨a,b,c,d⟩ := matched_probability_residual p r hp hr matchX matchY
  rw [a,b,c,d,show -xGap p r/2 = -(xGap p r/2) by ring,abs_neg,abs_div]
  norm_num
  ring

theorem bounded_value_read_sharp (p r : Paired (Fin 2)) (hp : mass p = 1)
    (hr : mass r = 1) (matchX : signed p 0 = signed r 0) (matchY : signed p 1 = signed r 1)
    (v : Payload ℝ) (xP : v.xPlus ∈ Set.Icc 0 1) (xM : v.xMinus ∈ Set.Icc 0 1)
    (yP : v.yPlus ∈ Set.Icc 0 1) (yM : v.yMinus ∈ Set.Icc 0 1) :
    |read p v - read r v| ≤ |read p indicatorX - read r indicatorX| := by
  have h : |valueContrast v| ≤ 2 := by
    unfold valueContrast
    exact abs_le.mpr ⟨by linarith [xP.1,xM.1,yP.2,yM.2],by linarith [xP.2,xM.2,yP.1,yM.1]⟩
  rw [matched_read_difference p r hp hr matchX matchY, (axis_value_reads p r hp hr).1,
    smul_eq_mul,abs_mul,abs_div]
  norm_num
  have hh := mul_nonneg (abs_nonneg (xGap p r)) (sub_nonneg.mpr h)
  nlinarith only [hh]

theorem fit_two_probability_gap_visible_with_fixed_payload (p : Paired (Fin 2))
    (hp : Positive p) (hm : mass p = 1) :
    let r := fitTwo (signed p 0) (signed p 1)
    xGap p r = 2*productGap p ∧
    read p (affinePayload (0 : ℝ × ℝ) (1,0) (0,1)) =
      read r (affinePayload (0 : ℝ × ℝ) (1,0) (0,1)) ∧
    read p indicatorX - read r indicatorX = 2*productGap p ∧
    (0 < forwardKL p r ↔ read p indicatorX ≠ read r indicatorX) := by
  dsimp only
  let r := fitTwo (signed p 0) (signed p 1)
  have hr := fit_two_mass (signed p 0) (signed p 1)
  have ⟨h0,h1⟩ := fit_two_moments (signed p 0) (signed p 1)
  have he := matched_equal_product_gap p r hm hr h0.symm h1.symm
    (fit_two_pair_product (signed p 0) (signed p 1) 1).symm
  have hv := (axis_value_reads p r hm hr).1.trans he
  have hpos := fit_two_positive _ _ (normalized_target_feasible_two p hp hm)
  have nn := (forward_KL_nonneg_and_eq_iff hp hpos (hm.trans hr.symm)).1
  refine ⟨he, affine_coordinate_values_hide p r hm hr h0.symm h1.symm 0 (1,0) (0,1),hv,?_⟩
  have hz : forwardKL p r = 0 ↔ p.plus 0*p.minus 0 = p.plus 1*p.minus 1 :=
    fit_two_zero_deficit_iff p hp hm
  have hrefl : forwardKL p r = 0 ↔ read p indicatorX = read r indicatorX := by
    constructor
    · intro hz0
      apply sub_eq_zero.mp
      rw [hv, productGap, hz.mp hz0,sub_self,mul_zero]
    · intro h
      have hsub := sub_eq_zero.mpr h
      rw [hv,productGap] at hsub
      exact hz.mpr (by linarith only [hsub])
  constructor
  · intro h bad
    exact h.ne' (hrefl.mpr bad)
  · intro h
    exact lt_of_le_of_ne nn (Ne.symm (fun bad => h (hrefl.mp bad)))

end KAM.AntipodalValue
