import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp

noncomputable section
namespace Reliability

def mix (a p v : ℝ) := (1 - a) * p + a * v
def loss (a y v p : ℝ) :=
  (-y) * Real.log (mix a p v) + (y - 1) * Real.log (1 - mix a p v)
def risk (a q t p : ℝ) :=
  (1-q) * loss a (mix t q 0) 0 p + q * loss a (mix t q 1) 1 p
def breadth (p : ℝ) := p * (1 - p)
def factor (a q : ℝ) :=
  (1-a)^2 * a * breadth q / (breadth (mix a q 0) * breadth (mix a q 1))

theorem marginal (q t : ℝ) : (1-q)*mix t q 0 + q*mix t q 1 = q := by
  unfold mix
  ring

theorem reversal (q t : ℝ) : mix t q 1 - mix t q 0 = t := by
  unfold mix
  ring

theorem exposed (q t a v : ℝ) (ha : a < 1) :
    mix a (mix ((t-a)/(1-a)) q v) v = mix t q v := by
  have h := sub_pos.mpr ha
  unfold mix
  field_simp
  ring

theorem slope (a y v p : ℝ) (hl : 0 < mix a p v) (hh : mix a p v < 1) :
    HasDerivAt (loss a y v) ((1-a) * (mix a p v - y) / breadth (mix a p v)) p := by
  have hm : HasDerivAt (fun x => mix a x v) (1-a) p := by
    simpa [mix] using (((hasDerivAt_id' p).const_mul (1-a)).add_const (a*v))
  have h := ((hm.log hl.ne').const_mul (-y)).fun_add
    ((((hasDerivAt_const p (1 : ℝ)).sub hm).log (sub_pos.mpr hh).ne').const_mul (y-1))
  convert h using 1
  dsimp
  unfold breadth
  have hk := sub_pos.mpr hh
  field_simp
  ring

theorem delta (a q : ℝ) :
    breadth (mix a q 0) - breadth (mix a q 1) = a * (1-a) * (2*q-1) := by
  unfold breadth mix
  ring

theorem identity (a q t : ℝ) (h : 0 < breadth (mix a q 0)) (k : 0 < breadth (mix a q 1)) :
    (1-q)*((1-a)*(mix a q 0 - mix t q 0)/breadth (mix a q 0)) +
    q*((1-a)*(mix a q 1 - mix t q 1)/breadth (mix a q 1)) =
    factor a q * ((a-t)*(2*q-1)) := by
  have d0 : mix a q 0 - mix t q 0 = -(a-t)*q := by unfold mix; ring
  have d1 : mix a q 1 - mix t q 1 = (a-t)*(1-q) := by unfold mix; ring
  rw [d0, d1, factor, show breadth q = q*(1-q) from rfl]
  field_simp
  linear_combination (1-q) * q * (1-a) * (a-t) * delta a q

theorem hidden (a q t : ℝ) (ha : 0 < a) (hu : a < 1) (hq : 0 < q) (hv : q < 1) :
    0 < factor a q ∧ HasDerivAt (risk a q t) (factor a q * ((a-t)*(2*q-1))) q := by
  have hc := sub_pos.mpr hu
  have hd := sub_pos.mpr hv
  have p : 0 < mix a q 0 := by simpa [mix] using mul_pos hc hq
  have u : mix a q 1 < 1 := by unfold mix; nlinarith [mul_pos hc hd]
  have s : mix a q 0 < mix a q 1 := by simpa [mix] using ha
  have b0 : 0 < breadth (mix a q 0) := mul_pos p (sub_pos.mpr (s.trans u))
  have b1 : 0 < breadth (mix a q 1) := mul_pos (p.trans s) (sub_pos.mpr u)
  refine ⟨div_pos (mul_pos (mul_pos (pow_pos hc 2) ha) (mul_pos hq hd)) (mul_pos b0 b1), ?_⟩
  rw [← identity a q t b0 b1]
  exact ((slope a _ 0 q p (s.trans u)).const_mul (1-q)).fun_add
    ((slope a _ 1 q (p.trans s) u).const_mul q)

#print axioms marginal
#print axioms reversal
#print axioms exposed
#print axioms slope
#print axioms delta
#print axioms identity
#print axioms hidden
end Reliability
