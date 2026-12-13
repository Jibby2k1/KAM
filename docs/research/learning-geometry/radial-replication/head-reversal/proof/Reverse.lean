import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Normed.Operator.NormedSpace
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Exact odd/even costs of opposite interventions, plus conditional Taylor bounds. -/
namespace Reverse
noncomputable section

section Algebra
variable {E : Type*} [AddCommGroup E]
def cost (F : E → ℝ) (v : E) := F v - F 0
def directional (F : E → ℝ) (v : E) := (cost F v - cost F (-v))/2
def symmetric (F : E → ℝ) (v : E) := (cost F v + cost F (-v))/2
def gap (F : E → ℝ) (v w : E) := cost F v - cost F w
def oddGap (F : E → ℝ) (v w : E) := directional F v - directional F w
def evenGap (F : E → ℝ) (v w : E) := symmetric F v - symmetric F w

theorem parity (F : E → ℝ) (v : E) :
    directional F (-v) = -directional F v ∧ symmetric F (-v) = symmetric F v := by
  simp only [directional, symmetric, neg_neg]
  constructor <;> ring

theorem split (F : E → ℝ) (v : E) :
    cost F v = directional F v + symmetric F v ∧
    cost F (-v) = -directional F v + symmetric F v := by
  unfold directional symmetric
  constructor <;> ring

theorem gap_split (F : E → ℝ) (v w : E) :
    gap F v w = oddGap F v w + evenGap F v w ∧
    gap F (-v) (-w) = -oddGap F v w + evenGap F v w := by
  unfold gap oddGap evenGap
  rw [(split F v).1, (split F w).1, (split F v).2, (split F w).2]
  constructor <;> ring

theorem measured_gaps (F : E → ℝ) (v w : E) :
    oddGap F v w = (gap F v w - gap F (-v) (-w))/2 ∧
    evenGap F v w = (gap F v w + gap F (-v) (-w))/2 := by
  rw [(gap_split F v w).1, (gap_split F v w).2]
  constructor <;> ring

theorem reversal_iff (F : E → ℝ) (v w : E) :
    gap F v w * gap F (-v) (-w) < 0 ↔ |evenGap F v w| < |oddGap F v w| := by
  rw [(gap_split F v w).1, (gap_split F v w).2]
  set a := oddGap F v w
  set b := evenGap F v w
  constructor
  · intro h
    by_contra! neg
    nlinarith [pow_le_pow_left₀ (abs_nonneg _) neg 2, sq_abs a, sq_abs b]
  · intro h
    nlinarith [mul_pos (sub_pos.mpr h)
      (add_pos_of_pos_of_nonneg ((abs_nonneg _).trans_lt h) (abs_nonneg b)), sq_abs a, sq_abs b]

theorem both_costly (F : E → ℝ) (v : E) :
    0 < cost F v ∧ 0 < cost F (-v) ↔ |directional F v| < symmetric F v := by
  rw [(split F v).1, (split F v).2, abs_lt]
  constructor <;> intro h <;> constructor <;> linarith [h.1, h.2]

end Algebra

section Taylor
variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
variable (F : E → ℝ) (g : E →L[ℝ] ℝ) (H : E →L[ℝ] (E →L[ℝ] ℝ))

def residual (v : E) := cost F v - g v - H v v / 2

theorem errors (v : E) :
    directional F v - g v = (residual F g H v - residual F g H (-v))/2 ∧
    symmetric F v - H v v / 2 = (residual F g H v + residual F g H (-v))/2 := by
  simp only [directional, symmetric, residual, map_neg, ContinuousLinearMap.neg_apply]
  constructor <;> ring

/-- The same per-sign bound controls both parity components. -/
theorem component_bounds (v : E) {r : ℝ}
    (hp : |residual F g H v| ≤ r) (hn : |residual F g H (-v)| ≤ r) :
    |directional F v - g v| ≤ r ∧ |symmetric F v - H v v / 2| ≤ r := by
  rw [(errors F g H v).1, (errors F g H v).2, abs_le, abs_le]
  obtain ⟨a,b⟩ := abs_le.mp hp
  obtain ⟨c,d⟩ := abs_le.mp hn
  constructor <;> constructor <;> linarith

theorem gap_bounds (v w : E) {r s : ℝ}
    (vp : |residual F g H v| ≤ r) (vn : |residual F g H (-v)| ≤ r)
    (wp : |residual F g H w| ≤ s) (wn : |residual F g H (-w)| ≤ s) :
    |oddGap F v w - g (v-w)| ≤ r+s ∧
    |evenGap F v w - (H v v - H w w)/2| ≤ r+s := by
  have a := component_bounds F g H v vp vn
  have b := component_bounds F g H w wp wn
  rw [oddGap, evenGap, map_sub, abs_le, abs_le]
  constructor <;> constructor <;>
    linarith [(abs_le.mp a.1).1,(abs_le.mp a.1).2,(abs_le.mp a.2).1,(abs_le.mp a.2).2,
      (abs_le.mp b.1).1,(abs_le.mp b.1).2,(abs_le.mp b.2).1,(abs_le.mp b.2).2]

theorem matched_bound (v w : E) (eq : ‖w‖ = ‖v‖) {K : ℝ}
    (hv : ∀ u ∈ ({v, -v, w, -w} : Set E), |residual F g H u| ≤ K*‖u‖^3) :
    |oddGap F v w - g (v-w)| ≤ 2*K*‖v‖^3 ∧
    |evenGap F v w - (H v v - H w w)/2| ≤ 2*K*‖v‖^3 := by
  have h := gap_bounds F g H v w (hv v (by simp)) (r := K*‖v‖^3) (s := K*‖v‖^3)
    (by simpa only [norm_neg] using hv (-v) (by simp))
    (by simpa only [eq] using hv w (by simp))
    (by simpa only [norm_neg,eq] using hv (-w) (by simp))
  rw [show 2*K*‖v‖^3 = K*‖v‖^3 + K*‖v‖^3 by ring]
  exact h
/-- An odd higher-order term drops out of the even component. -/
theorem even_fourth (v : E) (C : E → ℝ) (odd : C (-v) = - C v) {K : ℝ}
    (hp : |residual F g H v - C v| ≤ K*‖v‖^4)
    (hn : |residual F g H (-v) - C (-v)| ≤ K*‖-v‖^4) :
    |symmetric F v - H v v / 2| ≤ K*‖v‖^4 := by
  rw [(errors F g H v).2, abs_le]
  rw [odd, norm_neg] at hn
  constructor <;> linarith [(abs_le.mp hp).1,(abs_le.mp hp).2,(abs_le.mp hn).1,(abs_le.mp hn).2]

end Taylor

section Aggregate
variable {I : Type*} [Fintype I]
def sumWith (p a : I → ℝ) := ∑ i, p i*a i

theorem paired (p a b : I → ℝ) :
    sumWith p (fun i => (a i-b i)/2) = (sumWith p a - sumWith p b)/2 ∧
    sumWith p (fun i => (a i+b i)/2) = (sumWith p a + sumWith p b)/2 := by
  unfold sumWith
  constructor
  · simp only [← mul_assoc, mul_sub, div_eq_mul_inv, ← Finset.sum_mul,
      Finset.sum_sub_distrib]
  · simp only [← mul_assoc, mul_add, div_eq_mul_inv, ← Finset.sum_mul,
      Finset.sum_add_distrib]

end Aggregate

/-- Both half-sum and half-difference are stable to bounded errors in the two recorded costs. -/
theorem measured_error {a b a' b' u v : ℝ} (ha : |a'-a| ≤ u) (hb : |b'-b| ≤ v) :
    |(a'-b')/2-(a-b)/2| ≤ (u+v)/2 ∧ |(a'+b')/2-(a+b)/2| ≤ (u+v)/2 := by
  rw [abs_le, abs_le]
  constructor <;> constructor <;> linarith [(abs_le.mp ha).1, (abs_le.mp ha).2,
    (abs_le.mp hb).1, (abs_le.mp hb).2]

def toy (p : ℝ × ℝ) := (1+p.1)^2 + 2*p.2^2
def sqLength (p : ℝ × ℝ) := p.1^2 + p.2^2

theorem two_heads :
    let v := ((1,0) : ℝ × ℝ)
    let w := ((0,1) : ℝ × ℝ)
    sqLength v = sqLength w ∧ directional toy v = 2 ∧ symmetric toy v = 1 ∧
    directional toy w = 0 ∧ symmetric toy w = 2 ∧
    gap toy v w = 1 ∧ gap toy (-v) (-w) = -3 ∧
    oddGap toy v w = 2 ∧ evenGap toy v w = -1 := by
  norm_num [sqLength, oddGap, evenGap, gap, directional, symmetric, cost, toy]

def first (t : ℝ) := (1+t)*(1+t)
def higher (t : ℝ) := (1+t*t*t)*(1+t*t*t)

theorem first_derivative (t : ℝ) : HasDerivAt first (2+2*t) t := by
  have h := (hasDerivAt_id' t).const_add 1
  convert h.mul h using 1
  ring

theorem higher_derivative (t : ℝ) : HasDerivAt higher (6*t*t+6*t*t*t*t*t) t := by
  have h := hasDerivAt_id' t
  have e := (((h.mul h).mul h).const_add 1)
  convert e.mul e using 1
  simp only [Pi.mul_apply]
  ring

/-- The same three observations can occur with different first and second derivatives. -/
theorem ambiguity :
    first (-1) = higher (-1) ∧ first 0 = higher 0 ∧ first 1 = higher 1 ∧
    deriv first 0 = 2 ∧ deriv higher 0 = 0 ∧
    deriv (deriv first) 0 = 2 ∧ deriv (deriv higher) 0 = 0 := by
  have f : deriv first = fun t => 2+2*t := funext (fun t => (first_derivative t).deriv)
  have g : deriv higher = fun t => 6*t*t+6*t*t*t*t*t := funext (fun t => (higher_derivative t).deriv)
  have h := hasDerivAt_id' (0:ℝ)
  have h2 := (h.const_mul 6).mul h
  have h5 := ((h2.mul h).mul h).mul h
  have hf : HasDerivAt (fun t : ℝ => 2+2*t) 2 0 := by
    convert (h.const_mul 2).const_add 2 using 1
    norm_num
  have hg : HasDerivAt (fun t : ℝ => 6*t*t+6*t*t*t*t*t) 0 0 := by
    convert h2.add h5 using 1
    norm_num
  rw [f, g, hf.deriv, hg.deriv]
  norm_num [first, higher]

end
end Reverse
#print axioms Reverse.parity
#print axioms Reverse.split
#print axioms Reverse.gap_split
#print axioms Reverse.measured_gaps
#print axioms Reverse.reversal_iff
#print axioms Reverse.both_costly
#print axioms Reverse.errors
#print axioms Reverse.component_bounds
#print axioms Reverse.gap_bounds
#print axioms Reverse.matched_bound
#print axioms Reverse.even_fourth
#print axioms Reverse.paired
#print axioms Reverse.measured_error
#print axioms Reverse.two_heads
#print axioms Reverse.first_derivative
#print axioms Reverse.higher_derivative
#print axioms Reverse.ambiguity
