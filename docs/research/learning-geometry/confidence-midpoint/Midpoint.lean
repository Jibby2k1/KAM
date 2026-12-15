import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
namespace Midpoint
open Real
variable {ι : Type} (s : Finset ι) (p q w : ι → ℝ)

theorem halfScore (x y a b : ℝ) :
    exp ((x + y)/2 - (a+b)/2) ^ 2 = exp (x-a) * exp (y-b) := by
  rw [sq, ← exp_add, ← exp_add]
  congr 1
  ring

theorem affinity (hp : ∑ i ∈ s, p i = 1) (hq : ∑ i ∈ s, q i = 1)
    (a : ∀ i ∈ s, 0 < p i) (b : ∀ i ∈ s, 0 < q i)
    (h : ∀ i ∈ s, w i ^ 2 = p i * q i) :
    (∑ i ∈ s, w i) ≤ 1 := by
  have v : ∑ i ∈ s, (w i + w i) ≤ ∑ i ∈ s, (p i + q i) := by
    refine Finset.sum_le_sum fun i hi => ?_
    have pos : 0 < p i + q i := add_pos (a i hi) (b i hi)
    by_contra! fail
    have step := mul_pos (sub_pos.mpr fail) (show 0 < w i + w i + (p i + q i) by linarith)
    nlinarith [sq_nonneg (p i - q i), h i hi]
  rw [Finset.sum_add_distrib, Finset.sum_add_distrib, hp, hq] at v
  linarith

theorem lossIdentity (a b c z : ℝ) (ha : 0 < a) (hb : 0 < b) (hc : 0 < c)
    (hz : 0 < z) (h : c^2 = a*b) :
    (-log a - log b)/2 - (-log (c/z)) = -log z := by
  have e : log (c*c) = log (a*b) := congrArg log (by rw [← sq, h])
  rw [log_mul hc.ne' hc.ne', log_mul ha.ne' hb.ne'] at e
  rw [log_div hc.ne' hz.ne']
  linarith

theorem beatsBoth (a b m d : ℝ) (h : (a+b)/2-m=d) :
    m < a ∧ m < b ↔ |a-b| < 2*d := by
  rw [abs_lt]
  constructor
  · rintro ⟨u,v⟩
    constructor <;> linarith
  · rintro ⟨u,v⟩
    constructor <;> linarith

theorem clipping (x y a b z z' : ℝ) (hz : 0 < z) (hz' : 0 < z') :
    (log z' - y*b) - (log z - x*a) = log (z'/z) + x*a - y*b := by
  rw [log_div hz'.ne' hz.ne']
  ring

#print axioms halfScore
#print axioms affinity
#print axioms lossIdentity
#print axioms beatsBoth
#print axioms clipping
end Midpoint
