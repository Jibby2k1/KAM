import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.Calculus.Deriv.Slope
import Mathlib.Analysis.Calculus.Deriv.Comp
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

namespace MixGradient
open Real
noncomputable section
def weight (p c : ℝ) := 7*p / (7*p+c)

theorem bound {p c : ℝ} (hp : 0 < p) (hc : 0 ≤ c) :
    0 < weight p c ∧ weight p c ≤ 1 := by
  have hd : 0 < 7*p+c := by linarith
  unfold weight
  exact ⟨div_pos (by linarith) hd, (div_le_one hd).mpr (by linarith)⟩

theorem unchanged {p c : ℝ} (hp : 0 < p) (hc : 0 ≤ c) :
    weight p c = 1 ↔ c = 0 := by
  rw [weight, div_eq_iff (by linarith : 7*p+c ≠ 0)]
  constructor <;> intro h <;> linarith

theorem threshold {p c a : ℝ} (hp : 0 < p) (hc : 0 ≤ c) :
    weight p c ≤ a ↔ (1-a)*7*p ≤ a*c := by
  rw [weight, div_le_iff₀ (by linarith : 0 < 7*p+c)]
  constructor <;> intro h <;> nlinarith

theorem half {p c : ℝ} (hp : 0 < p) (hc : 0 ≤ c) :
    weight p c ≤ 1/2 ↔ 7*p ≤ c := by
  rw [threshold hp hc]
  constructor <;> intro h <;> linarith

theorem relative {p c : ℝ} (hp : 0 < p) (hc : 0 ≤ c) :
    weight p c = 7 / (7 + c/p) := by
  have hd : 0 < 7*p + c := by linarith
  have he : 0 < 7+c/p := by linarith [div_nonneg hc hp.le]
  unfold weight
  field_simp

theorem monotoneCount {p c d : ℝ} (hp : 0 < p) (hc : 0 ≤ c) (hd : 0 ≤ d) :
    weight p c < weight p d ↔ d < c := by
  rw [weight, weight, div_lt_div_iff₀ (by linarith : 0 < 7*p+c) (by linarith : 0 < 7*p+d)]
  constructor
  · intro h
    by_contra! he
    exact (not_lt_of_ge (mul_le_mul_of_nonneg_left (by linarith) (by linarith))) h
  · intro h
    exact mul_lt_mul_of_pos_left (by linarith) (by linarith)


open Filter Topology

theorem logSlope {x y : ℝ} (hx : 0 < x) (hy : 0 < y) (hne : y ≠ x) :
    min (1/x) (1/y) ≤ slope log x y ∧ slope log x y ≤ max (1/x) (1/y) := by
  have h := log_le_sub_one_of_pos (div_pos hy hx)
  have k := log_le_sub_one_of_pos (div_pos hx hy)
  rw [log_div hy.ne' hx.ne'] at h
  rw [log_div hx.ne' hy.ne'] at k
  have u : log y - log x ≤ 1/x * (y-x) := by
    rw [show 1/x * (y-x) = y/x - 1 by field_simp]
    exact h
  have l : 1/y * (y-x) ≤ log y - log x := by
    rw [show 1/y * (y-x) = 1 - x/y by field_simp]
    linarith
  rw [slope_def_field]
  rcases lt_or_gt_of_ne hne with a|a
  · have ha := sub_neg.mpr a
    exact ⟨(min_le_left _ _).trans ((le_div_iff_of_neg ha).mpr u),
      ((div_le_iff_of_neg ha).mpr l).trans (le_max_right _ _)⟩
  · have ha := sub_pos.mpr a
    exact ⟨(min_le_right _ _).trans ((le_div_iff₀ ha).mpr l),
      ((div_le_iff₀ ha).mpr u).trans (le_max_left _ _)⟩

theorem logAt {x : ℝ} (hx : 0 < x) : HasDerivAt log (1/x) x := by
  have h : Tendsto (fun y => 1/y) (𝓝[≠] x) (𝓝 (1/x)) :=
    tendsto_const_nhds.div (tendsto_id.mono_left nhdsWithin_le_nhds) hx.ne'
  have c : Tendsto (fun _ => 1/x) (𝓝[≠] x) (𝓝 (1/x)) := tendsto_const_nhds
  have lo := c.min h
  have hi := c.max h
  rw [min_self] at lo
  rw [max_self] at hi
  have he : ∀ᶠ y in 𝓝[≠] x, 0 < y := mem_nhdsWithin_of_mem_nhds (lt_mem_nhds hx)
  have hn : ∀ᶠ y in 𝓝[≠] x, y ≠ x := self_mem_nhdsWithin
  rw [hasDerivAt_iff_tendsto_slope]
  exact tendsto_of_tendsto_of_tendsto_of_le_of_le' lo hi
    ((he.and hn).mono fun _ hy => (logSlope hx hy.1 hy.2).1)
    ((he.and hn).mono fun _ hy => (logSlope hx hy.1 hy.2).2)

theorem logChain {p : ℝ → ℝ} {x v : ℝ} (h : HasDerivAt p v x) (hp : 0 < p x) :
    HasDerivAt (fun t => log (p t)) (v / p x) x := by
  rw [show v / p x = 1 / p x * v by ring]
  exact (logAt hp).comp x h

theorem mixedDerivative {p : ℝ → ℝ} {x v c : ℝ} (h : HasDerivAt p v x)
    (hp : 0 < p x) (hc : 0 ≤ c) :
    HasDerivAt (fun t => log ((7*p t+c)/8)) (weight (p x) c * (v/p x)) x := by
  have hd : 0 < 7*p x+c := by linarith
  have g : HasDerivAt (fun t => (7*p t+c)/8) ((7*v)/8) x :=
    ((h.const_mul 7).add_const c).div_const 8
  convert logChain g (by linarith) using 1
  unfold weight
  field_simp

theorem logDerivative {p : ℝ → ℝ} {x c : ℝ} (h : DifferentiableAt ℝ p x)
    (hp : 0 < p x) (hc : 0 ≤ c) :
    deriv (fun t => log ((7*p t+c)/8)) x =
      weight (p x) c * deriv (fun t => log (p t)) x := by
  rw [(mixedDerivative h.hasDerivAt hp hc).deriv, (logChain h.hasDerivAt hp).deriv]


theorem protectedDerivative {m p : ℝ → ℝ} {x u v c : ℝ}
    (hm : HasDerivAt m u x) (h : HasDerivAt p v x)
    (hmx : 0 < m x) (hp : 0 < p x) (hc : 0 ≤ c) :
    HasDerivAt (fun t => log (m t * ((7*p t+c)/8)))
      (u / m x + weight (p x) c * (v / p x)) x := by
  have hd : 0 < 7*p x + c := by linarith
  have g : HasDerivAt (fun t => (7*p t+c)/8) ((7*v)/8) x :=
    ((h.const_mul 7).add_const c).div_const 8
  convert logChain (hm.mul g) (mul_pos hmx (by linarith)) using 1
  simp only [Pi.mul_apply]
  unfold weight
  field_simp

end
end MixGradient
#print axioms MixGradient.bound
#print axioms MixGradient.unchanged
#print axioms MixGradient.threshold
#print axioms MixGradient.half
#print axioms MixGradient.relative
#print axioms MixGradient.monotoneCount
#print axioms MixGradient.logSlope
#print axioms MixGradient.logAt
#print axioms MixGradient.logChain
#print axioms MixGradient.mixedDerivative
#print axioms MixGradient.logDerivative
#print axioms MixGradient.protectedDerivative
