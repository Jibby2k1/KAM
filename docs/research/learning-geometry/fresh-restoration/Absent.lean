import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp

namespace Absent
open Real
noncomputable def cost (p : ℝ) := - Real.log p
noncomputable def share (p mass : ℝ) := p / mass

theorem split {p g : ℝ} (hp : 0 < p) (hg : 0 < g) :
    cost p = cost g + cost (share p g) := by
  unfold cost share
  rw [Real.log_div hp.ne' hg.ne']
  ring

theorem saving {p q g h : ℝ} (hp : 0 < p) (hq : 0 < q) (hg : 0 < g) (hh : 0 < h) :
    cost p - cost q = (cost g - cost h) + (cost (share p g) - cost (share q h)) := by
  linarith [split hp hg, split hq hh]

theorem scale {p g s : ℝ} (hs : 0 < s) :
    share (s*p) (s*g) = share p g := by
  exact mul_div_mul_left _ _ hs.ne'

theorem noGain {p g a b : ℝ} (ha : 0 < a) (hb : 0 < b) :
    cost (share (a*p) (a*g)) - cost (share (b*p) (b*g)) = 0 := by
  rw [scale ha, scale hb, sub_self]

theorem rulesOut {u m v n : ℝ} (positive : 0 < cost (share u m) - cost (share v n)) :
    ¬ ∃ p g a b : ℝ, 0 < a ∧ 0 < b ∧ u = a*p ∧ m = a*g ∧ v = b*p ∧ n = b*g := by
  rintro ⟨p,g,a,b,ha,hb,rfl,rfl,rfl,rfl⟩
  rw [noGain ha hb] at positive
  exact (lt_irrefl _ positive)

theorem restrictedMass {ι : Type} (U : Finset ι) (p q : ι → ℝ) (a : ℝ)
    (h : ∀ i ∈ U, q i = a * p i) :
    ∑ i ∈ U, q i = a * ∑ i ∈ U, p i := by
  rw [Finset.mul_sum]
  exact Finset.sum_congr rfl h

theorem copyNull {ι : Type} (U : Finset ι) (p q r : ι → ℝ) (i : ι) (hi : i ∈ U)
    {a b : ℝ} (ha : 0 < a) (hb : 0 < b)
    (h : ∀ j ∈ U, q j = a * p j) (k : ∀ j ∈ U, r j = b * p j) :
    cost (share (q i) (∑ j ∈ U, q j)) - cost (share (r i) (∑ j ∈ U, r j)) = 0 := by
  rw [restrictedMass U p q a h, restrictedMass U p r b k, h i hi, k i hi]
  exact noGain ha hb

#print axioms split
#print axioms saving
#print axioms scale
#print axioms noGain
#print axioms rulesOut
#print axioms restrictedMass
#print axioms copyNull
end Absent
