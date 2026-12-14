import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

namespace Gain
noncomputable section
variable {ι : Type} [Fintype ι]

def read (c w : ι → ℝ) := ∑ i, c i * w i

theorem scalarRange (c : ι → ℝ) (j : ι) (h : c j ≠ 0) (a : ℝ) :
    ∃ w, read c w = a := by
  classical
  refine ⟨fun i => if i = j then a / c j else 0, ?_⟩
  unfold read
  rw [Finset.sum_eq_single j]
  · simp; field_simp
  · intro b _ hb
    simp [hb]
  · simp

def magnitude (c g e : ℝ) := c * (c * g / (c * g + e))

theorem zeroEpsilon (c g : ℝ) (hc : 0 ≤ c) (hg : 0 < g) :
    magnitude c g 0 = c := by
  unfold magnitude
  rcases hc.eq_or_lt with h|h
  · rw [← h]; ring
  · simp [(mul_pos h hg).ne']

theorem finiteEpsilon (c g e : ℝ) (hc : 0 ≤ c) (hg : 0 < g) (he : 0 < e) :
    c - magnitude c g e = c * e / (c * g + e) := by
  have p := add_pos_of_nonneg_of_pos (mul_nonneg hc hg.le) he
  unfold magnitude
  field_simp
  ring

theorem finiteBound (c g e : ℝ) (hc : 0 ≤ c) (hg : 0 < g) (he : 0 < e) :
    0 ≤ c - magnitude c g e ∧ c - magnitude c g e ≤ e / g := by
  rw [finiteEpsilon c g e hc hg he]
  have p := add_pos_of_nonneg_of_pos (mul_nonneg hc hg.le) he
  constructor
  · exact div_nonneg (mul_nonneg hc he.le) p.le
  · rw [div_le_div_iff₀ p hg]
    nlinarith [sq_nonneg e]

theorem sumGain (c : ι → ℝ) (g : ℝ) (hc : ∀ i, 0 ≤ c i) (hg : 0 < g) :
    (∑ i, magnitude (c i) g 0) = ∑ i, c i := by
  exact Finset.sum_congr rfl (fun i _ => zeroEpsilon _ _ (hc i) hg)

end
end Gain
#print axioms Gain.scalarRange
#print axioms Gain.zeroEpsilon
#print axioms Gain.finiteEpsilon
#print axioms Gain.finiteBound
#print axioms Gain.sumGain
