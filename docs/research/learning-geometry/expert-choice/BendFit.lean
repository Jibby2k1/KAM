import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
namespace BendFit
-- Reduction in squared error along a residualized hinge.
def gain (c v t : ℝ) := 2*t*c - t^2*v
theorem point (e h t : ℝ) :
    e^2 - (e-t*h)^2 = gain (e*h) (h^2) t := by
  unfold gain
  ring
theorem totals {ι : Type} (s : Finset ι) (e h : ι → ℝ) (t : ℝ) :
    ∑ i ∈ s, ((e i)^2 - (e i-t*h i)^2) =
    gain (∑ i ∈ s, e i*h i) (∑ i ∈ s, (h i)^2) t := by
  simp only [point, gain, Finset.sum_sub_distrib, Finset.mul_sum]
theorem gap (c v t : ℝ) (hv : 0 < v) :
    c^2/v - gain c v t = (c-t*v)^2/v := by
  unfold gain
  field_simp
  ring
theorem optimum (c v : ℝ) (hv : 0 < v) : gain c v (c/v) = c^2/v := by
  unfold gain
  field_simp
  ring
theorem useful (c v : ℝ) (hv : 0 < v) :
    (∃ t, 0 < gain c v t) ↔ c ≠ 0 := by
  constructor
  · rintro ⟨t,ht⟩ h
    subst c
    unfold gain at ht
    nlinarith [mul_nonneg (sq_nonneg t) hv.le]
  · intro h
    exact ⟨c/v, by rw [optimum c v hv]; exact div_pos (sq_pos_of_ne_zero h) hv⟩
theorem transfer (c v d w : ℝ) (hv : 0 < v) :
    0 < gain d w (c/v) ↔ c^2*w < 2*c*d*v := by
  unfold gain
  field_simp
  rw [lt_div_iff₀ (sq_pos_of_pos hv)]
  constructor <;> intro h <;> linarith
end BendFit
#print axioms BendFit.point
#print axioms BendFit.totals
#print axioms BendFit.gap
#print axioms BendFit.optimum
#print axioms BendFit.useful
#print axioms BendFit.transfer
