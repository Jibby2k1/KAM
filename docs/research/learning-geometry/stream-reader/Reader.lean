import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
namespace Reader
open Real
variable {ι : Type} (s : Finset ι) (w : ι → ℝ)
noncomputable def distribute (m : ℝ) (i : ι) := m * w i / (∑ j ∈ s, w j)

theorem mass (m : ℝ) (hn : (∑ j ∈ s, w j) ≠ 0) :
    ∑ i ∈ s, distribute s w m i = m := by
  unfold distribute
  simp only [div_eq_mul_inv]
  rw [← Finset.sum_mul, ← Finset.mul_sum, mul_assoc, mul_inv_cancel₀ hn, mul_one]

lemma positiveScale (a b c : ℝ) (ha : 0 < a) : a*b < a*c ↔ b < c := by
  constructor
  · intro h
    by_contra! e
    exact (not_lt_of_ge (mul_le_mul_of_nonneg_left e ha.le)) h
  · intro h
    exact mul_lt_mul_of_pos_left h ha

theorem order (m : ℝ) (hm : 0 < m) (hn : 0 < ∑ j ∈ s, w j) (i j : ι) :
    distribute s w m i < distribute s w m j ↔ w i < w j := by
  unfold distribute
  rw [div_lt_div_iff_of_pos_right hn, positiveScale _ _ _ hm]

theorem scoreOrder (x : ι → ℝ) (b m : ℝ) (hb : 0 < b) (hm : 0 < m)
    (hn : s.Nonempty) (i j : ι) :
    distribute s (fun k => exp (b*x k)) m i <
    distribute s (fun k => exp (b*x k)) m j ↔ x i < x j := by
  have h : 0 < ∑ k ∈ s, exp (b*x k) :=
    Finset.sum_pos (fun _ _ => exp_pos _) hn
  rw [order _ _ _ hm h, exp_lt_exp, positiveScale _ _ _ hb]

theorem logLoss (m z a : ℝ) (hm : 0 < m) (hz : 0 < z) :
    -log (m * exp a / z) = -log m + (log z - a) := by
  rw [log_div (mul_pos hm (exp_pos a)).ne' hz.ne', log_mul hm.ne' (exp_pos _).ne', log_exp]
  ring
#print axioms positiveScale
#print axioms mass
#print axioms order
#print axioms scoreOrder
#print axioms logLoss
end Reader
