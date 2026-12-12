import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
namespace CaseMixture
open Real

theorem class_factor (p mass nextMass : ℝ) (hp : 0 < p) (hm : 0 < mass)
    (hn : 0 < nextMass) :
    -log (nextMass * (p / mass)) = -log nextMass + (-log p + log mass) := by
  rw [log_mul hn.ne' (div_pos hp hm).ne', log_div hp.ne' hm.ne']
  ring

theorem update (a b p q : ℝ) (h : 0 < a+b) :
    ((a+b)/2) * (a/(a+b)*p + b/(a+b)*q) = (a*p+b*q)/2 := by
  have hh := h.ne'
  field_simp

theorem cumulative (a b : ℕ → ℝ) (a0 : a 0 = 1) (b0 : b 0 = 1)
    (h : ∀ i, 0 < a i + b i) (n : ℕ) :
    (∏ i ∈ Finset.range n, ((a (i+1) + b (i+1)) / (a i + b i))) =
      (a n + b n) / 2 := by
  induction n with
  | zero => simp [a0,b0]
  | succ n ih =>
    rw [Finset.prod_range_succ, ih]
    have hn := (h n).ne'
    field_simp

theorem regret (a b : ℝ) (ha : 0 < a) (hb : 0 ≤ b) :
    -log ((a+b)/2) ≤ -log a + log 2 := by
  have t : a / 2 ≤ (a+b)/2 := by linarith
  have m := Real.log_le_log (half_pos ha) t
  rw [Real.log_div ha.ne' (by norm_num : (2:ℝ) ≠ 0)] at m
  linarith
end CaseMixture
#print axioms CaseMixture.class_factor
#print axioms CaseMixture.update
#print axioms CaseMixture.cumulative
#print axioms CaseMixture.regret
