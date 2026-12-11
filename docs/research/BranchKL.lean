import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Ring

namespace BranchKL

private theorem split_ratio (a b p q : ℝ)
    (ha : a ≠ 0) (hb : b ≠ 0) (hp : p ≠ 0) (hq : q ≠ 0) :
    Real.log (a / b) =
      Real.log (p / q) + Real.log ((a / p) / (b / q)) := by
  rw [Real.log_div ha hb, Real.log_div hp hq,
    Real.log_div (div_ne_zero ha hp) (div_ne_zero hb hq),
    Real.log_div ha hp, Real.log_div hb hq]
  ring

/-- At a fixed label, splitting the joint log ratio into its marginal
    and conditional parts gives the corresponding KL chain rule summand. -/
theorem marginal_and_posterior (a b c d : ℝ)
    (ha : 0 < a) (hb : 0 < b) (hc : 0 < c) (hd : 0 < d) :
    a * Real.log (a / b) + c * Real.log (c / d) =
      (a + c) * Real.log ((a + c) / (b + d)) +
      (a * Real.log ((a / (a + c)) / (b / (b + d))) +
        c * Real.log ((c / (a + c)) / (d / (b + d)))) := by
  have hp := ne_of_gt (add_pos ha hc)
  have hq := ne_of_gt (add_pos hb hd)
  calc
    _ = a * (Real.log ((a + c) / (b + d)) +
            Real.log ((a / (a + c)) / (b / (b + d)))) +
          c * (Real.log ((a + c) / (b + d)) +
            Real.log ((c / (a + c)) / (d / (b + d)))) := by
        rw [← split_ratio a b (a + c) (b + d) (ne_of_gt ha) (ne_of_gt hb) hp hq,
          ← split_ratio c d (a + c) (b + d) (ne_of_gt hc) (ne_of_gt hd) hp hq]
    _ = _ := by ring

end BranchKL

#print axioms BranchKL.marginal_and_posterior
