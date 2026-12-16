import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
open Real
namespace Evidence
-- Positive count n. Zero counts have no score by construction.
noncomputable def bonus (a n g : ℝ) := a * exp ((1-g)*log n)
theorem gradient (a n g : ℝ) :
    HasDerivAt (bonus a n) (-(bonus a n g * log n)) g := by
  have h : HasDerivAt (fun x : ℝ => 1-x) (-1) g := (hasDerivAt_id' g).const_sub 1
  unfold bonus
  convert ((h.mul_const (log n)).exp.const_mul a) using 1
  ring
theorem singleton (a g : ℝ) : bonus a 1 g = a := by
  simp [bonus]
theorem no_signal (a g : ℝ) : HasDerivAt (bonus a 1) 0 g := by
  simpa using gradient a 1 g
theorem decreases {a n : ℝ} (ha : 0 < a) (hn : 1 < n) (g : ℝ) :
    -(bonus a n g * log n) < 0 := by
  exact neg_neg_of_pos (mul_pos (mul_pos ha (exp_pos _)) (log_pos hn))
-- Fix all competing logits at one combined log-partition b.
noncomputable def miss (a n b g : ℝ) := log (exp b + exp (bonus a n g))
theorem miss_grad (a n b g : ℝ) :
    HasDerivAt (miss a n b)
      ((exp (bonus a n g) * (-(bonus a n g * log n))) /
      (exp b + exp (bonus a n g))) g := by
  have h := add_pos (exp_pos b) (exp_pos (bonus a n g))
  exact (((gradient a n g).exp).const_add (exp b)).log h.ne'
theorem gap (a n b g : ℝ) :
    HasDerivAt (fun x => miss a n b x - bonus a n x)
      ((exp (bonus a n g) * (-(bonus a n g * log n))) /
      (exp b + exp (bonus a n g)) + bonus a n g * log n) g := by
  simpa using (miss_grad a n b g).sub (gradient a n g)
#print axioms gradient
#print axioms singleton
#print axioms no_signal
#print axioms decreases
#print axioms miss_grad
#print axioms gap
end Evidence
