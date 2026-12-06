import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace CenteringAsymmetry

variable {ι : Type*}

def score (dims : Finset ι) (q k : ι → ℝ) : ℝ :=
    ∑ i ∈ dims, q i * k i

theorem key_shift (dims : Finset ι) (q k mean : ι → ℝ) :
    score dims q (fun i => k i-mean i) = score dims q k-score dims q mean := by
  simp only [score,mul_sub,Finset.sum_sub_distrib]

/-- Centering keys by a single vector, without renormalizing afterward,
does not change any pairwise gap for a fixed query. -/
theorem key_shift_invariant_gap (dims : Finset ι) (q first second mean : ι → ℝ) :
    score dims q (fun i => first i-mean i) - score dims q (fun i => second i-mean i) =
      score dims q first - score dims q second := by
  rw [key_shift,key_shift]
  ring

/-- A common query translation changes a gap by a key-dependent amount. -/
theorem query_shift_gap (dims : Finset ι) (q first second mean : ι → ℝ) :
    score dims (fun i => q i-mean i) first - score dims (fun i => q i-mean i) second =
      (score dims q first-score dims q second) -
        (score dims mean first-score dims mean second) := by
  simp only [score,sub_mul,Finset.sum_sub_distrib]
  ring

/-- The softmax probability also ignores a key-independent score shift. -/
theorem softmax_common_shift {κ : Type*} (keys : Finset κ)
    (logit : κ → ℝ) (c : ℝ) (j : κ) :
    Real.exp (logit j-c) / (∑ i ∈ keys, Real.exp (logit i-c)) =
      Real.exp (logit j) / (∑ i ∈ keys, Real.exp (logit i)) := by
  simp_rw [sub_eq_add_neg,Real.exp_add]
  rw [← Finset.sum_mul]
  exact mul_div_mul_right _ _ (Real.exp_ne_zero _)

#print axioms key_shift
#print axioms key_shift_invariant_gap
#print axioms query_shift_gap
#print axioms softmax_common_shift

end CenteringAsymmetry
