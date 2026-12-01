import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
### Joint correctness on byte-identical revision views

The previous, sham, and no-op views accept the old value. The true edit
accepts a different value, and the withheld view accepts absence. A
stateless decoder receives identical visible input on all five views.
The probability product describes independent draws from that decoder's
single distribution. A separate statement treats shared randomness.
-/
namespace KAM.RevisionFiveView

open scoped BigOperators

/-- A stateless rule can attain sixty percent mean view accuracy by always
returning the old value. The expected number of correct views is at most three. -/
theorem repeated_old_marginal_count_bound (p q r : ℝ)
    (hq : 0 ≤ q) (hr : 0 ≤ r) (total : p + q + r ≤ 1) :
    3 * p + q + r ≤ 3 := by
  linarith

/-- The independent-draw probability of all five matches. The gold labels
occur three, one and one times, respectively. -/
theorem independent_five_view_product_bound (p q r : ℝ)
    (hp : 0 ≤ p) (hq : 0 ≤ q) (hr : 0 ≤ r) (total : p + q + r ≤ 1) :
    p ^ 3 * q * r ≤ 27 / 3125 := by
  have hpOne : p ≤ 1 := by linarith
  have remain : q + r ≤ 1 - p := by linarith
  have square := pow_le_pow_left₀ (add_nonneg hq hr) remain 2
  have balanced : q * r ≤ (1 - p) ^ 2 / 4 := by
    nlinarith only [square, sq_nonneg (q - r)]
  have squareLe : p ^ 2 ≤ p := by
    simpa [pow_two] using mul_le_mul_of_nonneg_left hpOne hp
  have restNonneg : 0 ≤ 1 - p := sub_nonneg.mpr hpOne
  have factor : 0 ≤ -(p ^ 3) + 4 / 5 * p ^ 2 + 8 / 25 * p + 12 / 125 := by
    calc
      _ ≤ p ^ 2 * (1 - p) + 3 / 25 * p + 12 / 125 := by positivity
      _ ≤ _ := by nlinarith only [squareLe]
  have curve : p ^ 3 * (1 - p) ^ 2 ≤ (108 : ℝ) / 3125 := by
    apply sub_nonneg.mp
    calc
      _ = (p - 3 / 5) ^ 2 * (-(p ^ 3) + 4 / 5 * p ^ 2 + 8 / 25 * p + 12 / 125) := by ring
      _ ≥ 0 := mul_nonneg (sq_nonneg _) factor
  calc
    _ = p ^ 3 * (q * r) := by ring
    _ ≤ p ^ 3 * ((1 - p) ^ 2 / 4) := mul_le_mul_of_nonneg_left balanced (by positivity)
    _ = p ^ 3 * (1 - p) ^ 2 / 4 := by ring
    _ ≤ _ := by linarith

/-- With strictly positive gold masses, the same five-view collision
imposes a lower bound on the mean negative log-likelihood. -/
theorem independent_five_view_mean_log_loss_floor (p q r : ℝ)
    (hp : 0 < p) (hq : 0 < q) (hr : 0 < r) (total : p + q + r ≤ 1) :
    -Real.log (27 / 3125) / 5 ≤ -(3 * Real.log p + Real.log q + Real.log r) / 5 := by
  have productBound := independent_five_view_product_bound p q r hp.le hq.le hr.le total
  have logBound := Real.log_le_log (show 0 < p ^ 3 * q * r by positivity) productBound
  rw [Real.log_mul (mul_ne_zero (pow_ne_zero _ hp.ne') hq.ne') hr.ne',
    Real.log_mul (pow_ne_zero _ hp.ne') hq.ne', Real.log_pow] at logBound
  norm_num at logBound
  linarith

/-- These three masses constitute a normalized answer distribution and
attain the independent five-view bound. -/
theorem independent_five_view_bound_is_sharp :
    (3 / 5 : ℝ) + 1 / 5 + 1 / 5 = 1 ∧
      (3 / 5 : ℝ) ^ 3 * (1 / 5) * (1 / 5) = 27 / 3125 := by
  norm_num

/-- With a common seed, identical visible inputs give the same sampled
answer. The old and true-revision views cannot both be correct. -/
theorem shared_seed_rules_out_joint_success {Input Seed Answer : Type*}
    (decode : Input → Seed → Answer) (previous current : Input) (seed : Seed)
    (old new : Answer) (same : previous = current) (different : old ≠ new) :
    ¬ (decode previous seed = old ∧ decode current seed = new) := by
  subst current
  rintro ⟨before, after⟩
  exact different (before.symm.trans after)

/-- Specialize the bound to exact old and new values plus true absence.
All views use the same normalized stateless distribution at `visible`. -/
theorem optional_value_decoder_joint_bound {Input Answer : Type*} [Fintype Answer]
    [DecidableEq Answer] (probability : Input → Option Answer → ℝ) (visible : Input)
    (old new : Answer) (different : old ≠ new)
    (nonnegative : ∀ x a, 0 ≤ probability x a)
    (normalized : ∀ x, ∑ a, probability x a = 1) :
    probability visible (some old) ^ 3 * probability visible (some new) *
      probability visible none ≤ 27 / 3125 := by
  have total := Finset.sum_le_sum_of_subset_of_nonneg
    (Finset.subset_univ ({some old, some new, none} : Finset (Option Answer)))
    (fun answer _ _ => nonnegative visible answer)
  have mass : probability visible (some old) + probability visible (some new) +
      probability visible none ≤ 1 := by
    rw [normalized visible] at total
    simpa [Finset.sum_insert, different, add_assoc] using total
  exact independent_five_view_product_bound _ _ _ (nonnegative _ _) (nonnegative _ _)
    (nonnegative _ _) mass

end KAM.RevisionFiveView
