import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Real.Sqrt
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

/-!
A coordinate grid can make an angle unreachable at a prescribed dose. The
step cost below is conditional on agreeing with the sign of the intended
direction. The statements work for every finite grid with that property.
-/

namespace KAM.SignedLatticeDose

open scoped BigOperators

variable {ι : Type*}

/-- Any nonnegative price on the dose budget upper-bounds attainable support
energy. The certificate may sum over a larger candidate set. -/
theorem support_energy_dual (full support : Finset ι) (inclusion : support ⊆ full)
    (energy cost : ι → ℝ) (budget price : ℝ) (nonnegative_price : 0 ≤ price)
    (affordable : ∑ i ∈ support, cost i ≤ budget) :
    ∑ i ∈ support, energy i ≤
      price * budget + ∑ i ∈ full, max (energy i - price * cost i) 0 := by
  have line : ∑ i ∈ support, energy i ≤
      ∑ i ∈ support, (price * cost i + max (energy i - price * cost i) 0) := by
    refine Finset.sum_le_sum (fun i _ => ?_)
    linarith [le_max_left (energy i - price * cost i) 0]
  rw [Finset.sum_add_distrib, ← Finset.mul_sum] at line
  have allowed := mul_le_mul_of_nonneg_left affordable nonnegative_price
  have fill : ∑ i ∈ support, max (energy i - price * cost i) 0 ≤
      ∑ i ∈ full, max (energy i - price * cost i) 0 :=
    Finset.sum_le_sum_of_subset_of_nonneg inclusion (fun i _ _ => le_max_right _ _)
  exact line.trans (add_le_add allowed fill)

/-- The cost of supporting all agreeing coordinates is at most the total
squared dose when every agreeing coordinate obeys its minimum grid step. -/
theorem aligned_support_cost (full : Finset ι) (target actual cost : ι → ℝ) (budget : ℝ)
    (within : ∑ i ∈ full, actual i ^ 2 ≤ budget)
    (step : ∀ i ∈ full, 0 < target i * actual i → cost i ≤ actual i ^ 2) :
    ∑ i ∈ full.filter (fun i => 0 < target i * actual i), cost i ≤ budget := by
  calc
    ∑ i ∈ full.filter (fun i => 0 < target i * actual i), cost i ≤
        ∑ i ∈ full.filter (fun i => 0 < target i * actual i), actual i ^ 2 :=
      Finset.sum_le_sum (fun i h => step i (Finset.mem_filter.mp h).1 (Finset.mem_filter.mp h).2)
    _ ≤ ∑ i ∈ full, actual i ^ 2 :=
      Finset.sum_le_sum_of_subset_of_nonneg (Finset.filter_subset _ _) (fun i _ _ => sq_nonneg (actual i))
    _ ≤ budget := within

/-- Omitting disagreements upper-bounds the dot product by a Cauchy–Schwarz
term depending only on the squared target energy in the agreeing support. -/
theorem signed_dot_le_aligned_energy (full : Finset ι) (target actual : ι → ℝ) :
    ∑ i ∈ full, target i * actual i ≤
      Real.sqrt (∑ i ∈ full.filter (fun i => 0 < target i * actual i), target i ^ 2) *
        Real.sqrt (∑ i ∈ full, actual i ^ 2) := by
  let support := full.filter (fun i => 0 < target i * actual i)
  change ∑ i ∈ full, target i * actual i ≤
    Real.sqrt (∑ i ∈ support, target i ^ 2) * Real.sqrt (∑ i ∈ full, actual i ^ 2)
  have drop : ∑ i ∈ full, target i * actual i ≤ ∑ i ∈ support, target i * actual i := by
    dsimp [support]
    rw [Finset.sum_filter]
    refine Finset.sum_le_sum (fun i _ => ?_)
    by_cases positive : 0 < target i * actual i
    · simp [positive]
    · simpa [positive] using le_of_not_gt positive
  have expand : ∑ i ∈ support, actual i ^ 2 ≤ ∑ i ∈ full, actual i ^ 2 :=
    Finset.sum_le_sum_of_subset_of_nonneg (Finset.filter_subset _ _) (fun i _ _ => sq_nonneg (actual i))
  calc
    ∑ i ∈ full, target i * actual i ≤ ∑ i ∈ support, target i * actual i := drop
    _ ≤ Real.sqrt (∑ i ∈ support, target i ^ 2) * Real.sqrt (∑ i ∈ support, actual i ^ 2) :=
      Real.sum_mul_le_sqrt_mul_sqrt support target actual
    _ ≤ _ := mul_le_mul_of_nonneg_left (Real.sqrt_le_sqrt expand) (Real.sqrt_nonneg _)

/-- For a unit target, the normalized signed alignment is the cosine. A bound
on affordable directional energy therefore bounds every nonzero admissible
edit, even if the edit can choose arbitrary reachable coordinates. -/
theorem signed_grid_cosine_bound (full : Finset ι) (target actual cost : ι → ℝ)
    (budget price : ℝ) (nonnegative_price : 0 ≤ price)
    (within : ∑ i ∈ full, actual i ^ 2 ≤ budget)
    (step : ∀ i ∈ full, 0 < target i * actual i → cost i ≤ actual i ^ 2)
    (positive_dose : 0 < ∑ i ∈ full, actual i ^ 2) :
    (∑ i ∈ full, target i * actual i) / Real.sqrt (∑ i ∈ full, actual i ^ 2) ≤
      Real.sqrt (price * budget + ∑ i ∈ full, max (target i ^ 2 - price * cost i) 0) := by
  apply (div_le_iff₀ (Real.sqrt_pos_of_pos positive_dose)).mpr
  have cost_bound := aligned_support_cost full target actual cost budget within step
  have energy_bound :=
    support_energy_dual full _ (Finset.filter_subset _ _) (fun i => target i ^ 2) cost budget price
      nonnegative_price cost_bound
  exact (signed_dot_le_aligned_energy full target actual).trans
    (mul_le_mul_of_nonneg_right (Real.sqrt_le_sqrt energy_bound) (Real.sqrt_nonneg _))

end KAM.SignedLatticeDose

#print axioms KAM.SignedLatticeDose.support_energy_dual
#print axioms KAM.SignedLatticeDose.aligned_support_cost
#print axioms KAM.SignedLatticeDose.signed_dot_le_aligned_energy
#print axioms KAM.SignedLatticeDose.signed_grid_cosine_bound
