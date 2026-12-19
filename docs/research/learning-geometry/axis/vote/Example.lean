import Variance

open Equiv Finset Routing
noncomputable section
namespace Donor.Example

/-- Two queries with opposite truths. Each has one yes and one no donor. -/
def yes (i : Fin 2) : ℝ := if i = 0 then 1 else 0
def support (i : Fin 2) : ℝ := if i = 0 then 9/10 else 4/5
def weight (i j : Fin 2) : ℝ := if j = 0 then support i else 1 - support i
def pooled := avg yes
def routed (i : Fin 2) := forecast yes (weight i) (Equiv.refl (Fin 2))

theorem valid (i : Fin 2) :
    binary (yes i) ∧ (∀ j, 0 < weight i j) ∧ ∑ j, weight i j = 1 := by
  refine ⟨?_, ?_, ?_⟩
  · unfold yes
    split <;> simp [binary]
  · intro j
    by_cases h : j = 0 <;> by_cases e : i = 0 <;>
      norm_num [weight, support, h, e]
  · simp [weight, Fin.sum_univ_two]

theorem pooled_half : pooled = 1/2 := by
  norm_num [pooled, avg, yes, Fin.sum_univ_two]

theorem routed_equation (i : Fin 2) : routed i = support i := by
  simp [routed, forecast, weight, yes]

theorem agreement_gain :
    avg (fun i => agree (yes i) (routed i)) - avg (fun i => agree (yes i) pooled) = 1/20 := by
  norm_num [avg, agree, routed_equation, support, yes, pooled_half, Fin.sum_univ_two]

theorem spread_cost :
    spread pooled - avg (fun i => spread (routed i)) = 1/8 := by
  norm_num [avg, spread, routed_equation, support, pooled_half, Fin.sum_univ_two]

theorem brier_cost :
    avg (fun i => loss (yes i) (routed i)) - avg (fun i => loss (yes i) pooled) = 3/40 := by
  norm_num [avg, loss, routed_equation, support, yes, pooled_half, Fin.sum_univ_two]

theorem reversal :
    avg (fun i => agree (yes i) pooled) < avg (fun i => agree (yes i) (routed i)) ∧
    avg (fun i => loss (yes i) pooled) < avg (fun i => loss (yes i) (routed i)) := by
  constructor
  · rw [← sub_pos, agreement_gain]
    norm_num
  · rw [← sub_pos, brier_cost]
    norm_num

end Donor.Example
#print axioms Donor.Example.valid
#print axioms Donor.Example.pooled_half
#print axioms Donor.Example.routed_equation
#print axioms Donor.Example.agreement_gain
#print axioms Donor.Example.spread_cost
#print axioms Donor.Example.brier_cost
#print axioms Donor.Example.reversal
