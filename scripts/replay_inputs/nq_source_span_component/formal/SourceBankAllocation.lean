import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring

/-!
Evaluate two sources of a post-add residual bank while holding the remainder
of one host fixed. The two axes are the pre-add residual and adapter write.
In every host, false codes the removed prompt's component and true the sham
prompt's component. The score is the verified terminal scalar.
-/

namespace KAM.SourceBankAllocation

abbrev Table := Bool → Bool → ℝ

def stock (y : Table) : ℝ := y true true - y false false
def adapterLowResidual (y : Table) : ℝ := y false true - y false false
def adapterHighResidual (y : Table) : ℝ := y true true - y true false
def interaction (y : Table) : ℝ :=
  y true true - y true false - y false true + y false false

noncomputable def residualAllocation (y : Table) : ℝ :=
  ((y true false - y false false) + (y true true - y false true)) / 2

noncomputable def adapterAllocation (y : Table) : ℝ :=
  (adapterLowResidual y + adapterHighResidual y) / 2

/-- The allocations average the two orders of changing the components. -/
theorem sums_to_diagonal (y : Table) : residualAllocation y + adapterAllocation y = stock y := by
  unfold residualAllocation adapterAllocation adapterLowResidual adapterHighResidual stock
  ring

theorem adapter_interaction_difference (y : Table) :
    adapterHighResidual y - adapterLowResidual y = interaction y := by
  unfold adapterHighResidual adapterLowResidual interaction
  ring

/-- Opposite hosts are averaged after orienting each toward a sham-minus-removed contrast. -/
theorem two_host_transport (removed sham : Table) :
    (residualAllocation removed + residualAllocation sham) / 2 +
    (adapterAllocation removed + adapterAllocation sham) / 2 =
    (stock removed + stock sham) / 2 := by
  calc
    _ = ((residualAllocation removed + adapterAllocation removed) +
      (residualAllocation sham + adapterAllocation sham)) / 2 := by ring
    _ = _ := by rw [sums_to_diagonal, sums_to_diagonal]

/-- A zero averaged component allocation can hide opposite conditional effects. -/
theorem zero_allocation_opposite_edges (a : ℝ) :
    ∃ y : Table, adapterAllocation y = 0 ∧ adapterLowResidual y = -a ∧ adapterHighResidual y = a := by
  refine ⟨fun x u => if u then (if x then a else -a) else 0, ?_, ?_, ?_⟩
  · simp [adapterAllocation, adapterLowResidual, adapterHighResidual]
  · simp [adapterLowResidual]
  · simp [adapterHighResidual]

/-- Even with no acquisition effect in the low residual, the same adapter
write can be necessary in the high residual. -/
theorem high_only_adapter_effect (a : ℝ) :
    ∃ y : Table, adapterLowResidual y = 0 ∧ adapterHighResidual y = a ∧ interaction y = a := by
  refine ⟨fun x u => if x && u then a else 0, ?_, ?_, ?_⟩ <;>
    simp [adapterLowResidual, adapterHighResidual, interaction]

end KAM.SourceBankAllocation

#print axioms KAM.SourceBankAllocation.sums_to_diagonal
#print axioms KAM.SourceBankAllocation.adapter_interaction_difference
#print axioms KAM.SourceBankAllocation.two_host_transport
#print axioms KAM.SourceBankAllocation.zero_allocation_opposite_edges
#print axioms KAM.SourceBankAllocation.high_only_adapter_effect
