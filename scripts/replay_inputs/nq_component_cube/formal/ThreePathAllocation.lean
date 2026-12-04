import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring

/-!
A fixed crossed intervention compares three binary coordinates: host context,
pre-add residual row, and adapter write. Scores at crossed states eventually
come from ordinary downstream model evaluation. These are identities of the
eight resulting real numbers.
-/

namespace KAM.ThreePathAllocation

/-- A single declared table of intervention scores, in host, residual and wire order. -/
structure Cube where
  score : Bool → Bool → Bool → ℝ

namespace Cube

def total (c : Cube) : ℝ := c.score true true true - c.score false false false

noncomputable def host (c : Cube) : ℝ :=
  (c.score true false false - c.score false false false) / 3 +
  (c.score true true false - c.score false true false) / 6 +
  (c.score true false true - c.score false false true) / 6 +
  (c.score true true true - c.score false true true) / 3

noncomputable def residual (c : Cube) : ℝ :=
  (c.score false true false - c.score false false false) / 3 +
  (c.score true true false - c.score true false false) / 6 +
  (c.score false true true - c.score false false true) / 6 +
  (c.score true true true - c.score true false true) / 3

noncomputable def adapter (c : Cube) : ℝ :=
  (c.score false false true - c.score false false false) / 3 +
  (c.score true false true - c.score true false false) / 6 +
  (c.score false true true - c.score false true false) / 6 +
  (c.score true true true - c.score true true false) / 3

/-- Any context, residual and adapter allocation exactly adds to the diagonal contrast. -/
theorem allocations_sum (c : Cube) : c.host + c.residual + c.adapter = c.total := by
  unfold host residual adapter total
  ring

/-- An adapter whose swap never changes the score has zero allocated effect. -/
theorem adapter_dummy (c : Cube) (h : ∀ a b, c.score a b true = c.score a b false) :
    c.adapter = 0 := by
  unfold adapter
  simp only [h false false, h true false, h false true, h true true]
  ring

def adapter_alone (c : Cube) : ℝ := c.score false false true - c.score false false false

def host_adapter_interaction (c : Cube) : ℝ :=
  c.score true false true - c.score true false false - c.score false false true +
    c.score false false false

def residual_adapter_interaction (c : Cube) : ℝ :=
  c.score false true true - c.score false true false - c.score false false true +
    c.score false false false

def three_way_interaction (c : Cube) : ℝ :=
  c.score true true true - c.score true true false - c.score true false true -
    c.score false true true + c.score true false false + c.score false true false +
    c.score false false true - c.score false false false

/-- The fixed convention adds half of each adapter two-way interaction and a
third of the three-way interaction to its isolated change. -/
theorem adapter_interaction_allocation (c : Cube) :
    c.adapter = c.adapter_alone + c.host_adapter_interaction / 2 +
      c.residual_adapter_interaction / 2 + c.three_way_interaction / 3 := by
  unfold adapter adapter_alone host_adapter_interaction residual_adapter_interaction three_way_interaction
  ring

/-- Additive score table for a free baseline and three coordinate differences. -/
def additive (base h x u : ℝ) : Cube :=
  ⟨fun a b d => base + (if a then h else 0) + (if b then x else 0) + if d then u else 0⟩

/-- The two stock scores alone identify only the sum. Every triplet with that
sum can arise from a valid score table, even if the table is additive. -/
theorem stocks_allow_any_allocation (base top h x u : ℝ) (sum : h + x + u = top - base) :
    ∃ c : Cube,
      c.score false false false = base ∧ c.score true true true = top ∧
      c.host = h ∧ c.residual = x ∧ c.adapter = u := by
  refine ⟨additive base h x u, ?_, ?_, ?_, ?_, ?_⟩
  · simp [additive]
  · simp only [additive, if_true]
    calc
      base + h + x + u = (h + x + u) + base := by ring
      _ = (top - base) + base := congrArg (· + base) sum
      _ = top := sub_add_cancel top base
  · simp [host, additive]
    ring
  · simp [residual, additive]
    ring
  · simp [adapter, additive]
    ring

end Cube
end KAM.ThreePathAllocation

#print axioms KAM.ThreePathAllocation.Cube.allocations_sum
#print axioms KAM.ThreePathAllocation.Cube.adapter_dummy
#print axioms KAM.ThreePathAllocation.Cube.adapter_interaction_allocation
#print axioms KAM.ThreePathAllocation.Cube.stocks_allow_any_allocation
