import Mathlib.Logic.Basic

/-!
## Position reach after an intervention

An allowed dependency means a layer may use a particular incoming position.
If no sequence of such dependencies connects the edited position to the
readout position, the edit cannot change that readout for any local layer
functions. A separate Boolean construction shows why the presence of a path
is a statement of possibility before measuring a particular model.
-/

namespace KAM.DecoderCausalReach

variable {I A : Type*}

/-- Position sets may change position each stage. Edges point from input to output. -/
def Reach (edges : ℕ → I → I → Prop) (source : I) : ℕ → I → Prop
  | 0, position => position = source
  | n + 1, position => ∃ incoming, edges n incoming position ∧ Reach edges source n incoming

/-- The state after a fixed depth of the supplied transition functions. -/
def Iterate (steps : ℕ → (I → A) → I → A) (initial : I → A) : ℕ → I → A
  | 0 => initial
  | n + 1 => steps n (Iterate steps initial n)

/-- A transition is determined by the incoming positions listed for that row. -/
def Respects (steps : ℕ → (I → A) → I → A) (edges : ℕ → I → I → Prop) : Prop :=
  ∀ n position x y, (∀ incoming, edges n incoming position → x incoming = y incoming) →
    steps n x position = steps n y position

/-- Two initial states agreeing off the intervention site agree everywhere it
cannot reach through the declared transitions. -/
theorem equal_outside_reach (steps : ℕ → (I → A) → I → A) (edges : ℕ → I → I → Prop)
    (causal : Respects steps edges) (x y : I → A) (source : I)
    (same_elsewhere : ∀ i, i ≠ source → x i = y i) (depth : ℕ) :
    ∀ position, ¬Reach edges source depth position → Iterate steps x depth position = Iterate steps y depth position := by
  induction depth with
  | zero => exact same_elsewhere
  | succ n ih =>
      intro position unreachable
      change steps n (Iterate steps x n) position = steps n (Iterate steps y n) position
      apply causal
      intro incoming edge
      apply ih incoming
      intro prior
      exact unreachable ⟨incoming, edge, prior⟩

/-- A remaining suffix of position-wise maps cannot carry an edit to another row. -/
theorem pointwise_suffix_no_cross_position (steps : ℕ → (I → A) → I → A)
    (pointwise : ∀ n position (x y : I → A), x position = y position → steps n x position = steps n y position)
    (x y : I → A) (source readout : I) (different : readout ≠ source)
    (same_elsewhere : ∀ i, i ≠ source → x i = y i) (depth : ℕ) :
    Iterate steps x depth readout = Iterate steps y depth readout := by
  induction depth with
  | zero => exact same_elsewhere readout different
  | succ n ih => exact pointwise n readout _ _ ih

/-- The Boolean reachability computation uses only declared incoming positions. -/
def PropStep (edges : ℕ → I → I → Prop) (n : ℕ) (x : I → Prop) (position : I) : Prop :=
  ∃ incoming, edges n incoming position ∧ x incoming

/-- Dependency edges are sufficient for some computation to use a reachable
position. This model implements logical OR over the listed predecessors. -/
theorem prop_step_respects (edges : ℕ → I → I → Prop) : Respects (PropStep edges) edges := by
  intro n position x y equal_here
  apply propext
  constructor
  · rintro ⟨incoming, edge, seen⟩
    exact ⟨incoming, edge, (equal_here incoming edge) ▸ seen⟩
  · rintro ⟨incoming, edge, seen⟩
    exact ⟨incoming, edge, (equal_here incoming edge).symm ▸ seen⟩

/-- This one local computation reports exactly whether the source can reach
its output position. -/
theorem prop_step_reaches (edges : ℕ → I → I → Prop) (source : I) (depth : ℕ) :
    ∀ position, Iterate (PropStep edges) (fun i => i = source) depth position ↔ Reach edges source depth position := by
  induction depth with
  | zero => intro position; rfl
  | succ n ih =>
      intro position
      change (∃ incoming, edges n incoming position ∧ Iterate (PropStep edges) (fun i => i = source) n incoming) ↔
        (∃ incoming, edges n incoming position ∧ Reach edges source n incoming)
      constructor
      · rintro ⟨incoming, edge, reached⟩
        exact ⟨incoming, edge, (ih incoming).mp reached⟩
      · rintro ⟨incoming, edge, reached⟩
        exact ⟨incoming, edge, (ih incoming).mpr reached⟩

/-- Some allowed local computation uses every reachable source position. -/
theorem reachable_edit_can_change (edges : ℕ → I → I → Prop) (source readout : I)
    (depth : ℕ) (path : Reach edges source depth readout) :
    ∃ (steps : ℕ → (I → Prop) → I → Prop) (x y : I → Prop),
      Respects steps edges ∧ (∀ i, i ≠ source → x i = y i) ∧
      Iterate steps x depth readout ≠ Iterate steps y depth readout := by
  refine ⟨PropStep edges, (fun i => i = source), (fun _ => False),
    prop_step_respects edges, ?_, ?_⟩
  · intro i different
    exact propext ⟨different, False.elim⟩
  · have activate := (prop_step_reaches edges source depth readout).mpr path
    have inactive : ∀ n position, ¬Iterate (PropStep edges) (fun _ => False) n position := by
      intro n
      induction n with
      | zero => intro position contradiction; exact contradiction
      | succ n ih =>
          intro position changed
          rcases changed with ⟨incoming, _, seen⟩
          exact ih incoming seen
    intro agrees
    exact inactive depth readout (agrees ▸ activate)

end KAM.DecoderCausalReach

#print axioms KAM.DecoderCausalReach.equal_outside_reach
#print axioms KAM.DecoderCausalReach.pointwise_suffix_no_cross_position
#print axioms KAM.DecoderCausalReach.prop_step_respects
#print axioms KAM.DecoderCausalReach.prop_step_reaches
#print axioms KAM.DecoderCausalReach.reachable_edit_can_change
