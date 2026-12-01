import Mathlib.Data.Fin.Basic

/-! Structural noninterference for a sequence model with a fixed key mask. -/

namespace KAM.MaskedKeyIsolation

abbrev Sequence (Index Value : Type) := Index → Value

variable {Index Value : Type}

/-- Agreement on the tokens that remain visible to the readout. -/
def AgreeOn (visible : Index → Prop) (x y : Sequence Index Value) : Prop :=
  ∀ i, visible i → x i = y i

/-- A layer only reads from the predecessor indices declared for each output. -/
def Local
    (parents : Index → Index → Prop)
    (layer : Sequence Index Value → Sequence Index Value) : Prop :=
  ∀ x y i, (∀ j, parents i j → x j = y j) → layer x i = layer y i

/-- Visible states only depend on visible predecessor states. -/
def Closed (visible : Index → Prop) (parents : Index → Index → Prop) : Prop :=
  ∀ i j, visible i → parents i j → visible j

theorem one_layer_preservation
    {visible : Index → Prop} {parents : Index → Index → Prop}
    {layer : Sequence Index Value → Sequence Index Value}
    (locality : Local parents layer) (closed : Closed visible parents)
    {x y : Sequence Index Value} (agree : AgreeOn visible x y) :
    AgreeOn visible (layer x) (layer y) := by
  intro i hi
  exact locality x y i (fun j hj => agree j (closed i j hi hj))

/-- Pointwise paths may read their own state. Cross-token paths read only visible keys. -/
def Masked (visible : Index → Prop) (allowed : Index → Index → Prop)
    (query key : Index) : Prop :=
  query = key ∨ (visible key ∧ allowed query key)

theorem masked_predecessors_closed (visible : Index → Prop)
    (allowed : Index → Index → Prop) :
    Closed visible (Masked visible allowed) := by
  intro i j hi hj
  rcases hj with same | ⟨keyVisible, _⟩
  · exact same ▸ hi
  · exact keyVisible

def stack (layers : ℕ → Sequence Index Value → Sequence Index Value) :
    ℕ → Sequence Index Value → Sequence Index Value
  | 0, x => x
  | n + 1, x => layers n (stack layers n x)

theorem stack_preservation
    {visible : Index → Prop}
    {parents : ℕ → Index → Index → Prop}
    {layers : ℕ → Sequence Index Value → Sequence Index Value}
    (locality : ∀ n, Local (parents n) (layers n))
    (closed : ∀ n, Closed visible (parents n))
    {x y : Sequence Index Value} (agree : AgreeOn visible x y) (depth : ℕ) :
    AgreeOn visible (stack layers depth x) (stack layers depth y) := by
  induction depth with
  | zero => exact agree
  | succ n ih => exact one_layer_preservation (locality n) (closed n) ih

theorem masked_stack_readout_eq
    {visible : Index → Prop}
    {allowed : ℕ → Index → Index → Prop}
    {layers : ℕ → Sequence Index Value → Sequence Index Value}
    (locality : ∀ n, Local (Masked visible (allowed n)) (layers n))
    {x y : Sequence Index Value} (agree : AgreeOn visible x y)
    (depth : ℕ) {i : Index} (readout_visible : visible i) :
    stack layers depth x i = stack layers depth y i :=
  stack_preservation locality
    (fun n => masked_predecessors_closed visible (allowed n)) agree depth i readout_visible

/-- The first layer leaks input 0 into visible relay 1. The final reads relay 1. -/
def leak (layer : ℕ) (x : Sequence (Fin 3) ℕ) (i : Fin 3) : ℕ :=
  if layer = 0 then
    if i = 1 then x 0 else x i
  else
    if i = 2 then x 1 else x i

theorem final_leak_layer_respects_visible_keys :
    Local (Masked (fun i : Fin 3 => i ≠ 0) (fun _ _ => True)) (leak 1) := by
  intro x y i agree
  by_cases h : i = 2
  · have relay : Masked (fun i : Fin 3 => i ≠ 0) (fun _ _ => True) i 1 :=
      Or.inr ⟨by decide, trivial⟩
    simpa [leak, h] using agree 1 relay
  · simpa [leak, h] using agree i (Or.inl rfl)

theorem final_only_mask_can_change_the_readout :
    let x : Sequence (Fin 3) ℕ := fun _ => 0
    let y : Sequence (Fin 3) ℕ := fun i => if i = 0 then 1 else 0
    AgreeOn (fun i => i ≠ 0) x y ∧
      stack leak 2 x 2 = 0 ∧ stack leak 2 y 2 = 1 := by
  dsimp
  refine ⟨?_, ?_, ?_⟩
  · intro i hi
    simp [hi]
  · decide
  · decide

end KAM.MaskedKeyIsolation
