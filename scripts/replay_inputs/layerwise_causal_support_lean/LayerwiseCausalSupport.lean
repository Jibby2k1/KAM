import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Group.Finset.Piecewise
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Data.Finset.Card
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity

open scoped BigOperators
open Finset

namespace KAM.LayerwiseCausalSupport

variable {ι S : Type*}

/-- K/V visibility and access to the receiving row's own state are separate channels. -/
structure LayerMask (ι : Type*) where
  carry : ι → Bool
  key : ι → ι → Bool

/-- A duplicate self-edge is possible and still represents just one predecessor for support. -/
def Edge (m : LayerMask ι) (src dst : ι) : Prop :=
  (src = dst ∧ m.carry dst = true) ∨ m.key src dst = true

/-- Paths have exactly one edge per layer and may start at a nonzero depth. -/
def Reaches (mask : Nat → LayerMask ι) (start : Nat) (src : ι) : Nat → ι → Prop
  | 0, dst => src = dst
  | depth + 1, dst => ∃ p, Reaches mask start src depth p ∧ Edge (mask (start + depth)) p dst

/-- `none` marks a removed input. Each row update is a fixed deterministic function. -/
abbrev Cell (ι S : Type*) := Nat → ι → Option S → (ι → Option S) → S

def advance (m : LayerMask ι) (cell : Cell ι S) (layer : Nat) (x : ι → S) (dst : ι) : S :=
  cell layer dst (if m.carry dst then some (x dst) else none)
    (fun p => if m.key p dst then some (x p) else none)

def run (mask : Nat → LayerMask ι) (cell : Cell ι S) (start : Nat) (x : ι → S) : Nat → ι → S
  | 0 => x
  | depth + 1 => advance (mask (start + depth)) cell (start + depth) (run mask cell start x depth)

/-- The local independence premise examines only the permitted inputs. -/
theorem advance_agree_on_edges (m : LayerMask ι) (cell : Cell ι S) (layer : Nat)
    (x y : ι → S) (dst : ι) (same : ∀ p, Edge m p dst → x p = y p) :
    advance m cell layer x dst = advance m cell layer y dst := by
  unfold advance
  have own : (if m.carry dst then some (x dst) else none) =
      (if m.carry dst then some (y dst) else none) := by
    cases hc : m.carry dst
    · simp
    · simp [same dst (Or.inl ⟨rfl, hc⟩)]
  have keys : (fun p => if m.key p dst then some (x p) else none) =
      (fun p => if m.key p dst then some (y p) else none) := by
    funext p
    cases hk : m.key p dst
    · simp
    · simp [same p (Or.inr hk)]
  rw [own, keys]

/-- All ancestors suffice, even for nonlinear or non-injective cells. -/
theorem run_agree_on_ancestors (mask : Nat → LayerMask ι) (cell : Cell ι S) (start : Nat)
    (x y : ι → S) (depth : Nat) (dst : ι)
    (same : ∀ src, Reaches mask start src depth dst → x src = y src) :
    run mask cell start x depth dst = run mask cell start y depth dst := by
  induction depth generalizing dst with
  | zero => exact same dst rfl
  | succ d prior =>
      change advance (mask (start + d)) cell (start + d) (run mask cell start x d) dst =
        advance (mask (start + d)) cell (start + d) (run mask cell start y d) dst
      apply advance_agree_on_edges
      intro p edge
      exact prior p fun src path => same src ⟨p, path, edge⟩

/-- A one-row state intervention is unobservable at all non-descendants. -/
theorem singleton_unreachable_equal (mask : Nat → LayerMask ι) (cell : Cell ι S) (start : Nat)
    (x y : ι → S) (src dst : ι) (depth : Nat) (same : ∀ p, p ≠ src → x p = y p)
    (blocked : ¬ Reaches mask start src depth dst) :
    run mask cell start x depth dst = run mask cell start y depth dst := by
  apply run_agree_on_ancestors
  intro p path
  apply same
  intro he
  subst p
  exact blocked path

/-- Deleting edges cannot add structural paths. -/
theorem reach_mono (old new : Nat → LayerMask ι) (start : Nat) (src dst : ι) (depth : Nat)
    (subgraph : ∀ ℓ p q, Edge (new ℓ) p q → Edge (old ℓ) p q)
    (path : Reaches new start src depth dst) : Reaches old start src depth dst := by
  induction depth generalizing dst with
  | zero => exact path
  | succ d prior =>
      obtain ⟨p, pre, e⟩ := path
      exact ⟨p, prior p pre, subgraph _ _ _ e⟩

/-- Causal positions cannot carry a later edit to an earlier row. -/
theorem causal_reach_order [Preorder ι] (mask : Nat → LayerMask ι) (start : Nat)
    (src dst : ι) (depth : Nat) (keys : ∀ ℓ p q, (mask ℓ).key p q = true → p ≤ q)
    (path : Reaches mask start src depth dst) : src ≤ dst := by
  induction depth generalizing dst with
  | zero => exact le_of_eq path
  | succ d prior =>
      obtain ⟨p, pre, e⟩ := path
      refine (prior p pre).trans ?_
      rcases e with ⟨he, _⟩ | k
      · exact le_of_eq he
      · exact keys _ _ _ k

/-- A change to one receiving cell, including an internal residual-only ablation,
can propagate after that layer only along the preserved downstream edges. -/
theorem cell_replacement_locality (mask : Nat → LayerMask ι) (cell edited : Cell ι S)
    (ℓ : Nat) (x : ι → S) (edit sink : ι) (depth : Nat)
    (away : ∀ row, row ≠ edit → ∀ own keys, edited ℓ row own keys = cell ℓ row own keys)
    (blocked : ¬ Reaches mask (ℓ + 1) edit depth sink) :
    run mask cell (ℓ + 1) (advance (mask ℓ) edited ℓ x) depth sink =
      run mask cell (ℓ + 1) (advance (mask ℓ) cell ℓ x) depth sink := by
  apply singleton_unreachable_equal _ _ _ _ _ _ _ _ _ blocked
  intro row different
  exact away row different _ _

section Cut

variable [DecidableEq ι]

def cutCarry (m : LayerMask ι) (dst : ι) : LayerMask ι :=
  { m with carry := fun p => if p = dst then false else m.carry p }

def cutKey (m : LayerMask ι) (src dst : ι) : LayerMask ι :=
  { m with key := fun p q => if p = src ∧ q = dst then false else m.key p q }

/-- A carry cut preserves all K/V predecessors, including a possible self K/V. -/
theorem cut_carry_subgraph (m : LayerMask ι) (atRow p q : ι) :
    Edge (cutCarry m atRow) p q → Edge m p q := by
  intro e
  rcases e with ⟨same, opened⟩ | read
  · change (if q = atRow then false else m.carry q) = true at opened
    split at opened
    · contradiction
    · exact Or.inl ⟨same, opened⟩
  · exact Or.inr read

/-- A permitted self K/V path survives deletion of the parallel carry. -/
theorem self_key_survives_carry_cut (m : LayerMask ι) (row : ι)
    (read : m.key row row = true) : Edge (cutCarry m row) row row := Or.inr read

/-- A K/V edge cut preserves the local carry, including for a self edge. -/
theorem cut_key_subgraph (m : LayerMask ι) (src dst p q : ι) :
    Edge (cutKey m src dst) p q → Edge m p q := by
  intro e
  rcases e with carry | read
  · exact Or.inl carry
  · change (if p = src ∧ q = dst then false else m.key p q) = true at read
    split at read
    · contradiction
    · exact Or.inr read

/-- A permitted local carry survives deletion of the parallel self K/V path. -/
theorem carry_survives_self_key_cut (m : LayerMask ι) (row : ι)
    (own : m.carry row = true) : Edge (cutKey m row row) row row := Or.inl ⟨rfl, own⟩

/-- The first consequence of cutting a carry is confined to its receiving row. -/
theorem cut_carry_unchanged_elsewhere (m : LayerMask ι) (cell : Cell ι S) (ℓ : Nat)
    (x : ι → S) (edit row : ι) (away : row ≠ edit) :
    advance (cutCarry m edit) cell ℓ x row = advance m cell ℓ x row := by
  simp [advance, cutCarry, away]

/-- The first consequence of cutting a K/V input is also confined to its receiving row. -/
theorem cut_key_unchanged_elsewhere (m : LayerMask ι) (cell : Cell ι S) (ℓ : Nat)
    (x : ι → S) (src edit row : ι) (away : row ≠ edit) :
    advance (cutKey m src edit) cell ℓ x row = advance m cell ℓ x row := by
  simp [advance, cutKey, away]

/-- After the edited layer, keep the downstream mask fixed in both runs. -/
theorem carry_cut_locality (mask : Nat → LayerMask ι) (cell : Cell ι S) (ℓ : Nat) (x : ι → S)
    (edit sink : ι) (depth : Nat) (blocked : ¬ Reaches mask (ℓ + 1) edit depth sink) :
    run mask cell (ℓ + 1) (advance (cutCarry (mask ℓ) edit) cell ℓ x) depth sink =
      run mask cell (ℓ + 1) (advance (mask ℓ) cell ℓ x) depth sink :=
  singleton_unreachable_equal _ _ _ _ _ _ _ _
    (fun row away => cut_carry_unchanged_elsewhere _ _ _ _ _ row away) blocked

/-- The destination, rather than the donor, anchors the effect cone of a deleted K/V edge. -/
theorem key_cut_locality (mask : Nat → LayerMask ι) (cell : Cell ι S) (ℓ : Nat) (x : ι → S)
    (src edit sink : ι) (depth : Nat) (blocked : ¬ Reaches mask (ℓ + 1) edit depth sink) :
    run mask cell (ℓ + 1) (advance (cutKey (mask ℓ) src edit) cell ℓ x) depth sink =
      run mask cell (ℓ + 1) (advance (mask ℓ) cell ℓ x) depth sink :=
  singleton_unreachable_equal _ _ _ _ _ _ _ _
    (fun row away => cut_key_unchanged_elsewhere _ _ _ _ _ _ row away) blocked

end Cut

section Uniform

variable [Fintype ι] [DecidableEq ι]

omit [Fintype ι] [DecidableEq ι] in
/-- A genuine exponential softmax gives the stated uniform coefficient for every admitted key. -/
theorem constant_logit_softmax_weight (keys : Finset ι) (sharedLogit : ℝ)
    (nonempty : keys.Nonempty) :
    Real.exp sharedLogit / (∑ _p ∈ keys, Real.exp sharedLogit) = (keys.card : ℝ)⁻¹ := by
  have hcard : (keys.card : ℝ) ≠ 0 := by
    exact_mod_cast (Finset.card_ne_zero.mpr nonempty)
  have hExp := (Real.exp_pos sharedLogit).ne'
  rw [Finset.sum_const, nsmul_eq_mul]
  field_simp

/-- Constant equal logits give an exactly uniform attention average on a nonempty bank.
An empty bank contributes the zero value. This cell depends only on admitted values. -/
noncomputable def uniformCell : Cell ι ℝ := fun _ _ own keys =>
  own.getD 0 + ∑ p, (keys p).getD 0 / ((univ.filter fun q => (keys q).isSome).card : ℝ)

noncomputable def edgeWeight (m : LayerMask ι) (src dst : ι) : ℝ :=
  (if src = dst ∧ m.carry dst = true then 1 else 0) +
    (if m.key src dst then ((univ.filter fun p => m.key p dst = true).card : ℝ)⁻¹ else 0)

/-- Coefficients of both channels add if a row has both kinds of self-edge. -/
theorem edge_weight_nonnegative (m : LayerMask ι) (src dst : ι) : 0 ≤ edgeWeight m src dst := by
  unfold edgeWeight
  apply add_nonneg <;> split <;> positivity

theorem edge_weight_positive_iff (m : LayerMask ι) (src dst : ι) :
    0 < edgeWeight m src dst ↔ Edge m src dst := by
  change _ ↔ (src = dst ∧ m.carry dst = true) ∨ m.key src dst = true
  by_cases h : src = dst ∧ m.carry dst = true
  · have other : 0 ≤ (if m.key src dst then ((univ.filter fun p => m.key p dst = true).card : ℝ)⁻¹ else 0) := by
      split <;> positivity
    rw [edgeWeight, if_pos h]
    exact ⟨fun _ => Or.inl h, fun _ => add_pos_of_pos_of_nonneg zero_lt_one other⟩
  · by_cases ha : m.key src dst = true
    · have hc : 0 < (univ.filter fun p => m.key p dst = true).card :=
        Finset.card_pos.mpr ⟨src, by simp [ha]⟩
      have nn : 0 < ((univ.filter fun p => m.key p dst = true).card : ℝ) := by exact_mod_cast hc
      simp [edgeWeight, h, ha, inv_pos.mpr nn]
    · simp [edgeWeight, h, ha]

/-- The cell is exactly sparse nonnegative linear transport in this witness. -/
theorem advance_uniform_eq_transport (m : LayerMask ι) (t : Nat) (x : ι → ℝ) (dst : ι) :
    advance m uniformCell t x dst = ∑ p, edgeWeight m p dst * x p := by
  have hfilter : (univ.filter fun p => (if m.key p dst then some (x p) else none).isSome) =
      (univ.filter fun p => m.key p dst = true) := by
    ext p
    cases hk : m.key p dst <;> simp [hk]
  unfold advance uniformCell
  rw [hfilter]
  simp only [edgeWeight, add_mul, Finset.sum_add_distrib]
  congr 1
  · have h : ∀ p, (if p = dst ∧ m.carry dst = true then (1 : ℝ) else 0) * x p =
        if p = dst then (if m.carry dst then some (x dst) else none).getD 0 else 0 := by
        intro p
        by_cases he : p = dst
        · subst p
          cases hc : m.carry dst <;> simp
        · simp [he]
    simp only [h, Finset.sum_ite_eq', mem_univ, if_true]
  · refine Finset.sum_congr rfl fun p _ => ?_
    cases hk : m.key p dst <;> simp [div_eq_mul_inv, mul_comm]

/-- A unit pulse is supported only at its designated source row. -/
noncomputable def pulse (src : ι) : ι → ℝ := fun p => if src = p then 1 else 0

theorem uniform_pulse_nonnegative (mask : Nat → LayerMask ι) (start : Nat) (src dst : ι) (depth : Nat) :
    0 ≤ run mask uniformCell start (pulse src) depth dst := by
  induction depth generalizing dst with
  | zero =>
      change 0 ≤ pulse src dst
      unfold pulse
      split <;> positivity
  | succ d prior =>
      change 0 ≤ advance _ _ _ _ _
      rw [advance_uniform_eq_transport]
      exact Finset.sum_nonneg fun p _ => mul_nonneg (edge_weight_nonnegative _ _ _) (prior p)

/-- Strict positivity is equivalent to a path in the uniform-attention witness. -/
theorem uniform_pulse_positive_iff_reaches (mask : Nat → LayerMask ι) (start : Nat)
    (src dst : ι) (depth : Nat) :
    0 < run mask uniformCell start (pulse src) depth dst ↔ Reaches mask start src depth dst := by
  induction depth generalizing dst with
  | zero =>
      change 0 < pulse src dst ↔ src = dst
      by_cases e : src = dst <;> simp [pulse, e]
  | succ d prior =>
      change 0 < advance (mask (start + d)) uniformCell (start + d)
        (run mask uniformCell start (pulse src) d) dst ↔ _
      rw [advance_uniform_eq_transport, Finset.sum_pos_iff_of_nonneg]
      · change (∃ p ∈ univ, 0 < edgeWeight (mask (start + d)) p dst *
          run mask uniformCell start (pulse src) d p) ↔
          ∃ p, Reaches mask start src d p ∧ Edge (mask (start + d)) p dst
        simp only [Finset.mem_univ, true_and]
        refine exists_congr fun p => ?_
        rw [mul_pos_iff, edge_weight_positive_iff, prior p]
        constructor
        · rintro (⟨e, path⟩ | ⟨neg, _⟩)
          · exact ⟨path, e⟩
          · exact (not_lt_of_ge (edge_weight_nonnegative _ _ _) neg).elim
        · rintro ⟨path, e⟩
          exact Or.inl ⟨e, path⟩
      · exact fun p _ => mul_nonneg (edge_weight_nonnegative _ _ _) (uniform_pulse_nonnegative _ _ _ _ _)

/-- The zero input remains zero, so positive propagation is a genuine edit effect. -/
theorem uniform_zero_run (mask : Nat → LayerMask ι) (start : Nat) (dst : ι) (depth : Nat) :
    run mask uniformCell start (fun _ => (0 : ℝ)) depth dst = 0 := by
  induction depth generalizing dst with
  | zero => rfl
  | succ d prior =>
      change advance _ _ _ _ _ = 0
      rw [advance_uniform_eq_transport]
      simp [prior]

/-- Exact support means existence of an effect in this witness, with one common cell for all paths. -/
theorem uniform_edit_detectable_iff_reaches (mask : Nat → LayerMask ι) (start : Nat)
    (src dst : ι) (depth : Nat) :
    run mask uniformCell start (pulse src) depth dst ≠ run mask uniformCell start (fun _ => 0) depth dst
      ↔ Reaches mask start src depth dst := by
  rw [uniform_zero_run, ← uniform_pulse_positive_iff_reaches]
  constructor
  · intro ne
    exact lt_of_le_of_ne (uniform_pulse_nonnegative _ _ _ _ _) ne.symm
  · intro hp
    exact hp.ne.symm

/-- Reachability characterizes exactly when any admissible scalar cell could detect the edit. -/
theorem structural_support_iff_detectable (mask : Nat → LayerMask ι) (start : Nat)
    (src dst : ι) (depth : Nat) :
    Reaches mask start src depth dst ↔ ∃ (cell : Cell ι ℝ) (x y : ι → ℝ),
      (∀ p, p ≠ src → x p = y p) ∧ run mask cell start x depth dst ≠ run mask cell start y depth dst := by
  constructor
  · intro path
    refine ⟨uniformCell, pulse src, fun _ => 0, ?_, (uniform_edit_detectable_iff_reaches _ _ _ _ _).2 path⟩
    intro p away
    simp [pulse, Ne.symm away]
  · rintro ⟨cell, x, y, same, effect⟩
    by_contra blocked
    exact effect (singleton_unreachable_equal _ cell _ x y _ _ _ same blocked)

end Uniform

namespace Relay

/-- Layer 0 reads 0→1. Layer 1 originally reads both 0 and 1 into row 2. -/
def before (layer : Nat) : LayerMask (Fin 3) where
  carry := fun _ => true
  key src dst := if layer = 0 then decide (src = 0 ∧ dst = 1)
    else decide ((src = 0 ∨ src = 1) ∧ dst = 2)

def after (layer : Nat) : LayerMask (Fin 3) :=
  if layer = 1 then cutKey (before layer) 0 2 else before layer

/-- The final direct read was present and is actually deleted. The two-hop path still exists. -/
theorem final_direct_cut_retains_relay :
    (before 1).key 0 2 = true ∧ (after 1).key 0 2 = false ∧ Reaches after 0 0 2 2 := by
  refine ⟨by decide, by decide, 1, ⟨0, rfl, Or.inr ?_⟩, Or.inr ?_⟩ <;> decide

/-- The direct-edge intervention does not isolate the source in the uniform witness. -/
theorem final_direct_cut_still_detectable :
    0 < run after uniformCell 0 (pulse (0 : Fin 3)) 2 2 :=
  (uniform_pulse_positive_iff_reaches _ _ _ _ _).2 final_direct_cut_retains_relay.2.2

end Relay

end KAM.LayerwiseCausalSupport
