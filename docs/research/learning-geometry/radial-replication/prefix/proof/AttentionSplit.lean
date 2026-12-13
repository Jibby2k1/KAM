import Mathlib.Analysis.Normed.Module.Basic
import Mathlib.Tactic.Module

/-!
One fixed attention row. Values can be vectors in any real normed space.
The two disjoint finite sets index all unmasked keys in the row.
-/
namespace AttentionSplit

variable {ι V : Type*} [DecidableEq ι] [NormedAddCommGroup V] [NormedSpace ℝ V]

def mass (s : Finset ι) (w : ι → ℝ) : ℝ := ∑ i ∈ s, w i

def out (s : Finset ι) (w : ι → ℝ) (v : ι → V) : V := ∑ i ∈ s, w i • v i

/-- The zero-mass convention is zero. -/
noncomputable def avg (s : Finset ι) (w : ι → ℝ) (v : ι → V) : V :=
  (mass s w)⁻¹ • out s w v

def blend (p : ℝ) (x y : V) : V := x + p • (y - x)

variable (s a b : Finset ι) (w : ι → ℝ) (v : ι → V)
variable (p q : ℝ) (x y z u : V)

omit [DecidableEq ι] in
theorem recover (hw : ∀ i ∈ s, 0 ≤ w i) :
    mass s w • avg s w v = out s w v := by
  unfold avg
  by_cases h : mass s w = 0
  · have hz := (Finset.sum_eq_zero_iff_of_nonneg hw).mp h
    rw [h, zero_smul]
    exact (Finset.sum_eq_zero (fun i hi => by rw [hz i hi, zero_smul])).symm
  · exact smul_inv_smul₀ h _

theorem mass_bounds (h : Disjoint a b) (hw : ∀ i ∈ a ∪ b, 0 ≤ w i)
    (hn : mass (a ∪ b) w = 1) : 0 ≤ mass b w ∧ mass b w ≤ 1 := by
  have ha : 0 ≤ mass a w := Finset.sum_nonneg fun i hi => hw i (Finset.mem_union_left b hi)
  refine ⟨Finset.sum_nonneg fun i hi => hw i (Finset.mem_union_right a hi), ?_⟩
  unfold mass at hn
  rw [Finset.sum_union h] at hn
  exact (le_add_of_nonneg_left ha).trans_eq hn

theorem decompose (h : Disjoint a b) (hw : ∀ i ∈ a ∪ b, 0 ≤ w i)
    (hn : mass (a ∪ b) w = 1) :
    out (a ∪ b) w v = blend (mass b w) (avg a w v) (avg b w v) := by
  have ha : mass a w = 1 - mass b w := by
    unfold mass at *
    exact eq_sub_of_add_eq ((Finset.sum_union h).symm.trans hn)
  have split : out (a ∪ b) w v = out a w v + out b w v := Finset.sum_union h
  rw [split, ← recover a w v (fun i hi => hw i (Finset.mem_union_left b hi)),
    ← recover b w v (fun i hi => hw i (Finset.mem_union_right a hi)), ha]
  unfold blend
  module

theorem constant_values :
    out s w (fun _ => z) = mass s w • z := by
  induction s using Finset.induction_on with
  | empty => simp [out, mass]
  | @insert i s hi ih =>
    unfold out mass at *
    rw [Finset.sum_insert hi, Finset.sum_insert hi, ih, add_smul]

/-- Replace every distant value by z. Keep the original attention weights. -/
def patch (b : Finset ι) (v : ι → V) (z : V) (i : ι) : V :=
  if i ∈ b then z else v i

theorem patch_effect (h : Disjoint a b) (hb : ∀ i ∈ b, 0 ≤ w i) :
    out (a ∪ b) w (patch b v z) - out (a ∪ b) w v = mass b w • (z - avg b w v) := by
  have unchanged : out a w (patch b v z) = out a w v :=
    Finset.sum_congr rfl fun i hi => by simp [patch, Finset.disjoint_left.mp h hi]
  have replaced : out b w (patch b v z) = out b w (fun _ => z) :=
    Finset.sum_congr rfl fun i hi => by simp [patch, hi]
  have split (f : ι → V) : out (a ∪ b) w f = out a w f + out b w f := Finset.sum_union h
  rw [split, split v, unchanged, replaced, constant_values, add_sub_add_left_eq_sub,
    smul_sub, recover b w v hb]

theorem patch_size (h : Disjoint a b) (hb : ∀ i ∈ b, 0 ≤ w i) :
    ‖out (a ∪ b) w (patch b v z) - out (a ∪ b) w v‖ = mass b w * ‖z - avg b w v‖ := by
  rw [patch_effect a b w v z h hb, norm_smul, Real.norm_of_nonneg (show 0 ≤ mass b w from Finset.sum_nonneg hb)]

theorem same_mean (h : Disjoint a b) (hb : ∀ i ∈ b, 0 ≤ w i) :
    out (a ∪ b) w (patch b v (avg b w v)) = out (a ∪ b) w v := by
  apply sub_eq_zero.mp
  rw [patch_effect a b w v _ h hb, sub_self, smul_zero]

theorem zero_mass (h : Disjoint a b) (hb : ∀ i ∈ b, 0 ≤ w i) (hz : mass b w = 0) :
    out (a ∪ b) w (patch b v z) = out (a ∪ b) w v := by
  apply sub_eq_zero.mp
  rw [patch_effect a b w v z h hb, hz, zero_smul]

theorem replace_by_near (h : Disjoint a b) (hw : ∀ i ∈ a ∪ b, 0 ≤ w i)
    (hn : mass (a ∪ b) w = 1) :
    out (a ∪ b) w (patch b v (avg a w v)) = avg a w v := by
  have e := patch_effect a b w v (avg a w v) h (fun i hi => hw i (Finset.mem_union_right a hi))
  rw [decompose a b w v h hw hn] at e
  rw [sub_eq_iff_eq_add.mp e]
  unfold blend
  module

/-- Swap changes in near mean, distant mean and mass, in that order. -/
theorem joint_change :
    blend q u z - blend p x y =
      (1 - p) • (u - x) + p • (z - y) + (q - p) • (z - u) := by
  unfold blend
  module

theorem mass_effect : blend q x y - blend p x y = (q - p) • (y - x) := by
  unfold blend
  module

/-- Hold all other heads fixed. Any linear readout of this head transmits
exactly its projected displacement. -/
theorem projected_effect {W : Type*} [AddCommGroup W] [Module ℝ W] (f : V →ₗ[ℝ] W)
    (h : Disjoint a b) (hb : ∀ i ∈ b, 0 ≤ w i) :
    f (out (a ∪ b) w (patch b v z)) - f (out (a ∪ b) w v) =
      mass b w • (f z - f (avg b w v)) := by
  rw [← map_sub, patch_effect a b w v z h hb, map_smul, map_sub]

end AttentionSplit
#print axioms AttentionSplit.recover
#print axioms AttentionSplit.mass_bounds
#print axioms AttentionSplit.decompose
#print axioms AttentionSplit.constant_values
#print axioms AttentionSplit.patch_effect
#print axioms AttentionSplit.patch_size
#print axioms AttentionSplit.same_mean
#print axioms AttentionSplit.zero_mass
#print axioms AttentionSplit.replace_by_near
#print axioms AttentionSplit.joint_change
#print axioms AttentionSplit.mass_effect
#print axioms AttentionSplit.projected_effect
