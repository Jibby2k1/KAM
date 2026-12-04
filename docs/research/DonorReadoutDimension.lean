import Mathlib.Data.Fintype.Card
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring

/-!
## What counting distinct donor answers can identify

Fix the recipient context. If decoding is deterministic and exact, donors
with different required labels must supply different codes. This constrains
the number of distinguishable code values. It does not lower-bound real
coordinate dimension by the number of labels.

A codebook of distinct real numbers has a one-coordinate affine readout:
class `j` gets score `2 * c j * z - (c j)^2`. At the intended code `c i`,
its gap over every other class is exactly the squared code separation.
The construction is over exact reals and asserts neither finite-precision
capacity nor transfer of a code or decoder to a different context.
-/

namespace KAM.DonorReadoutDimension

universe u v w x

/-- At a fixed context, equal encodings of two donors force equal required
labels under any deterministic decoder that is correct on those donors. -/
theorem same_code_forces_same_label
    {Context : Type u} {Donor : Type v} {Signal : Type w} {Label : Type x}
    (encode : Context → Donor → Signal) (decode : Context → Signal → Label)
    (context : Context) (label : Donor → Label) (left right : Donor)
    (correctLeft : decode context (encode context left) = label left)
    (correctRight : decode context (encode context right) = label right)
    (equalCode : encode context left = encode context right) : label left = label right := by
  calc
    label left = decode context (encode context left) := correctLeft.symm
    _ = decode context (encode context right) := congrArg (decode context) equalCode
    _ = label right := correctRight

/-- Distinct required labels need distinct codes even if multiple donor
identities share a label. -/
theorem distinct_labels_need_distinct_codes
    {Context : Type u} {Donor : Type v} {Signal : Type w} {Label : Type x}
    (encode : Context → Donor → Signal) (decode : Context → Signal → Label)
    (context : Context) (label : Donor → Label) (correct : ∀ donor, decode context (encode context donor) = label donor)
    {left right : Donor} (different : label left ≠ label right) :
    encode context left ≠ encode context right := by
  intro equalCode
  exact different (same_code_forces_same_label encode decode context label left right
    (correct left) (correct right) equalCode)

/-- If the donors represent one distinct label each, exact decoding implies
injectivity of the fixed-context label-to-code map. -/
theorem exact_decoding_forces_injective_codes {Label : Type u} {Signal : Type v}
    (encode : Label → Signal) (decode : Signal → Label) (correct : ∀ label, decode (encode label) = label) :
    Function.Injective encode :=
  Function.LeftInverse.injective correct

/-- For finite signals, their cardinality must accommodate the number of
distinct labels decoded at the fixed context. -/
theorem finite_signal_cardinality_bound {Label : Type u} {Signal : Type v} [Fintype Label] [Fintype Signal]
    (encode : Label → Signal) (decode : Signal → Label) (correct : ∀ label, decode (encode label) = label) :
    Fintype.card Label ≤ Fintype.card Signal :=
  Fintype.card_le_of_injective encode (exact_decoding_forces_injective_codes encode decode correct)

noncomputable def affineScore {Label : Type u} (code : Label → ℝ) (label : Label) (z : ℝ) : ℝ :=
  2 * code label * z - (code label) ^ 2

/-- The intended code's affine advantage over a competitor is exactly the
squared distance between the two scalar codes. -/
theorem affine_readout_exact_gap {Label : Type u} (code : Label → ℝ) (target competitor : Label) :
    affineScore code target (code target) - affineScore code competitor (code target) =
      (code target - code competitor) ^ 2 := by
  unfold affineScore
  ring

/-- Distinct codes imply the intended label is the unique highest scorer
at its own scalar coordinate. -/
theorem affine_readout_strictly_selects {Label : Type u} (code : Label → ℝ) (injective : Function.Injective code)
    {target competitor : Label} (different : target ≠ competitor) :
    affineScore code competitor (code target) < affineScore code target (code target) := by
  apply sub_pos.mp
  rw [affine_readout_exact_gap]
  exact sq_pos_of_ne_zero (sub_ne_zero.mpr (injective.ne different))

/-- A constructive counterexample to a dimension bound from label count:
for every finite number of classes, their indices are sufficient real codes. -/
theorem finite_label_family_has_scalar_affine_readout (count : ℕ) :
    ∃ code : Fin count → ℝ, Function.Injective code ∧
      ∀ target competitor, target ≠ competitor →
        affineScore code competitor (code target) < affineScore code target (code target) := by
  let code : Fin count → ℝ := fun label => label.val
  have injective : Function.Injective code := by
    intro first second equalCode
    change (first.val : ℝ) = (second.val : ℝ) at equalCode
    apply Fin.ext
    exact_mod_cast equalCode
  exact ⟨code, injective, fun _ _ different => affine_readout_strictly_selects code injective different⟩

#print axioms same_code_forces_same_label
#print axioms distinct_labels_need_distinct_codes
#print axioms exact_decoding_forces_injective_codes
#print axioms finite_signal_cardinality_bound
#print axioms affine_readout_exact_gap
#print axioms affine_readout_strictly_selects
#print axioms finite_label_family_has_scalar_affine_readout

end KAM.DonorReadoutDimension
