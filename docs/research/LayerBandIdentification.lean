import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
## What matched layer-band interventions identify

For a band and its complement, native or suppressed reads define a 2×2
terminal-margin table. The short identities below separate its finite
interaction from the two rotated-control contrasts.

The rational fixture gives an exact counterexample to local fact attribution.
A separate route carries the fact sign. The registered read controls a
downstream gain and is independently constant across the two facts. Both
rotated controls are orthogonal and match their own reference's displacement
and target result norms. The fixture models the intervention outcomes and
local geometry, independently of any particular trained decoder.
-/

namespace KAM.LayerBandIdentification

section Accounting

variable {R : Type*} [CommRing R]

/-- Difference between the band's stock-context effect and its all-cut recovery. -/
theorem complement_interaction (m11 m01 m10 m00 : R) :
    (m11 - m01) - (m10 - m00) = m11 - m10 - m01 + m00 := by
  ring

/-- Rotated cut and add-back contrasts use different causal baselines from
stock-context deletion and recovery over all-cut. -/
theorem rotated_control_accounting (m11 m01 m10 m00 rotCut rotAddBack : R) :
    m11 - m01 = (rotCut - m01) + (m11 - rotCut) ∧
    m10 - m00 = (m10 - rotAddBack) + (rotAddBack - m00) ∧
    m11 - m10 - m01 + m00 =
      (rotCut - m01) - (m10 - rotAddBack) + (m11 - rotCut) - (rotAddBack - m00) := by
  constructor
  · ring
  constructor <;> ring

end Accounting

inductive Fact where
  | negative
  | positive

def Fact.sign : Fact → ℚ
  | .negative => -1
  | .positive => 1

inductive Arm where
  | stock
  | bandCut
  | retainBand
  | allCut
  | rotatedCut
  | rotatedAddBack

abbrev Vec := ℚ × ℚ

def diff (a b : Vec) : Vec := (a.1 - b.1, a.2 - b.2)

def dot (a b : Vec) : ℚ := a.1 * b.1 + a.2 * b.2

def normSq (a : Vec) : ℚ := dot a a

def distSq (a b : Vec) : ℚ := normSq (diff a b)

def nativeRead : Vec := (1 / 2, -(1 / 2))

def zeroSenderRead : Vec := (-(1 / 2), -(1 / 2))

/-- The companion band's registered reads have zero effect in this fixture. -/
def localRead (_ : Fact) : Arm → Vec
  | .stock | .retainBand => nativeRead
  | .bandCut | .allCut => zeroSenderRead
  | .rotatedCut => (1 / 2, 1 / 2)
  | .rotatedAddBack => (-(1 / 2), 1 / 2)

/-- The native and zero-sender values are identical across the two facts. -/
theorem fact_blind_reference_outputs (a b : Fact) :
    localRead a .stock = localRead b .stock ∧
    localRead a .bandCut = localRead b .bandCut ∧
    diff (localRead a .stock) (localRead a .bandCut) =
      diff (localRead b .stock) (localRead b .bandCut) := by
  exact ⟨rfl, rfl, rfl⟩

/-- Rotation of the two writes uses distinct references. All displacement
squared norms are one and the rotated results match the target squared norms. -/
theorem exact_local_rotation (f : Fact) :
    dot (diff (localRead f .rotatedCut) (localRead f .stock))
      (diff (localRead f .bandCut) (localRead f .stock)) = 0 ∧
    dot (diff (localRead f .rotatedAddBack) (localRead f .allCut))
      (diff (localRead f .retainBand) (localRead f .allCut)) = 0 ∧
    distSq (localRead f .rotatedCut) (localRead f .stock) = 1 ∧
    distSq (localRead f .bandCut) (localRead f .stock) = 1 ∧
    distSq (localRead f .rotatedAddBack) (localRead f .allCut) = 1 ∧
    distSq (localRead f .retainBand) (localRead f .allCut) = 1 ∧
    normSq (localRead f .rotatedCut) = normSq (localRead f .bandCut) ∧
    normSq (localRead f .rotatedAddBack) = normSq (localRead f .retainBand) := by
  norm_num [localRead, nativeRead, zeroSenderRead, distSq, normSq, diff, dot]

def downstreamGain (v : Vec) : ℚ := v.1 * (3 / 2 - v.2)

/-- The external sign enters the reader downstream through the separate route. -/
def rawMargin (f : Fact) (arm : Arm) : ℚ :=
  f.sign * downstreamGain (localRead f arm)

def goldMargin (f : Fact) (arm : Arm) : ℚ :=
  f.sign * rawMargin f arm

def orderSign (swapped : Bool) : ℚ := if swapped then -1 else 1

/-- Reversing the choices reverses both the raw margin and the correct sign. -/
theorem both_orders_preserve_gold_margin (f : Fact) (arm : Arm) (swapped : Bool) :
    (orderSign swapped * f.sign) * (orderSign swapped * rawMargin f arm) =
      goldMargin f arm := by
  cases swapped <;> simp [orderSign, goldMargin]

/-- Exact oriented margins in the order of the six intervention arms. -/
theorem fixture_margins (f : Fact) :
    goldMargin f .stock = 1 ∧ goldMargin f .bandCut = -1 ∧
    goldMargin f .retainBand = 1 ∧ goldMargin f .allCut = -1 ∧
    goldMargin f .rotatedCut = 1 / 2 ∧ goldMargin f .rotatedAddBack = -(1 / 2) := by
  cases f <;>
    norm_num [goldMargin, rawMargin, Fact.sign, downstreamGain, localRead, nativeRead, zeroSenderRead]

/-- Strict success switches under deletion and recovery even though the band
carries no information about the varying fact in its registered read. -/
theorem fixture_effects (f : Fact) :
    goldMargin f .stock - goldMargin f .bandCut = 2 ∧
    goldMargin f .retainBand - goldMargin f .allCut = 2 ∧
    goldMargin f .rotatedCut - goldMargin f .bandCut = 3 / 2 ∧
    goldMargin f .retainBand - goldMargin f .rotatedAddBack = 3 / 2 ∧
    goldMargin f .stock = goldMargin f .retainBand := by
  cases f <;>
    norm_num [goldMargin, rawMargin, Fact.sign, downstreamGain, localRead, nativeRead, zeroSenderRead]

/-- A second fixture carries the fact in the varied read coordinate. The sign
flip is an isometry and its readout uses only the registered local vector. -/
def carrierRead (f : Fact) (arm : Arm) : Vec :=
  (f.sign * (localRead f arm).1, (localRead f arm).2)

theorem carrier_observational_parity (f : Fact) (a b : Arm) :
    downstreamGain (carrierRead f a) = rawMargin f a ∧
    normSq (carrierRead f a) = normSq (localRead f a) ∧
    distSq (carrierRead f a) (carrierRead f b) = distSq (localRead f a) (localRead f b) := by
  cases f <;> simp [carrierRead, rawMargin, downstreamGain, Fact.sign, distSq, normSq, diff, dot]
  case negative => ring

/-- The same margins and local scalar geometry can coexist with a registered
write whose direction distinguishes the two facts. -/
theorem carrier_displacement_distinguishes_facts :
    diff (carrierRead .negative .stock) (carrierRead .negative .bandCut) ≠
      diff (carrierRead .positive .stock) (carrierRead .positive .bandCut) := by
  norm_num [carrierRead, Fact.sign, localRead, nativeRead, zeroSenderRead, diff]

#print axioms complement_interaction
#print axioms rotated_control_accounting
#print axioms fact_blind_reference_outputs
#print axioms exact_local_rotation
#print axioms both_orders_preserve_gold_margin
#print axioms fixture_margins
#print axioms fixture_effects
#print axioms carrier_observational_parity
#print axioms carrier_displacement_distinguishes_facts

end KAM.LayerBandIdentification
