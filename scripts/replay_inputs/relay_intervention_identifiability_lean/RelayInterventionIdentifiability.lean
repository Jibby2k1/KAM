import LayerwiseCausalSupport

namespace KAM.RelayInterventionIdentifiability

open scoped BigOperators

inductive Arm
  | noCut | fullActive | fullNear | fullFar | directActive | directNear | directFar
  deriving DecidableEq, Repr

abbrev Row := Fin 5

/-- Rows 0,1 are static sham keys, row 2 is the source, row 3 the relay and row 4 the sink.
All sham cuts use the original source index for their recipient threshold. -/
def ignores (arm : Arm) (src dst : Row) : Bool :=
  match arm with
  | .noCut => false
  | .fullActive => decide (src = 2 ∧ 2 < dst)
  | .fullNear => decide (src = 1 ∧ 2 < dst)
  | .fullFar => decide (src = 0 ∧ 2 < dst)
  | .directActive => decide (src = 2 ∧ dst = 4)
  | .directNear => decide (src = 1 ∧ dst = 4)
  | .directFar => decide (src = 0 ∧ dst = 4)

def admitted (arm : Arm) (dst : Row) : Finset Row :=
  Finset.univ.filter (fun src => src ≤ dst ∧ ignores arm src dst = false)

theorem self_retained (arm : Arm) (row : Row) : row ∈ admitted arm row := by
  have : ∀ a : Arm, ∀ r : Row, r ∈ admitted a r := by
    intro a
    cases a <;> decide
  exact this arm row

theorem same_recipient_key_counts :
    ∀ row : Row,
      (admitted .fullActive row).card = (admitted .fullNear row).card ∧
      (admitted .fullActive row).card = (admitted .fullFar row).card ∧
      (admitted .directActive row).card = (admitted .directNear row).card ∧
      (admitted .directActive row).card = (admitted .directFar row).card := by
  decide

theorem genuinely_uniform_admitted_weight (arm : Arm) (row : Row) (logit : ℝ) :
    Real.exp logit / (∑ _i ∈ admitted arm row, Real.exp logit) =
      ((admitted arm row).card : ℝ)⁻¹ :=
  KAM.LayerwiseCausalSupport.constant_logit_softmax_weight _ _ ⟨row, self_retained arm row⟩

noncomputable def valueAverage (keys : Finset Row) (v : Row → ℝ) : ℝ :=
  (∑ i ∈ keys, v i) / (keys.card : ℝ)

noncomputable def onRow (whereAt : Row) (amplitude : ℝ) (row : Row) : ℝ :=
  if row = whereAt then amplitude else 0

private theorem single_value_average (keys : Finset Row) (atRow : Row) (x : ℝ) :
    valueAverage keys (onRow atRow x) = (if atRow ∈ keys then x else 0) / (keys.card : ℝ) := by
  simp only [valueAverage, onRow, Finset.sum_ite_eq']

/-- The first relay decodes the source by dividing its uniformly averaged value by
its averaged presence marker. Lean's real division gives zero at an absent source. -/
noncomputable def relay (arm : Arm) (source : ℝ) : ℝ :=
  valueAverage (admitted arm 3) (onRow 2 source) /
    valueAverage (admitted arm 3) (onRow 2 1)

theorem relay_amplitude (arm : Arm) (source : ℝ) :
    relay arm source = if arm = .fullActive then 0 else source := by
  have cases : ∀ arm, ((2 : Row) ∈ admitted arm 3) ↔ arm ≠ .fullActive := by
    intro a
    cases a <;> decide
  unfold relay
  rw [single_value_average, single_value_average]
  simp only [cases]
  by_cases h : arm = .fullActive
  · simp [h]
  · simp only [if_pos h, if_neg h]
    have hcard : ((admitted arm 3).card : ℝ) ≠ 0 := by
      exact_mod_cast Finset.card_ne_zero.mpr ⟨(3 : Row), self_retained arm 3⟩
    field_simp

/-- Coordinates are direct value, relay value and the same source marker. The three
coordinates share one softmax denominator. Only source and relay have nonzero values. -/
noncomputable def gateInput (arm : Arm) (source relayAmount : ℝ) : ℝ × ℝ × ℝ :=
  let keys := admitted arm 4
  (valueAverage keys (onRow 2 source),
   valueAverage keys (onRow 3 relayAmount),
   valueAverage keys (onRow 2 1))

/-- A single fixed downstream map is used in all arms of a given circuit. -/
noncomputable def readout (theta : ℝ) (c : ℝ × ℝ × ℝ) : ℝ :=
  3 * c.2.1 + 15 * theta * c.2.2 * (c.1 - c.2.1)

noncomputable def score (theta : ℝ) (arm : Arm) (source : ℝ) : ℝ :=
  readout theta (gateInput arm source (relay arm source))

noncomputable def same_mask_relay_replacement (theta source relayAmount : ℝ) : ℝ :=
  readout theta (gateInput .noCut source relayAmount)

private theorem final_mask_card (arm : Arm) :
    (admitted arm 4).card = if arm = .noCut then 5 else 4 := by
  cases arm <;> decide

private theorem final_source_visibility (arm : Arm) :
    (2 : Row) ∈ admitted arm 4 ↔ arm ≠ .fullActive ∧ arm ≠ .directActive := by
  cases arm <;> decide

private theorem final_relay_visibility (arm : Arm) : (3 : Row) ∈ admitted arm 4 := by
  cases arm <;> decide

/-- Exact score in each arm, including live near and far sham keys. -/
theorem seven_arm_scores (theta : ℝ) (arm : Arm) (source : ℝ) :
    score theta arm source =
      match arm with
      | .noCut => 3 * source / 5
      | .fullActive => 0
      | _ => 3 * source / 4 := by
  unfold score gateInput readout
  dsimp
  simp only [single_value_average, final_relay_visibility, final_source_visibility,
    relay_amplitude, final_mask_card]
  cases arm <;> simp +decide <;> ring

theorem seven_arm_observational_equivalence (theta alternate source : ℝ) (arm : Arm) :
    score theta arm source = score alternate arm source := by
  rw [seven_arm_scores, seven_arm_scores]

theorem full_cut_equal_worlds (theta first second : ℝ) :
    score theta .fullActive first = score theta .fullActive second := by
  rw [seven_arm_scores, seven_arm_scores]

theorem direct_cut_effective_relay (theta first second : ℝ) :
    score theta .directActive first - score theta .directActive second =
      3 * (first - second) / 4 := by
  rw [seven_arm_scores, seven_arm_scores]
  ring

/-- Alter the relay content while keeping its key, all masks and the direct channel unchanged. -/
theorem unmasked_replacement_formula (theta source relayAmount : ℝ) :
    same_mask_relay_replacement theta source relayAmount =
      3 * (theta * source + (1 - theta) * relayAmount) / 5 := by
  unfold same_mask_relay_replacement gateInput readout
  dsimp
  simp only [single_value_average, final_source_visibility, final_relay_visibility, final_mask_card]
  simp +decide
  ring

theorem unmasked_relay_replacement_contrast (theta source replacement : ℝ) :
    score theta .noCut source - same_mask_relay_replacement theta source replacement =
      3 * (1 - theta) * (source - replacement) / 5 := by
  rw [seven_arm_scores, unmasked_replacement_formula]
  ring

/-- One circuit entirely ignores this relay content when unmasked, despite a positive
direct-cut response. The other circuit's unmasked contrast vanishes under neutral replacement. -/
theorem different_unmasked_relay_dependence (source arbitraryRelay : ℝ) :
    same_mask_relay_replacement 1 source arbitraryRelay = score 1 .noCut source ∧
    same_mask_relay_replacement 0 source 0 = 0 ∧
    (source ≠ 0 → score 0 .noCut source ≠ 0) := by
  simp only [unmasked_replacement_formula, seven_arm_scores]
  constructor
  · ring
  constructor
  · ring
  intro hn
  exact div_ne_zero (mul_ne_zero (by norm_num) hn) (by norm_num)

theorem any_controlled_contrast_compatible (source replacement delta : ℝ) (hne : source ≠ replacement) :
    ∃ theta : ℝ,
      (∀ arm world, score theta arm world = score 0 arm world) ∧
      score theta .noCut source - same_mask_relay_replacement theta source replacement = delta := by
  refine ⟨1 - 5 * delta / (3 * (source - replacement)), fun arm world =>
    seven_arm_observational_equivalence _ 0 world arm, ?_⟩
  rw [unmasked_relay_replacement_contrast]
  have hd : source - replacement ≠ 0 := sub_ne_zero.mpr hne
  field_simp
  ring

end KAM.RelayInterventionIdentifiability
