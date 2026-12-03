import RaggedFieldRidge

open scoped BigOperators

namespace KAM.NoisyFieldActivation

open KAM.RaggedFieldRidge

local notation "fieldCount" => KAM.RaggedFieldRidge.multiplicity

variable {Site Example : Type*} [DecidableEq Site]

noncomputable def observedLoss (M : Site → Site → ℝ) (s : TrainingCase Site)
    (gold : Cell Site) : ℝ :=
  loss M s + (score M s.query s.query - score M s.query gold)

private theorem scoreDeriv (M : Site → Site → ℝ) (q k : Cell Site) (i j : Site) :
    HasDerivAt (fun t => score (perturb M i j t) q k) (fieldCount q k i j) 0 := by
  simp_rw [score_perturb]
  simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (fieldCount q k i j)).const_add (score M q k)

/-- The observed gold count is subtracted from the exact softmax mean of the score-use count. -/
theorem observed_derivative (M : Site → Site → ℝ) (s : TrainingCase Site) (gold : Cell Site)
    (i j : Site) :
    HasDerivAt (fun t => observedLoss (perturb M i j t) s gold)
      ((∑ k ∈ s.bank, probability M s k * fieldCount s.query k i j) -
        fieldCount s.query gold i j) 0 := by
  have h := (loss_coordinate_derivative M s i j).add
    ((scoreDeriv M s.query s.query i j).sub (scoreDeriv M s.query gold i j))
  convert h using 1
  simp only [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, probability_sum_one, one_mul]
  ring

section Slots

variable {Slot : Type*}

/-- Eligible slots may have identical visible addresses. -/
structure SlotBank (Site Slot : Type*) where
  query : Cell Site
  eligible : Finset Slot
  address : Slot → Cell Site
  gold : Slot
  gold_eligible : gold ∈ eligible

noncomputable def slotZ (M : Site → Site → ℝ) (bank : SlotBank Site Slot) : ℝ :=
  ∑ v ∈ bank.eligible, Real.exp (score M bank.query (bank.address v))

noncomputable def slotProbability (M : Site → Site → ℝ) (bank : SlotBank Site Slot) (v : Slot) : ℝ :=
  Real.exp (score M bank.query (bank.address v)) / slotZ M bank

noncomputable def slotLoss (M : Site → Site → ℝ) (bank : SlotBank Site Slot) : ℝ :=
  Real.log (slotZ M bank) - score M bank.query (bank.address bank.gold)

/-- The derivative counts every eligible slot, including address collisions. -/
theorem slot_derivative (M : Site → Site → ℝ) (bank : SlotBank Site Slot) (i j : Site) :
    HasDerivAt (fun t => slotLoss (perturb M i j t) bank)
      ((∑ v ∈ bank.eligible, slotProbability M bank v *
        fieldCount bank.query (bank.address v) i j) -
        fieldCount bank.query (bank.address bank.gold) i j) 0 := by
  have zero : perturb M i j 0 = M := by funext u v; simp [perturb]
  have hTerm (v : Slot) :
      HasDerivAt (fun t => Real.exp (score (perturb M i j t) bank.query (bank.address v)))
        (Real.exp (score M bank.query (bank.address v)) *
          fieldCount bank.query (bank.address v) i j) 0 := by
    simpa only [zero] using (scoreDeriv M bank.query (bank.address v) i j).exp
  have hPart : HasDerivAt (fun t => slotZ (perturb M i j t) bank)
      (∑ v ∈ bank.eligible, Real.exp (score M bank.query (bank.address v)) *
        fieldCount bank.query (bank.address v) i j) 0 :=
    HasDerivAt.fun_sum (fun v _ => hTerm v)
  have positive : 0 < slotZ (perturb M i j 0) bank :=
    Finset.sum_pos (fun v _ => Real.exp_pos _) ⟨bank.gold,bank.gold_eligible⟩
  have hLog := (Real.hasDerivAt_log (ne_of_gt positive)).comp 0 hPart
  convert hLog.sub (scoreDeriv M bank.query (bank.address bank.gold) i j) using 1
  rw [zero]
  congr 1
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro v _
  unfold slotProbability
  ring

end Slots

theorem multiplicity_at_most_two (q k : Cell Site) (i j : Site) :
    fieldCount q k i j ≤ 2 := by
  unfold KAM.RaggedFieldRidge.multiplicity
  split_ifs <;> norm_num

omit [DecidableEq Site] in
/-- A score window gives an explicit lower bound for each candidate probability. -/
theorem floor_from_logits (M : Site → Site → ℝ) (s : TrainingCase Site)
    {k : Cell Site} (hk : k ∈ s.bank) (bottom top : ℝ)
    (range : ∀ v ∈ s.bank, bottom ≤ score M s.query v ∧ score M s.query v ≤ top) :
    Real.exp (bottom - top) / (s.bank.card : ℝ) ≤ probability M s k := by
  have hCard : 0 < (s.bank.card : ℝ) := by
    exact_mod_cast Finset.card_pos.mpr ⟨k,hk⟩
  have hUpper : normalizer M s ≤ (s.bank.card : ℝ) * Real.exp top := by
    unfold normalizer
    calc
      _ ≤ ∑ _v ∈ s.bank, Real.exp top :=
        Finset.sum_le_sum (fun v hv => Real.exp_le_exp.mpr (range v hv).2)
      _ = _ := by simp [nsmul_eq_mul]
  have hPositive : 0 < (s.bank.card : ℝ) * Real.exp top :=
    mul_pos hCard (Real.exp_pos _)
  calc
    Real.exp (bottom - top) / (s.bank.card : ℝ) =
        Real.exp bottom / ((s.bank.card : ℝ) * Real.exp top) := by
          rw [Real.exp_sub]
          ring
    _ ≤ Real.exp (score M s.query k) / normalizer M s := by
      apply (div_le_div_iff₀ hPositive (normalizer_pos M s)).mpr
      exact (mul_le_mul_of_nonneg_left hUpper (le_of_lt (Real.exp_pos _))).trans
        (mul_le_mul_of_nonneg_right (Real.exp_le_exp.mpr (range k hk).1) (le_of_lt hPositive))
    _ = probability M s k := rfl

noncomputable def fieldFeature (i : Site) (wrong : Option Site) (q k : Cell Site) : ℝ :=
  fieldCount q k i i - match wrong with
  | none => 0
  | some j => fieldCount q k i j

noncomputable def fieldValue (M : Site → Site → ℝ) (i : Site) (wrong : Option Site) : ℝ :=
  M i i - match wrong with
  | none => 0
  | some j => M i j

/-- Matched identity maximizes the signed count. Each changed field loses at least one count. -/
theorem field_deficit (q k : Cell Site) (i : Site) (wrong : Option Site)
    (distinct : ∀ j ∈ wrong, i ≠ j) :
    let d := fieldFeature i wrong q q - fieldFeature i wrong q k
    0 ≤ d ∧ (ChangesIdentity q k i → 1 ≤ d) ∧ d ≤ (if wrong.isNone then 2 else 4) := by
  have p := diagonal_multiplicity_drop q k i
  have lo : 0 ≤ fieldCount q q i i - fieldCount q k i i := p.1
  have hi : fieldCount q q i i - fieldCount q k i i ≤ 2 := by
    linarith [multiplicity_at_most_two q q i i, multiplicity_nonneg q k i i]
  have one : ChangesIdentity q k i → 1 ≤ fieldCount q q i i - fieldCount q k i i := by
    intro changed
    have positive := p.2.mpr changed
    unfold KAM.RaggedFieldRidge.multiplicity at positive ⊢
    split_ifs at positive ⊢ <;> norm_num at *
  cases wrong with
  | none => simpa [fieldFeature] using And.intro lo (And.intro one hi)
  | some j =>
    have hCross := gold_cross_multiplicity_zero q (distinct j (by simp))
    simp only [fieldFeature, hCross, sub_zero, Option.isNone_some, Bool.false_eq_true, ↓reduceIte]
    refine ⟨?_, ?_, ?_⟩
    · linarith [multiplicity_nonneg q k i j]
    · intro changed
      linarith [one changed, multiplicity_nonneg q k i j]
    · linarith [multiplicity_at_most_two q k i j]

noncomputable def signedGain (M : Site → Site → ℝ) (train : Finset Example)
    (cases : Example → TrainingCase Site) (weight : Example → ℝ) (gold : Example → Cell Site)
    (feature : Cell Site → Cell Site → ℝ) : ℝ :=
  ∑ e ∈ train, weight e *
    (∑ k ∈ (cases e).bank, probability M (cases e) k *
      (feature (cases e).query (gold e) - feature (cases e).query k))

def RecordedStationary (M : Site → Site → ℝ) (train : Finset Example)
    (cases : Example → TrainingCase Site) (weight : Example → ℝ) (gold : Example → Cell Site)
    (ridge : ℝ) : Prop :=
  ∀ i j, ridge * M i j = signedGain M train cases weight gold (fun q k => fieldCount q k i j)

theorem stationary_field (M : Site → Site → ℝ) (train : Finset Example)
    (cases : Example → TrainingCase Site) (weight : Example → ℝ) (gold : Example → Cell Site)
    (ridge : ℝ) (stationary : RecordedStationary M train cases weight gold ridge)
    (i : Site) (wrong : Option Site) :
    ridge * fieldValue M i wrong = signedGain M train cases weight gold (fieldFeature i wrong) := by
  cases wrong with
  | none =>
    have same : fieldFeature i none = (fun q k => fieldCount q k i i) := by
      funext q k
      simp [fieldFeature]
    simpa [fieldValue, same] using stationary i i
  | some j =>
    simp only [fieldValue, mul_sub, stationary i i, stationary i j, signedGain, fieldFeature]
    rw [← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl
    intro e _
    rw [← mul_sub, ← Finset.sum_sub_distrib]
    congr 1
    apply Finset.sum_congr rfl
    intro k _
    ring

omit [DecidableEq Site] in
/-- The exact label-noise penalty is the matched count minus the recorded choice count. -/
theorem gain_decomposition (M : Site → Site → ℝ) (train : Finset Example)
    (cases : Example → TrainingCase Site) (weight : Example → ℝ) (gold : Example → Cell Site)
    (feature : Cell Site → Cell Site → ℝ) :
    signedGain M train cases weight gold feature =
      signedGain M train cases weight (fun e => (cases e).query) feature -
      (∑ e ∈ train, weight e * (feature (cases e).query (cases e).query -
        feature (cases e).query (gold e))) := by
  unfold signedGain
  rw [← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro e _
  rw [← mul_sub]
  congr 1
  rw [← one_mul (feature (cases e).query (cases e).query - feature (cases e).query (gold e)),
      ← probability_sum_one M (cases e), Finset.sum_mul, ← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro k _
  ring

/-- A witness for each selected bank supplies a certified unit of discriminating count. -/
theorem witness_gain (M : Site → Site → ℝ) (train selected : Finset Example)
    (cases : Example → TrainingCase Site) (weight : Example → ℝ)
    (i : Site) (wrong : Option Site) (distinct : ∀ j ∈ wrong, i ≠ j) (pMin : ℝ)
    (nonnegative : ∀ e ∈ train, 0 ≤ weight e) (selected_fit : selected ⊆ train)
    (witness : ∀ e ∈ selected, ∃ k ∈ (cases e).bank,
      ChangesIdentity (cases e).query k i ∧ pMin ≤ probability M (cases e) k) :
    pMin * (∑ e ∈ selected, weight e) ≤
      signedGain M train cases weight (fun e => (cases e).query) (fieldFeature i wrong) := by
  let part := fun (e : Example) (k : Cell Site) => probability M (cases e) k *
    (fieldFeature i wrong (cases e).query (cases e).query - fieldFeature i wrong (cases e).query k)
  have nonnegTerm (e : Example) (k : Cell Site) : 0 ≤ part e k :=
    mul_nonneg (le_of_lt (probability_pos M (cases e) k))
      (field_deficit (cases e).query k i wrong distinct).1
  rw [Finset.mul_sum]
  unfold signedGain
  calc
    (∑ e ∈ selected, pMin * weight e) ≤ ∑ e ∈ selected, weight e *
        ∑ k ∈ (cases e).bank, part e k := by
      apply Finset.sum_le_sum
      intro e he
      obtain ⟨v, hv, active, floor⟩ := witness e he
      rw [mul_comm pMin]
      apply mul_le_mul_of_nonneg_left _ (nonnegative e (selected_fit he))
      exact floor.trans ((le_mul_of_one_le_right (le_of_lt (probability_pos M (cases e) v))
        ((field_deficit (cases e).query v i wrong distinct).2.1 active)).trans
        (Finset.single_le_sum (fun k _ => nonnegTerm e k) hv))
    _ ≤ ∑ e ∈ train, weight e * ∑ k ∈ (cases e).bank, part e k :=
      Finset.sum_le_sum_of_subset_of_nonneg selected_fit (fun e he _ =>
        mul_nonneg (nonnegative e he) (Finset.sum_nonneg (fun k _ => nonnegTerm e k)))


noncomputable def noisySlice (M : Site → Site → ℝ) (train : Finset Example)
    (cases : Example → TrainingCase Site) (weight : Example → ℝ) (gold : Example → Cell Site)
    (ridge : ℝ) (i j : Site) (t : ℝ) : ℝ :=
  (∑ e ∈ train, weight e * observedLoss (perturb M i j t) (cases e) (gold e)) +
    ridge / 2 * (M i j + t)^2

/-- Coordinate minimizers of the actual recorded-choice objective satisfy the gain equations. -/
theorem recorded_stationary_of_minima (M : Site → Site → ℝ) (train : Finset Example)
    (cases : Example → TrainingCase Site) (weight : Example → ℝ) (gold : Example → Cell Site)
    (ridge : ℝ)
    (minima : ∀ i j, IsLocalMin (noisySlice M train cases weight gold ridge i j) 0) :
    RecordedStationary M train cases weight gold ridge := by
  intro i j
  have data := HasDerivAt.fun_sum (u := train) (fun e _ =>
    (observed_derivative M (cases e) (gold e) i j).const_mul (weight e))
  have hQuad : HasDerivAt (fun t : ℝ => ridge / 2 * (M i j + t)^2) (ridge * M i j) 0 := by
    have hBase := (hasDerivAt_id (0 : ℝ)).const_add (M i j)
    convert (hBase.pow 2).const_mul (ridge / 2) using 1
    simp
    ring
  have derivative : HasDerivAt (noisySlice M train cases weight gold ridge i j)
      (ridge * M i j - signedGain M train cases weight gold (fun q k => fieldCount q k i j)) 0 := by
    convert data.add hQuad using 1
    unfold signedGain
    rw [sub_eq_add_neg, add_comm (ridge * M i j), ← Finset.sum_neg_distrib]
    congr 1
    apply Finset.sum_congr rfl
    intro e _
    simp only [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, probability_sum_one, one_mul]
    ring
  exact sub_eq_zero.mp ((minima i j).hasDerivAt_eq_zero derivative)

section Finite

variable [Fintype Site]

/-- Full recorded-choice softmax objective plus positive Frobenius ridge. -/
noncomputable def recordedObjective (M : Site → Site → ℝ) (train : Finset Example)
    (cases : Example → TrainingCase Site) (weight : Example → ℝ) (gold : Example → Cell Site)
    (ridge : ℝ) : ℝ :=
  (∑ e ∈ train, weight e * observedLoss M (cases e) (gold e)) +
    ridge / 2 * ∑ p : Cell Site, (M p.1 p.2)^2

theorem recorded_objective_perturb_split (M : Site → Site → ℝ) (train : Finset Example)
    (cases : Example → TrainingCase Site) (weight : Example → ℝ) (gold : Example → Cell Site)
    (ridge : ℝ) (i j : Site) (t : ℝ) :
    recordedObjective (perturb M i j t) train cases weight gold ridge =
      noisySlice M train cases weight gold ridge i j t +
        ridge / 2 * ∑ p ∈ (Finset.univ : Finset (Cell Site)).erase (i, j), (M p.1 p.2)^2 := by
  have inherited := objective_perturb_split M train cases weight ridge i j t
  unfold objective coordinateSlice at inherited
  unfold recordedObjective noisySlice observedLoss
  simp only [mul_add, Finset.sum_add_distrib]
  linarith

theorem recorded_stationary_of_global_minimum (M : Site → Site → ℝ) (train : Finset Example)
    (cases : Example → TrainingCase Site) (weight : Example → ℝ) (gold : Example → Cell Site)
    (ridge : ℝ) (minimum : ∀ other : Site → Site → ℝ,
      recordedObjective M train cases weight gold ridge ≤
      recordedObjective other train cases weight gold ridge) :
    RecordedStationary M train cases weight gold ridge := by
  apply recorded_stationary_of_minima
  intro i j
  apply Filter.Eventually.of_forall
  intro t
  have zero : perturb M i j 0 = M := by funext u v; simp [perturb]
  have hAtZero := recorded_objective_perturb_split M train cases weight gold ridge i j 0
  rw [zero] at hAtZero
  have h := minimum (perturb M i j t)
  rw [hAtZero, recorded_objective_perturb_split] at h
  exact (add_le_add_iff_right _).mp h

end Finite

noncomputable def corruptWeight (train : Finset Example)
    (cases : Example → TrainingCase Site) (weight : Example → ℝ) (gold : Example → Cell Site) : ℝ :=
  ∑ e ∈ train, if gold e = (cases e).query then 0 else weight e

noncomputable def penalty (train : Finset Example)
    (cases : Example → TrainingCase Site) (weight : Example → ℝ) (gold : Example → Cell Site)
    (feature : Cell Site → Cell Site → ℝ) : ℝ :=
  ∑ e ∈ train, weight e *
    (feature (cases e).query (cases e).query - feature (cases e).query (gold e))

/-- The exact label-change penalty is bounded by two or four times corrupted mass. -/
theorem penalty_le_mass (train : Finset Example) (cases : Example → TrainingCase Site)
    (weight : Example → ℝ) (gold : Example → Cell Site) (i : Site) (wrong : Option Site)
    (distinct : ∀ j ∈ wrong, i ≠ j) (nonnegative : ∀ e ∈ train, 0 ≤ weight e) :
    penalty train cases weight gold (fieldFeature i wrong) ≤
      (if wrong.isNone then 2 else 4) * corruptWeight train cases weight gold := by
  rw [penalty, corruptWeight, Finset.mul_sum]
  apply Finset.sum_le_sum
  intro e he
  by_cases h : gold e = (cases e).query
  · simp [h]
  · rw [if_neg h, mul_comm (if wrong.isNone then (2 : ℝ) else 4)]
    exact mul_le_mul_of_nonneg_left
      (field_deficit (cases e).query (gold e) i wrong distinct).2.2 (nonnegative e he)

/-- Count the exact gold deficit if the pattern of corrupt changes is certified. -/
theorem ridge_field_exact_penalty (M : Site → Site → ℝ) (train selected : Finset Example)
    (cases : Example → TrainingCase Site) (weight : Example → ℝ) (gold : Example → Cell Site)
    (ridge : ℝ) (positive : 0 < ridge)
    (stationary : RecordedStationary M train cases weight gold ridge)
    (i : Site) (wrong : Option Site) (distinct : ∀ j ∈ wrong, i ≠ j) (pMin : ℝ)
    (nonnegative : ∀ e ∈ train, 0 ≤ weight e) (selected_fit : selected ⊆ train)
    (witness : ∀ e ∈ selected, ∃ k ∈ (cases e).bank,
      ChangesIdentity (cases e).query k i ∧ pMin ≤ probability M (cases e) k) :
    ((pMin * ∑ e ∈ selected, weight e) -
      penalty train cases weight gold (fieldFeature i wrong)) / ridge ≤ fieldValue M i wrong := by
  apply (div_le_iff₀ positive).mpr
  rw [mul_comm _ ridge, stationary_field M train cases weight gold ridge stationary,
    gain_decomposition, penalty]
  exact sub_le_sub_right (witness_gain M train selected cases weight i wrong distinct pMin
    nonnegative selected_fit witness) _

/-- Alias-specific exposure minus corruption gives a quantitative bound at positive ridge. -/
theorem ridge_field_lower (M : Site → Site → ℝ) (train selected : Finset Example)
    (cases : Example → TrainingCase Site) (weight : Example → ℝ) (gold : Example → Cell Site)
    (ridge : ℝ) (positive : 0 < ridge)
    (stationary : RecordedStationary M train cases weight gold ridge)
    (i : Site) (wrong : Option Site) (distinct : ∀ j ∈ wrong, i ≠ j) (pMin : ℝ)
    (nonnegative : ∀ e ∈ train, 0 ≤ weight e) (selected_fit : selected ⊆ train)
    (witness : ∀ e ∈ selected, ∃ k ∈ (cases e).bank,
      ChangesIdentity (cases e).query k i ∧ pMin ≤ probability M (cases e) k) :
    ((pMin * ∑ e ∈ selected, weight e) - (if wrong.isNone then 2 else 4) *
      corruptWeight train cases weight gold) / ridge ≤ fieldValue M i wrong := by
  apply (div_le_iff₀ positive).mpr
  rw [mul_comm _ ridge, stationary_field M train cases weight gold ridge stationary,
    gain_decomposition]
  exact sub_le_sub (witness_gain M train selected cases weight i wrong distinct pMin
    nonnegative selected_fit witness) (penalty_le_mass train cases weight gold i wrong distinct nonnegative)

/-- A single simultaneous plain step propagates the same lower budget with no stationarity premise. -/
theorem step_field_lower (M : Site → Site → ℝ) (train selected : Finset Example)
    (cases : Example → TrainingCase Site) (weight : Example → ℝ) (gold : Example → Cell Site)
    (i : Site) (wrong : Option Site) (distinct : ∀ j ∈ wrong, i ≠ j)
    (pMin retention eta current next : ℝ)
    (retention_nonneg : 0 ≤ retention) (eta_nonneg : 0 ≤ eta)
    (old_bound : current ≤ fieldValue M i wrong)
    (update : next = retention * fieldValue M i wrong +
      eta * signedGain M train cases weight gold (fieldFeature i wrong))
    (nonnegative : ∀ e ∈ train, 0 ≤ weight e) (selected_fit : selected ⊆ train)
    (witness : ∀ e ∈ selected, ∃ k ∈ (cases e).bank,
      ChangesIdentity (cases e).query k i ∧ pMin ≤ probability M (cases e) k) :
    retention * current + eta * ((pMin * ∑ e ∈ selected, weight e) -
      (if wrong.isNone then 2 else 4) * corruptWeight train cases weight gold) ≤ next := by
  rw [update, gain_decomposition]
  exact add_le_add (mul_le_mul_of_nonneg_left old_bound retention_nonneg)
    (mul_le_mul_of_nonneg_left
      (sub_le_sub (witness_gain M train selected cases weight i wrong distinct pMin
        nonnegative selected_fit witness) (penalty_le_mass train cases weight gold i wrong distinct nonnegative))
      eta_nonneg)

omit [DecidableEq Site] in
/-- Two per-field lower bounds add to a held score bound. Unchanged fields contribute zero. -/
theorem held_margin_lower (M : Site → Site → ℝ) (q k : Cell Site) (first second : ℝ)
    (h₁ : first ≤ fieldValue M q.1 (some k.1))
    (h₂ : second ≤ fieldValue M q.2 (some k.2)) :
    first + second ≤ score M q q - score M q k := by
  simp only [fieldValue] at h₁ h₂
  unfold score
  linarith

/-- Both coarse per-example constants are attained by a repeated-alias replacement. -/
theorem repeated_alias_penalty_sharp :
    fieldFeature false none (false,false) (false,false) -
      fieldFeature false none (false,false) (true,true) = 2 ∧
    fieldFeature false (some true) (false,false) (false,false) -
      fieldFeature false (some true) (false,false) (true,true) = 4 := by
  norm_num [fieldFeature, KAM.RaggedFieldRidge.multiplicity]

private def toyQuery : Cell Bool := (false,true)

private def toyRival (ordinary : Bool) : Cell Bool :=
  if ordinary then (false,false) else (true,true)

private def toyCase (ordinary : Bool) : TrainingCase Bool where
  query := toyQuery
  bank := {toyQuery,toyRival ordinary}
  target_mem := Finset.mem_insert_self _ _

private def toyGold (ordinary : Bool) : Cell Bool :=
  if ordinary then toyQuery else toyRival false

private def toyWeight (common : ℝ) (ordinary : Bool) : ℝ :=
  if ordinary then common else 1

/-- Any amount of clean, uninformative A exposure leaves the sole corrupt contrast dominant. -/
theorem rare_corruption_reverses (M : Bool → Bool → ℝ) (common ridge : ℝ) (positive : 0 < ridge)
    (stationary : RecordedStationary M Finset.univ toyCase (toyWeight common) toyGold ridge) :
    M false false < M false true := by
  have h := stationary_field M Finset.univ toyCase (toyWeight common) toyGold ridge stationary
    false (some true)
  have drive : signedGain M Finset.univ toyCase (toyWeight common) toyGold (fieldFeature false (some true)) =
      -(2 * probability M (toyCase false) toyQuery) := by
    classical
    simp [signedGain, toyWeight, toyGold, toyCase, toyQuery, toyRival,
      fieldFeature, KAM.RaggedFieldRidge.multiplicity]
    ring
  rw [drive] at h
  have hp := probability_pos M (toyCase false) toyQuery
  have neg : ridge * fieldValue M false (some true) < 0 := by linarith
  have test : fieldValue M false (some true) < 0 := by
    by_contra hNonneg
    exact (not_lt_of_ge (mul_nonneg positive.le (le_of_not_gt hNonneg))) neg
  simp only [fieldValue] at test
  linarith

theorem rare_corruption_reverses_held (M : Bool → Bool → ℝ) (common ridge : ℝ)
    (positive : 0 < ridge)
    (stationary : RecordedStationary M Finset.univ toyCase (toyWeight common) toyGold ridge) :
    score M toyQuery toyQuery < score M toyQuery (toyRival false) := by
  have bound := rare_corruption_reverses M common ridge positive stationary
  simp only [score, toyQuery, toyRival, Bool.false_eq_true, ↓reduceIte]
  linarith

/-- The common bank and its label are uninformative for this alias's contrast. -/
theorem common_appearance_is_uninformative (M : Bool → Bool → ℝ) :
    signedGain M {true} toyCase (fun _ => 1) toyGold (fieldFeature false (some true)) = 0 := by
  classical
  simp [signedGain, toyGold, toyCase, toyQuery, toyRival, fieldFeature,
    KAM.RaggedFieldRidge.multiplicity]

/-- The toy data can make total corrupted weight an arbitrarily small fraction of total weight. -/
theorem arbitrarily_small_corruption_fraction (ε : ℝ) (positive : 0 < ε) :
    ∃ common : ℝ, 0 < common ∧ 1 / (common + 1) < ε := by
  refine ⟨ε⁻¹, inv_pos.mpr positive, (div_lt_iff₀ (by positivity)).mpr ?_⟩
  rw [mul_add, mul_inv_cancel₀ (ne_of_gt positive)]
  linarith

end KAM.NoisyFieldActivation
