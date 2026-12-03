import RaggedFieldRidge

open scoped BigOperators

namespace KAM.RaggedFieldDynamics

open KAM.RaggedFieldRidge

abbrev Weights (Site : Type*) := Site → Site → ℝ
abbrev Gain (Site : Type*) := ℕ → Weights Site → Weights Site

variable {Site Example : Type*}

/-- A simultaneous additive update with coordinatewise ridge retention. -/
noncomputable def path (retention : ℕ → ℝ) (gain : Gain Site) : ℕ → Weights Site
  | 0 => fun _ _ => 0
  | n + 1 => fun i j => retention n * path retention gain n i j + gain n (path retention gain n) i j

/-- Data signs hold at every state, together with exact positive support of the coordinate drive. -/
structure SignedGain (gain : Gain Site) (active : ℕ → Site → Prop)
    (cross : ℕ → Site → Site → Prop) : Prop where
  diagonal : ∀ t w i, 0 ≤ gain t w i i ∧ (0 < gain t w i i ↔ active t i)
  offDiagonal : ∀ t w i j, i ≠ j →
    gain t w i j ≤ 0 ∧ (gain t w i j < 0 ↔ cross t i j)
  crossActivates : ∀ t i j, i ≠ j → cross t i j → active t i

def SeenBy {α : Type*} (event : ℕ → α → Prop) (age : ℕ) (coordinate : α) : Prop :=
  ∃ t < age, event t coordinate

private theorem seen_succ {α : Type*} (event : ℕ → α → Prop) (n : ℕ) (key : α) :
    SeenBy event (n + 1) key ↔ SeenBy event n key ∨ event n key := by
  constructor
  · rintro ⟨t, ht, hit⟩
    by_cases eq : t = n
    · exact Or.inr (eq ▸ hit)
    · exact Or.inl ⟨t, by omega, hit⟩
  · rintro (⟨t, ht, hit⟩ | ht)
    · exact ⟨t, by omega, hit⟩
    · exact ⟨n, by omega, ht⟩

private theorem nonnegative_step {r old drive : ℝ} (hr : 0 < r)
    (ho : 0 ≤ old) (hd : 0 ≤ drive) :
    0 ≤ r * old + drive ∧ (0 < r * old + drive ↔ 0 < old ∨ 0 < drive) := by
  have hRet := mul_nonneg (le_of_lt hr) ho
  refine ⟨add_nonneg hRet hd, ?_⟩
  constructor
  · intro h
    by_cases hp : 0 < old
    · exact Or.inl hp
    · have hZero := le_antisymm (le_of_not_gt hp) ho
      exact Or.inr (by simpa [hZero] using h)
  · rintro (hp | hp)
    · exact add_pos_of_pos_of_nonneg (mul_pos hr hp) hd
    · exact add_pos_of_nonneg_of_pos hRet hp

private theorem nonpositive_step {r old drive : ℝ} (hr : 0 < r) (ho : old ≤ 0) (hd : drive ≤ 0) :
    r * old + drive ≤ 0 ∧ (r * old + drive < 0 ↔ old < 0 ∨ drive < 0) := by
  have hRet := mul_nonpos_of_nonneg_of_nonpos (le_of_lt hr) ho
  refine ⟨add_nonpos hRet hd, ?_⟩
  constructor
  · intro h
    by_cases hn : old < 0
    · exact Or.inl hn
    · have hZero := le_antisymm ho (le_of_not_gt hn)
      exact Or.inr (by simpa [hZero] using h)
  · rintro (hn | hn)
    · exact add_neg_of_neg_of_nonpos (mul_neg_of_pos_of_neg hr hn) hd
    · exact add_neg_of_nonpos_of_neg hRet hn

variable {retention : ℕ → ℝ} {gain : Gain Site}
  {active : ℕ → Site → Prop} {cross : ℕ → Site → Site → Prop}

/-- From zero, a diagonal is positive exactly after its first discriminating batch. -/
theorem diagonal_history (law : SignedGain gain active cross)
    (positive : ∀ n, 0 < retention n) (n : ℕ) (i : Site) :
    0 ≤ path retention gain n i i ∧
      (0 < path retention gain n i i ↔ SeenBy active n i) := by
  induction n with
  | zero =>
    simp [path, SeenBy]
  | succ n ih =>
    obtain ⟨gWeak, gStrict⟩ := law.diagonal n (path retention gain n) i
    obtain ⟨hWeak, hStrict⟩ := nonnegative_step (positive n) ih.1 gWeak
    exact ⟨hWeak, hStrict.trans ((or_congr ih.2 gStrict).trans (seen_succ active n i).symm)⟩

/-- A cross coordinate becomes negative exactly when an eligible misuse has been encountered. -/
theorem cross_history (law : SignedGain gain active cross)
    (positive : ∀ n, 0 < retention n) (n : ℕ) {i j : Site} (different : i ≠ j) :
    path retention gain n i j ≤ 0 ∧
      (path retention gain n i j < 0 ↔ SeenBy (fun t (p : Site × Site) => cross t p.1 p.2) n (i, j)) := by
  induction n with
  | zero =>
    simp [path, SeenBy]
  | succ n ih =>
    obtain ⟨gWeak, gStrict⟩ := law.offDiagonal n (path retention gain n) i j different
    obtain ⟨hWeak, hStrict⟩ := nonpositive_step (positive n) ih.1 gWeak
    exact ⟨hWeak, hStrict.trans ((or_congr ih.2 gStrict).trans
      (seen_succ (fun t (p : Site × Site) => cross t p.1 p.2) n (i, j)).symm)⟩

/-- The first activating update moves a previously zero diagonal strictly above zero. -/
theorem first_hit_update (law : SignedGain gain active cross)
    (positive : ∀ n, 0 < retention n) {n : ℕ} {i : Site}
    (noEarlier : ¬ SeenBy active n i) (hitNow : active n i) :
    path retention gain n i i = 0 ∧ 0 < path retention gain (n + 1) i i := by
  obtain ⟨weak, strict⟩ := diagonal_history law positive n i
  refine ⟨le_antisymm (le_of_not_gt fun p => noEarlier (strict.mp p)) weak, ?_⟩
  exact (diagonal_history law positive (n + 1) i).2.mpr ⟨n, by omega, hitNow⟩

/-- A once-positive diagonal stays positive even through batches with no new contrast. -/
theorem activation_persists (law : SignedGain gain active cross)
    (positive : ∀ t, 0 < retention t) {m n : ℕ} {i : Site} (ages : m ≤ n)
    (learned : 0 < path retention gain m i i) : 0 < path retention gain n i i := by
  obtain ⟨t, ht, seen⟩ := (diagonal_history law positive m i).2.mp learned
  exact (diagonal_history law positive n i).2.mpr ⟨t, lt_of_lt_of_le ht ages, seen⟩

/-- An alias with no prior discriminating batch still has a zero row. -/
theorem zero_row_before_first_hit (law : SignedGain gain active cross)
    (positive : ∀ t, 0 < retention t) {n : ℕ} {i : Site}
    (notSeen : ¬ SeenBy active n i) (j : Site) : path retention gain n i j = 0 := by
  by_cases equal : i = j
  · subst j
    obtain ⟨weak, strict⟩ := diagonal_history law positive n i
    exact le_antisymm (le_of_not_gt (fun hp => notSeen (strict.mp hp))) weak
  · obtain ⟨weak, strict⟩ := cross_history law positive n equal
    have notNeg : ¬ path retention gain n i j < 0 := by
      intro hp
      obtain ⟨t, ht, observed⟩ := strict.mp hp
      exact notSeen ⟨t, ht, law.crossActivates t i j equal observed⟩
    exact le_antisymm weak (le_of_not_gt notNeg)

private theorem field_order (law : SignedGain gain active cross) (positive : ∀ t, 0 < retention t)
    (n : ℕ) (i j : Site) :
    path retention gain n i j ≤ path retention gain n i i ∧
      (path retention gain n i j < path retention gain n i i ↔ SeenBy active n i ∧ j ≠ i) := by
  by_cases equal : i = j
  · subst j
    simp
  · obtain ⟨crossWeak, _⟩ := cross_history law positive n equal
    obtain ⟨diagWeak, diagStrict⟩ := diagonal_history law positive n i
    refine ⟨crossWeak.trans diagWeak, ?_⟩
    constructor
    · intro h
      refine ⟨?_, Ne.symm equal⟩
      by_contra noHit
      rw [zero_row_before_first_hit law positive noHit j, zero_row_before_first_hit law positive noHit i] at h
      exact (lt_irrefl 0) h
    · exact fun h => crossWeak.trans_lt (diagStrict.mpr h.1)

def Separated (active : ℕ → Site → Prop) (n : ℕ) (q k : Cell Site) : Prop :=
  (SeenBy active n q.1 ∧ k.1 ≠ q.1) ∨ (SeenBy active n q.2 ∧ k.2 ≠ q.2)

/-- The exact current ranking gap depends on whether a mismatched field has been hit. -/
theorem candidate_comparison (law : SignedGain gain active cross)
    (positive : ∀ t, 0 < retention t) (n : ℕ) (q k : Cell Site) :
    score (path retention gain n) q k ≤ score (path retention gain n) q q ∧
      (score (path retention gain n) q k < score (path retention gain n) q q ↔
        Separated active n q k) := by
  obtain ⟨wA, sA⟩ := field_order law positive n q.1 k.1
  obtain ⟨wB, sB⟩ := field_order law positive n q.2 k.2
  refine ⟨add_le_add wA wB, ?_⟩
  constructor
  · intro strict
    by_cases a : path retention gain n q.1 k.1 < path retention gain n q.1 q.1
    · exact Or.inl (sA.mp a)
    · by_cases b : path retention gain n q.2 k.2 < path retention gain n q.2 q.2
      · exact Or.inr (sB.mp b)
      · have eA := le_antisymm wA (le_of_not_gt a)
        have eB := le_antisymm wB (le_of_not_gt b)
        unfold score at strict
        rw [eA, eB] at strict
        exact False.elim ((lt_irrefl _) strict)
  · rintro (a | b)
    · exact add_lt_add_of_lt_of_le (sA.mpr a) wB
    · exact add_lt_add_of_le_of_lt wA (sB.mpr b)

/-- The entire held strict-top-one event is a finite hitting criterion on activated fields. -/
theorem held_bank_hitting_iff {Slot : Type*} (law : SignedGain gain active cross)
    (positive : ∀ t, 0 < retention t) (n : ℕ) (carrier : Slot → Cell Site)
    (bank : Finset Slot) (gold : Slot) :
    (∀ k ∈ bank, k ≠ gold →
      score (path retention gain n) (carrier gold) (carrier k) <
      score (path retention gain n) (carrier gold) (carrier gold)) ↔
    ∀ k ∈ bank, k ≠ gold → Separated active n (carrier gold) (carrier k) := by
  constructor
  · intro h k hk diff
    exact (candidate_comparison law positive n (carrier gold) (carrier k)).2.mp (h k hk diff)
  · intro h k hk diff
    exact (candidate_comparison law positive n (carrier gold) (carrier k)).2.mpr (h k hk diff)

/-- Strict whole-bank success, once attained, persists on the same bank. -/
theorem held_success_persists {Slot : Type*} (law : SignedGain gain active cross)
    (positive : ∀ t, 0 < retention t) {m n : ℕ} (ages : m ≤ n) (carrier : Slot → Cell Site)
    (bank : Finset Slot) (gold : Slot)
    (earlier : ∀ k ∈ bank, k ≠ gold →
      score (path retention gain m) (carrier gold) (carrier k) <
      score (path retention gain m) (carrier gold) (carrier gold)) :
    ∀ k ∈ bank, k ≠ gold →
      score (path retention gain n) (carrier gold) (carrier k) <
      score (path retention gain n) (carrier gold) (carrier gold) := by
  apply (held_bank_hitting_iff law positive n carrier bank gold).mpr
  intro k hk different
  have prior := (held_bank_hitting_iff law positive m carrier bank gold).mp earlier k hk different
  rcases prior with ⟨⟨t, ht, seen⟩, mismatch⟩ | ⟨⟨t, ht, seen⟩, mismatch⟩
  · exact Or.inl ⟨⟨t, lt_of_lt_of_le ht ages, seen⟩, mismatch⟩
  · exact Or.inr ⟨⟨t, lt_of_lt_of_le ht ages, seen⟩, mismatch⟩

/-- At a step without an activating comparison, the entire row receives only ridge retention. -/
theorem inactive_step_row_scales (law : SignedGain gain active cross)
    {n : ℕ} {i : Site} (inactive : ¬ active n i) (j : Site) :
    path retention gain (n + 1) i j = retention n * path retention gain n i j := by
  have hZero : gain n (path retention gain n) i j = 0 := by
    by_cases eq : i = j
    · subst j
      obtain ⟨weak, strict⟩ := law.diagonal n (path retention gain n) i
      exact le_antisymm (le_of_not_gt (fun hp => inactive (strict.mp hp))) weak
    · obtain ⟨weak, strict⟩ := law.offDiagonal n (path retention gain n) i j eq
      exact le_antisymm weak (le_of_not_gt (fun hn => inactive (law.crossActivates n i j eq (strict.mp hn))))
  simp only [path, hZero, add_zero]

/-- At the exact unit ridge step, an inactive batch erases the previously learned row. -/
theorem zero_retention_forgets (law : SignedGain gain active cross)
    {n : ℕ} {i : Site} (inactive : ¬ active n i) (boundary : retention n = 0) (j : Site) :
    path retention gain (n + 1) i j = 0 := by
  rw [inactive_step_row_scales law inactive, boundary, zero_mul]

/-- If retention is negative, a positive previously learned diagonal flips on an inactive batch. -/
theorem negative_retention_can_reverse (law : SignedGain gain active cross)
    {n : ℕ} {i : Site} (inactive : ¬ active n i) (past : 0 < path retention gain n i i)
    (overstep : retention n < 0) : path retention gain (n + 1) i i < 0 := by
  rw [inactive_step_row_scales law inactive]
  exact mul_neg_of_neg_of_pos overstep past

section ExactGradient

variable [DecidableEq Site]

noncomputable def negativeDataGradient (M : Weights Site) (batch : Finset Example)
    (cases : Example → TrainingCase Site) (weights : Example → ℝ) (i j : Site) : ℝ :=
  weightedMean M batch cases weights (fun e k =>
    multiplicity (cases e).query (cases e).query i j - multiplicity (cases e).query k i j)

omit [DecidableEq Site] in
private theorem nonnegative_mean_and_support (M : Weights Site) (batch : Finset Example)
    (cases : Example → TrainingCase Site) (weights : Example → ℝ)
    (quantity : Example → Cell Site → ℝ) (weightPos : ∀ e ∈ batch, 0 < weights e)
    (weak : ∀ e ∈ batch, ∀ k ∈ (cases e).bank, 0 ≤ quantity e k) :
    0 ≤ weightedMean M batch cases weights quantity ∧
      (0 < weightedMean M batch cases weights quantity ↔
        ∃ e ∈ batch, ∃ k ∈ (cases e).bank, 0 < quantity e k) := by
  classical
  have eachNonnegative (e : Example) (he : e ∈ batch) (k : Cell Site) (hk : k ∈ (cases e).bank) :
      0 ≤ weights e * probability M (cases e) k * quantity e k :=
    mul_nonneg (le_of_lt (mul_pos (weightPos e he) (probability_pos M (cases e) k))) (weak e he k hk)
  have eachRow (e : Example) (he : e ∈ batch) :
      0 ≤ ∑ k ∈ (cases e).bank, weights e * probability M (cases e) k * quantity e k :=
    Finset.sum_nonneg (eachNonnegative e he)
  refine ⟨Finset.sum_nonneg eachRow, ?_⟩
  constructor
  · intro hp
    by_contra absent
    have hZero : weightedMean M batch cases weights quantity = 0 := by
      unfold weightedMean
      apply Finset.sum_eq_zero
      intro e he
      apply Finset.sum_eq_zero
      intro k hk
      have hq : quantity e k = 0 := le_antisymm
        (le_of_not_gt (fun positive => absent ⟨e, he, k, hk, positive⟩)) (weak e he k hk)
      simp [hq]
    exact (ne_of_gt hp) hZero
  · rintro ⟨e, he, k, hk, positive⟩
    apply Finset.sum_pos' eachRow
    refine ⟨e, he, Finset.sum_pos' (eachNonnegative e he) ?_⟩
    exact ⟨k, hk, mul_pos (mul_pos (weightPos e he) (probability_pos M (cases e) k)) positive⟩

noncomputable def gradientGain (rate : ℕ → ℝ) (batches : ℕ → Finset Example)
    (cases : Example → TrainingCase Site) (weights : ℕ → Example → ℝ) : Gain Site :=
  fun n M i j => rate n * negativeDataGradient M (batches n) cases (weights n) i j

/-- E652's count interpretation implies exact data-gradient signs at every finite state. -/
theorem loss_gradient_has_history_law (rate : ℕ → ℝ) (batches : ℕ → Finset Example)
    (cases : Example → TrainingCase Site) (weights : ℕ → Example → ℝ)
    (ratePos : ∀ n, 0 < rate n) (weightPos : ∀ n e, e ∈ batches n → 0 < weights n e) :
    SignedGain (gradientGain rate batches cases weights)
      (fun n => Activated (batches n) cases) (fun n => CrossObserved (batches n) cases) := by
  constructor
  · intro n M i
    let obs := fun e k =>
      multiplicity (cases e).query (cases e).query i i - multiplicity (cases e).query k i i
    obtain ⟨weak, strict⟩ := nonnegative_mean_and_support M (batches n) cases (weights n) obs
      (weightPos n) (fun e _ k _ => (diagonal_multiplicity_drop (cases e).query k i).1)
    change 0 ≤ rate n * weightedMean M (batches n) cases (weights n) obs ∧
      (0 < rate n * weightedMean M (batches n) cases (weights n) obs ↔ Activated (batches n) cases i)
    refine ⟨mul_nonneg (le_of_lt (ratePos n)) weak, ?_⟩
    rw [mul_pos_iff_of_pos_left (ratePos n), strict]
    simp only [obs, Activated, (diagonal_multiplicity_drop _ _ _).2]
  · intro n M i j different
    let obs := fun e k => multiplicity (cases e).query k i j
    obtain ⟨weak, strict⟩ := nonnegative_mean_and_support M (batches n) cases (weights n) obs
      (weightPos n) (fun e _ k _ => multiplicity_nonneg (cases e).query k i j)
    have hGain : gradientGain rate batches cases weights n M i j =
        -(rate n * weightedMean M (batches n) cases (weights n) obs) := by
      simp only [gradientGain, negativeDataGradient, gold_cross_multiplicity_zero _ different,
        zero_sub, weightedMean, mul_neg, Finset.sum_neg_distrib, obs]
    rw [hGain]
    refine ⟨neg_nonpos_of_nonneg (mul_nonneg (le_of_lt (ratePos n)) weak), ?_⟩
    rw [neg_lt_zero, mul_pos_iff_of_pos_left (ratePos n), strict]
    simp only [obs, CrossObserved, positive_multiplicity_iff_use]
  · intro n i j different observed
    obtain ⟨e, he, k, hk, use⟩ := observed
    refine ⟨e, he, k, hk, ?_⟩
    rcases use with ⟨hq, hk⟩ | ⟨hq, hk⟩
    · exact Or.inl ⟨hq, fun h => different (h.symm.trans hk)⟩
    · exact Or.inr ⟨hq, fun h => different (h.symm.trans hk)⟩

noncomputable def gdPath (rate : ℕ → ℝ) (ridge : ℝ) (batches : ℕ → Finset Example)
    (cases : Example → TrainingCase Site) (weights : ℕ → Example → ℝ) : ℕ → Weights Site :=
  path (fun n => 1 - rate n * ridge) (gradientGain rate batches cases weights)

/-- The recurrence equals exact simultaneous plain GD for the checked coordinate loss. -/
theorem gd_recurrence_is_exact_coordinate_step (rate : ℕ → ℝ) (ridge : ℝ)
    (batches : ℕ → Finset Example) (cases : Example → TrainingCase Site)
    (weights : ℕ → Example → ℝ) (n : ℕ) (i j : Site) :
    let M := gdPath rate ridge batches cases weights n
    gdPath rate ridge batches cases weights (n + 1) i j =
      M i j - rate n * deriv (coordinateSlice M (batches n) cases (weights n) ridge i j) 0 := by
  dsimp only
  rw [(training_coordinate_derivative _ (batches n) cases (weights n) ridge i j).deriv]
  simp only [gdPath, path, gradientGain, negativeDataGradient]
  ring

/-- Specialization of the time-indexed hitting criterion to the actual ragged-bank loss. -/
theorem gd_held_bank_hitting_iff {Slot : Type*} (rate : ℕ → ℝ) (ridge : ℝ)
    (batches : ℕ → Finset Example) (cases : Example → TrainingCase Site)
    (weights : ℕ → Example → ℝ) (ratePos : ∀ n, 0 < rate n)
    (retentionPos : ∀ n, rate n * ridge < 1)
    (weightPos : ∀ n e, e ∈ batches n → 0 < weights n e)
    (n : ℕ) (carrier : Slot → Cell Site) (bank : Finset Slot) (gold : Slot) :
    (∀ k ∈ bank, k ≠ gold →
      score (gdPath rate ridge batches cases weights n) (carrier gold) (carrier k) <
      score (gdPath rate ridge batches cases weights n) (carrier gold) (carrier gold)) ↔
    ∀ k ∈ bank, k ≠ gold → Separated (fun t => Activated (batches t) cases)
      n (carrier gold) (carrier k) :=
  held_bank_hitting_iff (loss_gradient_has_history_law rate batches cases weights ratePos weightPos)
    (fun n => sub_pos.mpr (retentionPos n)) n carrier bank gold

end ExactGradient

def toyBatches (hasContrast : Bool) (n : ℕ) : Finset (Fin 2) :=
  if hasContrast = true ∧ n = 1 then {1} else quietTraining

/-- The matched histories have the same number of examples, the same query, and
the same candidate count in every batch. -/
theorem toy_appearances_and_counts_match (n : ℕ) :
    (toyBatches true n).card = 1 ∧ (toyBatches false n).card = 1 ∧
      ∀ e : Fin 2, (toyCases e).query = (0, 1) ∧ (toyCases e).bank.card = 2 := by
  refine ⟨?_, ?_, ?_⟩
  · by_cases step : n = 1 <;> simp [toyBatches, quietTraining, step]
  · simp [toyBatches, quietTraining]
  · intro e
    by_cases zero : e = 0 <;> simp [toyCases, zero, quietCase, addedCase]

private theorem toy_second_batch_discriminates_first :
    Activated (toyBatches true 1) toyCases 0 :=
  ⟨1, by decide, (1, 1), by decide, Or.inl ⟨rfl, by decide⟩⟩

private theorem toy_second_batch_inactive_second :
    ¬ Activated (toyBatches true 1) toyCases 1 := by
  rintro ⟨e, he, k, hk, changes⟩
  have hE : e = 1 := by simpa [toyBatches] using he
  subst e
  have hK : k = (0, 1) ∨ k = (1, 1) := by simpa [toyCases, addedCase] using hk
  rcases hK with rfl | rfl <;> simp [ChangesIdentity, toyCases, addedCase] at changes

/-- Matched query appearances, with and without a new activating contrast. The ragged held
bank stays tied on the repeat arm and is retrieved strictly on the contrast arm. -/
theorem toy_appearance_vs_discrimination (rate ridge : ℝ) (ratePos : 0 < rate)
    (retentionPos : rate * ridge < 1) :
    let before := gdPath (fun _ => rate) ridge (toyBatches true) toyCases (fun _ _ => 1) 1
    let contrast := gdPath (fun _ => rate) ridge (toyBatches true) toyCases (fun _ _ => 1) 2
    let repeated := gdPath (fun _ => rate) ridge (toyBatches false) toyCases (fun _ _ => 1) 2
    score before (0, 1) (1, 1) = score before (0, 1) (0, 1) ∧
      score repeated (0, 1) (1, 1) = score repeated (0, 1) (0, 1) ∧
      ∀ k ∈ raggedHeld, k ≠ (0, 1) → score contrast (0, 1) k < score contrast (0, 1) (0, 1) := by
  dsimp only
  obtain ⟨_, initialInactive, initialActive, _, _⟩ := toy_occurrence_is_not_activation
  let law := fun hasContrast => loss_gradient_has_history_law (fun _ => rate) (toyBatches hasContrast)
    toyCases (fun _ _ => 1) (fun _ => ratePos) (fun _ _ _ => one_pos)
  have hRet : 0 < 1 - rate * ridge := sub_pos.mpr retentionPos
  have hBefore : ¬ SeenBy (fun t => Activated (toyBatches true t) toyCases) 1 0 := by
    rintro ⟨t, ht, hit⟩
    have eq : t = 0 := by omega
    subst t
    exact initialInactive (by simpa [toyBatches] using hit)
  have hRepeat : ¬ SeenBy (fun t => Activated (toyBatches false t) toyCases) 2 0 := by
    rintro ⟨t, _, hit⟩
    exact initialInactive (by simpa [toyBatches] using hit)
  refine ⟨?_, ?_, ?_⟩
  · have h := zero_row_before_first_hit (law true) (fun _ => hRet) hBefore
    change ∀ j, gdPath (fun _ => rate) ridge (toyBatches true) toyCases (fun _ _ => 1) 1 0 j = 0 at h
    simp only [score, h, zero_add]
  · have h := zero_row_before_first_hit (law false) (fun _ => hRet) hRepeat
    change ∀ j, gdPath (fun _ => rate) ridge (toyBatches false) toyCases (fun _ _ => 1) 2 0 j = 0 at h
    simp only [score, h, zero_add]
  · intro k _ wrong
    apply (candidate_comparison (law true) (fun _ => hRet) 2 (0, 1) k).2.mpr
    by_cases first : k.1 = 0
    · exact Or.inr ⟨⟨0, by decide, by simpa [toyBatches] using initialActive⟩,
        fun equal => wrong (Prod.ext first equal)⟩
    · exact Or.inl ⟨⟨1, by decide, toy_second_batch_discriminates_first⟩, first⟩

/-- A real two-batch clean-label path exhibits both boundary failure modes. -/
theorem toy_inactive_batch_boundary (rate ridge : ℝ) (ratePos : 0 < rate) :
    let W := gdPath (fun _ => rate) ridge (toyBatches true) toyCases (fun _ _ => 1)
    0 < W 1 1 1 ∧ (rate * ridge = 1 → W 2 1 1 = 0) ∧
      (1 < rate * ridge → W 2 1 1 < 0) := by
  dsimp only
  let law := loss_gradient_has_history_law (fun _ => rate) (toyBatches true)
    toyCases (fun _ _ => 1) (fun _ => ratePos) (fun _ _ _ => one_pos)
  have initial : Activated (toyBatches true 0) toyCases 1 := by
    simpa [toyBatches] using toy_occurrence_is_not_activation.2.2.1
  have gPos := (law.diagonal 0
    (gdPath (fun _ => rate) ridge (toyBatches true) toyCases (fun _ _ => 1) 0) 1).2.mpr initial
  have p : 0 < gdPath (fun _ => rate) ridge (toyBatches true) toyCases (fun _ _ => 1) 1 1 1 := by
    simpa only [gdPath, path, mul_zero, zero_add] using gPos
  refine ⟨p, fun boundary => ?_, fun overshoot => ?_⟩
  · exact zero_retention_forgets (retention := fun _ => 1 - rate * ridge) law
      toy_second_batch_inactive_second (by simp [boundary]) 1
  · exact negative_retention_can_reverse (retention := fun _ => 1 - rate * ridge) law
      toy_second_batch_inactive_second p (sub_neg.mpr overshoot)

end KAM.RaggedFieldDynamics
