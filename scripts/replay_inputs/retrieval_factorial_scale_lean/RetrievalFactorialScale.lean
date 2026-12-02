import CenterDirectionFactorial
import Mathlib.Data.Finset.Lattice.Fold
import Mathlib.Tactic.FieldSimp

namespace KAM.RetrievalFactorialScale

noncomputable section

open CenterDirectionFactorial
open Finset
open scoped BigOperators

variable {K T : Type*}

def stretch (r : ℝ) (f : K → ℝ) (k : K) : ℝ := r * f k

def scaleScores (r : ℝ) (s : Scores K) : Scores K := ⟨stretch r s.first, stretch r s.second⟩

def before (f : K → ℝ) (ordinal : K → K → Prop) (a b : K) : Prop :=
  f b < f a ∨ (f b = f a ∧ ordinal a b)

/-- Positive score rescaling keeps all query-local strict comparisons and exact ties. -/
theorem native_orders_and_ties (r : ℝ) (hr : 0 < r) (f : K → ℝ) (a b : K) :
    (stretch r f a < stretch r f b ↔ f a < f b) ∧ (stretch r f a = stretch r f b ↔ f a = f b) := by
  constructor
  · exact mul_lt_mul_iff_of_pos_left hr
  · exact mul_right_inj' hr.ne'

/-- Any fixed ordinal tie-break gives the same native ordering relation after rescaling. -/
theorem native_stable_comparator (r : ℝ) (hr : 0 < r) (f : K → ℝ) (ordinal : K → K → Prop) (a b : K) :
    before (stretch r f) ordinal a b ↔ before f ordinal a b := by
  unfold before
  rw [(native_orders_and_ties r hr f b a).1, (native_orders_and_ties r hr f b a).2]

/-- A native strict paired score property is preserved by every positive common scale. -/
theorem native_strict_preserved (paired : K → K → Prop) (r : ℝ) (hr : 0 < r) (s : Scores K) :
    Strict paired (scaleScores r s) ↔ Strict paired s := by
  unfold Strict firstMargin secondMargin contrast
  constructor <;> intro h a b hab <;> specialize h a b hab
  · exact ⟨sub_pos.mpr ((native_orders_and_ties r hr s.first b a).1.mp (sub_pos.mp h.1)),
      sub_pos.mpr ((native_orders_and_ties r hr s.second a b).1.mp (sub_pos.mp h.2))⟩
  · exact ⟨sub_pos.mpr ((native_orders_and_ties r hr s.first b a).1.mpr (sub_pos.mp h.1)),
      sub_pos.mpr ((native_orders_and_ties r hr s.second a b).1.mpr (sub_pos.mp h.2))⟩

theorem center_and_direction_scale (s : Scores K) (r : ℝ) :
    center (scaleScores r s) = stretch r (center s) ∧
    halfDirection (scaleScores r s) = stretch r (halfDirection s) := by
  constructor <;> funext k <;> simp only [center, halfDirection, scaleScores, stretch] <;> ring

theorem contrast_scale (f : K → ℝ) (r : ℝ) (a b : K) :
    contrast (stretch r f) a b = r * contrast f a b := by
  unfold contrast stretch
  ring

theorem hybrid_scale (c d : K → ℝ) (r : ℝ) :
    hybrid (stretch r c) (stretch r d) = scaleScores r (hybrid c d) := by
  have h₁ : (fun k => r * c k + r * d k) = (fun k => r * (c k + d k)) := by
    funext k
    ring
  have h₂ : (fun k => r * c k - r * d k) = (fun k => r * (c k - d k)) := by
    funext k
    ring
  simp only [hybrid, scaleScores, stretch]
  rw [h₁, h₂]
  rfl

/-- In independently rescaled cells, only the new-to-old positive ratio changes rank order. -/
theorem common_scale_factor (old new : Scores K) (α β : ℝ) (ha : 0 < α) (c d : Bool) :
    cell (scaleScores α old) (scaleScores β new) c d =
      scaleScores α (cell old (scaleScores (β / α) new) c d) := by
  have stretchTwice (f : K → ℝ) : stretch α (stretch (β / α) f) = stretch β f := by
    have h : α * (β / α) = β := by
      field_simp [ha.ne']
    funext k
    unfold stretch
    rw [← mul_assoc, h]
  cases c <;> cases d <;>
    simp [cell, (center_and_direction_scale old α).1, (center_and_direction_scale old α).2,
      (center_and_direction_scale new β).1, (center_and_direction_scale new β).2,
      (center_and_direction_scale new (β / α)).1, (center_and_direction_scale new (β / α)).2,
      ← hybrid_scale, stretchTwice]

/-- Every mixed center-only margin compares base direction with the scaled new threshold. -/
theorem center_only_threshold (paired : K → K → Prop) (old new : Scores K) (r : ℝ) (hr : 0 ≤ r) :
    Strict paired (cell old (scaleScores r new) true false) ↔
    ∀ a b, paired a b → r * |contrast (center new) a b| < contrast (halfDirection old) a b := by
  simp only [cell, if_true, Bool.false_eq_true, if_false]
  rw [strict_iff_all_thresholds, (center_and_direction_scale new r).1]
  simp only [contrast_scale, abs_mul, abs_of_nonneg hr]

/-- Every mixed direction-only margin compares the scaled new direction with the base threshold. -/
theorem direction_only_threshold (paired : K → K → Prop) (old new : Scores K) (r : ℝ) :
    Strict paired (cell old (scaleScores r new) false true) ↔
    ∀ a b, paired a b → |contrast (center old) a b| < r * contrast (halfDirection new) a b := by
  simp only [cell, Bool.false_eq_true, if_false, if_true]
  rw [strict_iff_all_thresholds, (center_and_direction_scale new r).2]
  simp only [contrast_scale]

def CenterPass (pairs : Finset T) (gap c : T → ℝ) (r : ℝ) : Prop :=
  ∀ t ∈ pairs, r * |c t| < gap t

def DirectionPass (pairs : Finset T) (gap c : T → ℝ) (r : ℝ) : Prop :=
  ∀ t ∈ pairs, |c t| < r * gap t

def nonzeroCenter (pairs : Finset T) (c : T → ℝ) : Finset T := by
  classical
  exact pairs.filter (fun t => 0 < |c t|)

theorem mem_nonzeroCenter (pairs : Finset T) (c : T → ℝ) (t : T) :
    t ∈ nonzeroCenter pairs c ↔ t ∈ pairs ∧ 0 < |c t| := by
  classical
  simp only [nonzeroCenter, mem_filter]

/-- If every new center contrast is zero, only positive base directions matter. -/
theorem center_zero_caps (pairs : Finset T) (gap c : T → ℝ) (r : ℝ)
    (hz : ∀ t ∈ pairs, c t = 0) :
    CenterPass pairs gap c r ↔ ∀ t ∈ pairs, 0 < gap t := by
  constructor <;> intro h t ht <;> simpa [hz t ht] using h t ht

/-- With a zero base center contrast, only the sign of the new direction matters. -/
theorem direction_zero_caps (pairs : Finset T) (gap c : T → ℝ) (r : ℝ) (hr : 0 < r)
    (hz : ∀ t ∈ pairs, c t = 0) : DirectionPass pairs gap c r ↔ ∀ t ∈ pairs, 0 < gap t := by
  constructor
  · intro h t ht
    have q : 0 < r * gap t := by simpa [hz t ht] using h t ht
    exact pos_of_mul_pos_right q hr.le
  · intro h t ht
    simpa [hz t ht] using mul_pos hr (h t ht)

/-- A finite nonzero list has an exact open upper cutoff for center-only success. -/
theorem center_sharp_upper (pairs : Finset T) (gap c : T → ℝ) (r : ℝ) (hr : 0 ≤ r)
    (someCap : (nonzeroCenter pairs c).Nonempty) :
    CenterPass pairs gap c r ↔
    (∀ t ∈ pairs, 0 < gap t) ∧ r < (nonzeroCenter pairs c).inf' someCap (fun t => gap t / |c t|) := by
  constructor
  · intro h
    constructor
    · intro t ht
      exact (mul_nonneg hr (abs_nonneg _)).trans_lt (h t ht)
    · obtain ⟨t, ht, eq_min⟩ := Finset.exists_mem_eq_inf' someCap (fun t => gap t / |c t|)
      obtain ⟨hp, hc⟩ := (mem_nonzeroCenter pairs c t).mp ht
      rw [eq_min]
      exact (lt_div_iff₀ hc).mpr (h t hp)
  · rintro ⟨pos, below⟩ t ht
    by_cases hc : 0 < |c t|
    · have member := (mem_nonzeroCenter pairs c t).mpr ⟨ht, hc⟩
      exact (lt_div_iff₀ hc).mp (below.trans_le (Finset.inf'_le (fun x => gap x / |c x|) member))
    · have z : |c t| = 0 := le_antisymm (le_of_not_gt hc) (abs_nonneg _)
      simpa [z] using pos t ht

/-- A finite nonempty direction list has an exact open lower cutoff. -/
theorem direction_sharp_lower (pairs : Finset T) (gap c : T → ℝ) (r : ℝ) (hr : 0 < r)
    (somePair : pairs.Nonempty) :
    DirectionPass pairs gap c r ↔
    (∀ t ∈ pairs, 0 < gap t) ∧ pairs.sup' somePair (fun t => |c t| / gap t) < r := by
  constructor
  · intro h
    have hg : ∀ t ∈ pairs, 0 < gap t := by
      intro t ht
      exact pos_of_mul_pos_right ((abs_nonneg _).trans_lt (h t ht)) hr.le
    refine ⟨hg, ?_⟩
    obtain ⟨t, ht, eq_max⟩ := Finset.exists_mem_eq_sup' somePair (fun t => |c t| / gap t)
    rw [eq_max]
    exact (div_lt_iff₀ (hg t ht)).mpr (h t ht)
  · rintro ⟨hg, above⟩ t ht
    exact (div_lt_iff₀ (hg t ht)).mp ((Finset.le_sup' (fun x => |c x| / gap x) ht).trans_lt above)

/-- Either mixed cell is impossible when its relevant directional gap is nonpositive. -/
theorem nonpositive_obstructs_both (pairs : Finset T) (gap c : T → ℝ) (t : T) (member : t ∈ pairs)
    (bad : gap t ≤ 0) (r : ℝ) (hr : 0 ≤ r) : ¬CenterPass pairs gap c r ∧ ¬DirectionPass pairs gap c r := by
  constructor
  · intro h
    exact not_lt_of_ge bad ((mul_nonneg hr (abs_nonneg _)).trans_lt (h t member))
  · intro h
    have upper : r * gap t ≤ 0 := mul_nonpos_of_nonneg_of_nonpos hr bad
    exact not_lt_of_ge upper ((abs_nonneg _).trans_lt (h t member))

/-- Both sharp finite endpoints are excluded by exact strictness. -/
theorem finite_boundary_fails (pairs : Finset T) (gap c : T → ℝ)
    (someCap : (nonzeroCenter pairs c).Nonempty) (somePair : pairs.Nonempty)
    (u l : ℝ) (hu : u = (nonzeroCenter pairs c).inf' someCap (fun t => gap t / |c t|))
    (hl : l = pairs.sup' somePair (fun t => |c t| / gap t)) (pu : 0 ≤ u) (pl : 0 < l) :
    ¬ CenterPass pairs gap c u ∧ ¬ DirectionPass pairs gap c l := by
  constructor
  · intro h
    have bound := ((center_sharp_upper pairs gap c u pu someCap).mp h).2
    exact (ne_of_lt bound) hu
  · intro h
    have bound := ((direction_sharp_lower pairs gap c l pl somePair).mp h).2
    exact (ne_of_lt bound) hl.symm

/-- Center-only can only lose as the new-to-old ratio increases. -/
theorem center_antitone (pairs : Finset T) (gap c : T → ℝ) {x y : ℝ} (h : x ≤ y)
    (pass : CenterPass pairs gap c y) : CenterPass pairs gap c x := by
  intro t ht
  exact (mul_le_mul_of_nonneg_right h (abs_nonneg _)).trans_lt (pass t ht)

/-- Direction-only can only gain as a positive new-to-old ratio increases. -/
theorem direction_monotone (pairs : Finset T) (gap c : T → ℝ) {x y : ℝ} (pos : 0 < x) (h : x ≤ y)
    (pass : DirectionPass pairs gap c x) : DirectionPass pairs gap c y := by
  intro t ht
  have hg := pos_of_mul_pos_right ((abs_nonneg _).trans_lt (pass t ht)) pos.le
  exact (pass t ht).trans_le (mul_le_mul_of_nonneg_right h hg.le)

/-- Score-level monotonicity implies the two-path center effect falls and the direction effect rises. -/
theorem effect_order_from_cell_order (a b : Table) (h00 : a false false = b false false)
    (h11 : a true true = b true true) (hc : b true false ≤ a true false) (hd : a false true ≤ b false true) :
    centerContribution b ≤ centerContribution a ∧ directionContribution a ≤ directionContribution b := by
  constructor <;> simp only [centerContribution, directionContribution] <;> linarith

theorem passValue_le_of_imp {p q : Prop} (h : p → q) : passValue p ≤ passValue q := by
  classical
  by_cases hp : p
  · simp [passValue, hp, h hp]
  · by_cases hq : q <;> simp [passValue, hp, hq]

theorem passRate_le_of_imp (xs : Finset T) (P Q : T → Prop) (h : ∀ t ∈ xs, P t → Q t) :
    cohortMean xs (fun t => passValue (P t)) ≤ cohortMean xs (fun t => passValue (Q t)) := by
  unfold cohortMean
  exact div_le_div_of_nonneg_right (Finset.sum_le_sum (fun t ht => passValue_le_of_imp (h t ht))) (Nat.cast_nonneg _)

def scaleRateTable (xs : Finset T) (oldp newp : T → Prop) (pairs : T → Finset K)
    (gap₀ c₀ gap₁ c₁ : T → K → ℝ) (r : ℝ) : Table :=
  fun centerArm directionArm => cohortMean xs fun t => passValue
    (if centerArm then if directionArm then newp t else CenterPass (pairs t) (gap₀ t) (c₁ t) r
      else if directionArm then DirectionPass (pairs t) (gap₁ t) (c₀ t) r else oldp t)

/-- This specializes the monotone two-path result to any fixed cohort of exact score pairs. -/
theorem cohort_effect_monotone (xs : Finset T) (oldp newp : T → Prop) (pairs : T → Finset K)
    (gap₀ c₀ gap₁ c₁ : T → K → ℝ) {l u : ℝ} (hl : 0 < l) (hlu : l ≤ u) :
    let R := scaleRateTable xs oldp newp pairs gap₀ c₀ gap₁ c₁
    centerContribution (R u) ≤ centerContribution (R l) ∧
    directionContribution (R l) ≤ directionContribution (R u) := by
  dsimp only
  apply effect_order_from_cell_order
  · rfl
  · rfl
  · change cohortMean xs (fun t => passValue (CenterPass (pairs t) (gap₀ t) (c₁ t) u)) ≤
      cohortMean xs (fun t => passValue (CenterPass (pairs t) (gap₀ t) (c₁ t) l))
    exact passRate_le_of_imp _ _ _ (fun t _ => center_antitone (pairs t) (gap₀ t) (c₁ t) hlu)
  · change cohortMean xs (fun t => passValue (DirectionPass (pairs t) (gap₁ t) (c₀ t) l)) ≤
      cohortMean xs (fun t => passValue (DirectionPass (pairs t) (gap₁ t) (c₀ t) u))
    exact passRate_le_of_imp _ _ _ (fun t _ => direction_monotone (pairs t) (gap₁ t) (c₀ t) hl hlu)

/-- Closed positive interval endpoints give the attained extrema of both averaged effects. -/
theorem cohort_interval_envelopes (xs : Finset T) (oldp newp : T → Prop) (pairs : T → Finset K)
    (gap₀ c₀ gap₁ c₁ : T → K → ℝ) {l u r : ℝ} (hl : 0 < l) (beforeR : l ≤ r) (afterR : r ≤ u) :
    let R := scaleRateTable xs oldp newp pairs gap₀ c₀ gap₁ c₁
    (centerContribution (R u) ≤ centerContribution (R r) ∧ centerContribution (R r) ≤ centerContribution (R l)) ∧
    (directionContribution (R l) ≤ directionContribution (R r) ∧ directionContribution (R r) ≤ directionContribution (R u)) := by
  have lo := cohort_effect_monotone xs oldp newp pairs gap₀ c₀ gap₁ c₁ hl beforeR
  have hi := cohort_effect_monotone xs oldp newp pairs gap₀ c₀ gap₁ c₁ (hl.trans_le beforeR) afterR
  exact ⟨⟨hi.1, lo.1⟩, ⟨lo.2, hi.2⟩⟩

/-- Both strict positive and strict negative sign robustness reduce to the appropriate endpoint. -/
theorem cohort_robust_strict_signs (xs : Finset T) (oldp newp : T → Prop) (pairs : T → Finset K)
    (gap₀ c₀ gap₁ c₁ : T → K → ℝ) {l u : ℝ} (hl : 0 < l) (hlu : l ≤ u) :
    let R := scaleRateTable xs oldp newp pairs gap₀ c₀ gap₁ c₁
    ((∀ r ∈ Set.Icc l u, 0 < centerContribution (R r)) ↔ 0 < centerContribution (R u)) ∧
    ((∀ r ∈ Set.Icc l u, centerContribution (R r) < 0) ↔ centerContribution (R l) < 0) ∧
    ((∀ r ∈ Set.Icc l u, 0 < directionContribution (R r)) ↔ 0 < directionContribution (R l)) ∧
    ((∀ r ∈ Set.Icc l u, directionContribution (R r) < 0) ↔ directionContribution (R u) < 0) := by
  dsimp only
  have env (r : ℝ) (h : r ∈ Set.Icc l u) :=
    cohort_interval_envelopes xs oldp newp pairs gap₀ c₀ gap₁ c₁ hl h.1 h.2
  refine ⟨⟨fun h => h u ⟨hlu, le_rfl⟩, fun h r hr => h.trans_le (env r hr).1.1⟩,
    ⟨fun h => h l ⟨le_rfl, hlu⟩, fun h r hr => (env r hr).1.2.trans_lt h⟩,
    ⟨fun h => h l ⟨le_rfl, hlu⟩, fun h r hr => h.trans_le (env r hr).2.1⟩,
    ⟨fun h => h u ⟨hlu, le_rfl⟩, fun h r hr => (env r hr).2.2.trans_lt h⟩⟩

/-- Full native gain is ratio-independent; ranges for the interaction can use the mixed endpoint bounds. -/
theorem interaction_endpoint_bounds (l r u : Table) (h00 : r false false = l false false)
    (h11 : r true true = l true true) (cl : r true false ≤ l true false) (ch : u true false ≤ r true false)
    (dl : l false true ≤ r false true) (dh : r false true ≤ u false true) :
    l true true + l false false - l true false - u false true ≤ interaction r ∧
    interaction r ≤ l true true + l false false - u true false - l false true ∧
    centerContribution r + directionContribution r = l true true - l false false := by
  refine ⟨?_, ?_, ?_⟩
  · unfold interaction
    linarith
  · unfold interaction
    linarith
  · rw [contribution_sum, h00, h11]

/-- Concrete single-comparison checklist. Both diagonals pass at every positive scale. -/
def witness (r : ℝ) : Table :=
  fun c d => if c then (if d then 1 else passValue (r < 2))
    else (if d then passValue ((1 / 2 : ℝ) < 2 * r) else 1)

def witnessPair (left right : Bool) : Prop := left = true ∧ right = false

def witnessOld : Scores Bool :=
  ⟨fun k => if k then 5 / 2 else 0, fun k => if k then -(3 / 2) else 0⟩

def witnessNew : Scores Bool :=
  ⟨fun k => if k then 3 else 0, fun k => if k then -1 else 0⟩

/-- The exact threshold witness is realized by two explicit raw score pairs. -/
theorem explicit_witness_is_scores (r : ℝ) (hr : 0 < r) :
    (fun c d => passValue (Strict witnessPair (cell witnessOld (scaleScores r witnessNew) c d))) = witness r := by
  classical
  have onlyPair (P : Bool → Bool → Prop) : (∀ a b, witnessPair a b → P a b) ↔ P true false := by
    constructor
    · intro h
      exact h true false ⟨rfl, rfl⟩
    · rintro h a b ⟨rfl, rfl⟩
      exact h
  have oldPass : Strict witnessPair witnessOld := by
    rintro a b ⟨rfl, rfl⟩
    norm_num [firstMargin, secondMargin, contrast, witnessOld]
  have newPass : Strict witnessPair (scaleScores r witnessNew) := by
    apply (native_strict_preserved witnessPair r hr witnessNew).mpr
    rintro a b ⟨rfl, rfl⟩
    norm_num [firstMargin, secondMargin, contrast, witnessNew]
  have cPass : Strict witnessPair (cell witnessOld (scaleScores r witnessNew) true false) ↔ r < 2 := by
    rw [center_only_threshold _ _ _ _ hr.le, onlyPair]
    norm_num [contrast, center, halfDirection, witnessOld, witnessNew]
  have dPass : Strict witnessPair (cell witnessOld (scaleScores r witnessNew) false true) ↔ (1 / 2 : ℝ) < 2 * r := by
    rw [direction_only_threshold, onlyPair]
    norm_num [contrast, center, halfDirection, witnessOld, witnessNew, mul_comm]
    rw [abs_of_nonneg (by norm_num : 0 ≤ (1 / 2 : ℝ))]
  funext c d
  cases c <;> cases d
  · rw [(cell_observability witnessOld (scaleScores r witnessNew)).1]
    simp [witness, passValue, oldPass]
  · rw [propext dPass]
    rfl
  · rw [propext cPass]
    rfl
  · rw [(cell_observability witnessOld (scaleScores r witnessNew)).2.1]
    simp [witness, passValue, newPass]

/-- The two-path effects change, and interaction can dip strictly below both interval endpoints. -/
theorem explicit_interior_witness :
    interaction (witness (1 / 8)) = 1 ∧ interaction (witness 1) = 0 ∧ interaction (witness 4) = 1 ∧
    centerContribution (witness (1 / 8)) = 1/2 ∧ centerContribution (witness 4) = -(1/2) := by
  classical
  norm_num [witness, interaction, centerContribution, passValue]

end

end KAM.RetrievalFactorialScale
