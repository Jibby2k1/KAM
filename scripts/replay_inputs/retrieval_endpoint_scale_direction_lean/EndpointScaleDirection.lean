import TwinSharedBias
import Mathlib.Tactic.NormNum

namespace KAM.EndpointScaleDirection

noncomputable section

open TwinSharedBias
open Finset

variable {Key Index : Type*}

def scale (r : ℝ) (s : Key → ℝ) (k : Key) : ℝ := r * s k

def firstDirected (first : Key → ℝ) (p : Key × Key) : ℝ := first p.1 - first p.2

def secondDirected (second : Key → ℝ) (p : Key × Key) : ℝ := second p.2 - second p.1

def stableBefore (s : Key → ℝ) (earlier : Key → Key → Prop) (x y : Key) : Prop :=
  s y < s x ∨ (s y = s x ∧ earlier x y)

def Oracle (pairs : Key × Key → Prop) (first second : Key → ℝ) : Prop :=
  ∃ bias : Key → ℝ, ∀ p, pairs p → 0 < firstMargin first bias p ∧ 0 < secondMargin second bias p

/-- Positive endpoint scaling leaves local score order and ties intact. -/
theorem native_orders_ties (r : ℝ) (hr : 0 < r) (s : Key → ℝ) (x y : Key) :
    (scale r s x < scale r s y ↔ s x < s y) ∧ (scale r s x = scale r s y ↔ s x = s y) := by
  exact ⟨mul_lt_mul_iff_of_pos_left hr, mul_right_inj' hr.ne'⟩

/-- Any fixed ordinal tie-break retains the same comparator. -/
theorem same_native_stable_order (r : ℝ) (hr : 0 < r) (s : Key → ℝ) (earlier : Key → Key → Prop) (x y : Key) :
    stableBefore (scale r s) earlier x y ↔ stableBefore s earlier x y := by
  rw [stableBefore, stableBefore, (native_orders_ties r hr s y x).1, (native_orders_ties r hr s y x).2]

/-- The paired comparison sees the sum of the two separately scaled directed margins. -/
theorem directional_scaling (first second : Key → ℝ) (α β : ℝ) (p : Key × Key) :
    directionalGap (scale α first) (scale β second) p = α * firstDirected first p + β * secondDirected second p := by
  unfold directionalGap scale firstDirected secondDirected
  ring

/-- Within-checkpoint ratio condition for an unrestricted common key bias to succeed. -/
theorem oracle_ratio_iff (pairs : Key × Key → Prop) (first second : Key → ℝ) (r : ℝ) :
    Oracle pairs (scale r first) second ↔
    ∀ p, pairs p → 0 < r * firstDirected first p + secondDirected second p := by
  rw [Oracle, common_strict_margin_iff]
  have h (p : Key × Key) : directionalGap (scale r first) second p =
      r * firstDirected first p + secondDirected second p := by
    unfold directionalGap scale firstDirected secondDirected
    ring
  simp only [h]

/-- Taking the second row's positive scale as unit loses no oracle information. -/
theorem oracle_two_scales (pairs : Key × Key → Prop) (first second : Key → ℝ) (α β : ℝ) (hb : 0 < β) :
    Oracle pairs (scale α first) (scale β second) ↔ Oracle pairs (scale (α / β) first) second := by
  rw [Oracle, common_strict_margin_iff, oracle_ratio_iff]
  simp only [directional_scaling]
  have norm (p : Key × Key) :
      β * ((α / β) * firstDirected first p + secondDirected second p) =
        α * firstDirected first p + β * secondDirected second p := by
    have h : β * (α / β) = α := by field_simp [hb.ne']
    rw [mul_add, ← mul_assoc, h]
  constructor
  · intro h p hp
    have pos := h p hp
    rw [← norm p] at pos
    exact pos_of_mul_pos_right pos hb.le
  · intro h p hp
    rw [← norm p]
    exact mul_pos hb (h p hp)

theorem cancellation_ratio (a b : ℝ) (ha : a ≠ 0) : (-b / a) * a + b = 0 := by
  rw [div_mul_cancel₀ _ ha]
  ring

/-- Sharp sign classification for a single directed comparison uniform in all positive ratios. -/
theorem uniform_affine_iff (a b : ℝ) :
    (∀ r : ℝ, 0 < r → 0 < r * a + b) ↔ 0 ≤ a ∧ 0 ≤ b ∧ (0 < a ∨ 0 < b) := by
  constructor
  · intro h
    have ha : 0 ≤ a := by
      by_contra! hna
      by_cases pb : 0 < b
      · have rr : 0 < -b / a := div_pos_of_neg_of_neg (neg_lt_zero.mpr pb) hna
        have hh := h (-b / a) rr
        rw [cancellation_ratio a b hna.ne] at hh
        exact (lt_irrefl 0) hh
      · have hh := h 1 (by norm_num)
        linarith
    have hb : 0 ≤ b := by
      by_contra! hnb
      by_cases pa : 0 < a
      · have rr : 0 < -b / a := div_pos (neg_pos.mpr hnb) pa
        have hh := h (-b / a) rr
        rw [cancellation_ratio a b pa.ne'] at hh
        exact (lt_irrefl 0) hh
      · have hh := h 1 (by norm_num)
        linarith
    refine ⟨ha, hb, ?_⟩
    by_contra! nor
    have hh := h 1 (by norm_num)
    linarith [nor.1,nor.2]
  · rintro ⟨ha, hb, pa | pb⟩ r hr
    · exact add_pos_of_pos_of_nonneg (mul_pos hr pa) hb
    · exact add_pos_of_nonneg_of_pos (mul_nonneg hr.le ha) pb

/-- Uniform ordinal-only oracle success includes single-sided ties with a strict opposite margin. -/
theorem oracle_uniform_iff (pairs : Key × Key → Prop) (first second : Key → ℝ) :
    (∀ r : ℝ, 0 < r → Oracle pairs (scale r first) second) ↔
    ∀ p, pairs p → 0 ≤ firstDirected first p ∧ 0 ≤ secondDirected second p ∧
      (0 < firstDirected first p ∨ 0 < secondDirected second p) := by
  constructor
  · intro h p hp
    exact (uniform_affine_iff _ _).mp (fun r hr => (oracle_ratio_iff pairs first second r).mp (h r hr) p hp)
  · intro h r hr
    exact (oracle_ratio_iff pairs first second r).mpr (fun p hp => (uniform_affine_iff _ _).mpr (h p hp) r hr)

/-- With no cross-exclusive native ties, ordinal-robust oracle success equals raw strict reversal. -/
theorem tie_free_uniform_equals_raw (pairs : Key × Key → Prop) (first second : Key → ℝ)
    (noties : ∀ p, pairs p → firstDirected first p ≠ 0 ∧ secondDirected second p ≠ 0) :
    (∀ r : ℝ, 0 < r → Oracle pairs (scale r first) second) ↔
    ∀ p, pairs p → 0 < firstDirected first p ∧ 0 < secondDirected second p := by
  rw [oracle_uniform_iff]
  constructor
  · intro h p hp
    obtain ⟨an, bn, _⟩ := h p hp
    obtain ⟨hne₁, hne₂⟩ := noties p hp
    exact ⟨lt_of_le_of_ne an hne₁.symm, lt_of_le_of_ne bn hne₂.symm⟩
  · intro h p hp
    obtain ⟨a, b⟩ := h p hp
    exact ⟨a.le, b.le, Or.inl a⟩

/-- Positive first margin imposes an exact, open lower bound. -/
theorem positive_slope_cutoff (a b r : ℝ) (ha : 0 < a) :
    0 < r * a + b ↔ -b / a < r := by
  rw [div_lt_iff₀ ha]
  constructor <;> intro h <;> linarith

/-- Negative first margin imposes an exact, open upper bound. -/
theorem negative_slope_cutoff (a b r : ℝ) (ha : a < 0) :
    0 < r * a + b ↔ r < -b / a := by
  have v : -b / a = b / (-a) := by
    field_simp [ha.ne]
  rw [v, lt_div_iff₀ (neg_pos.mpr ha)]
  constructor <;> intro h <;> linarith

def Feasible (pairs : Finset Index) (a b : Index → ℝ) (r : ℝ) : Prop :=
  0 < r ∧ ∀ t ∈ pairs, 0 < r * a t + b t

def zeroGuard (pairs : Finset Index) (a b : Index → ℝ) : Prop :=
  ∀ t ∈ pairs, a t = 0 → 0 < b t

def lowerSet (pairs : Finset Index) (a b : Index → ℝ) : Finset ℝ := by
  classical
  exact insert 0 ((pairs.filter (fun t => 0 < a t)).image (fun t => - b t / a t))

def negativeSet (pairs : Finset Index) (a : Index → ℝ) : Finset Index := by
  classical
  exact pairs.filter (fun t => a t < 0)

theorem lowerSet_zero_member (pairs : Finset Index) (a b : Index → ℝ) : 0 ∈ lowerSet pairs a b := by
  classical
  simp [lowerSet]

def lowerBound (pairs : Finset Index) (a b : Index → ℝ) : ℝ :=
  (lowerSet pairs a b).sup' ⟨0,lowerSet_zero_member pairs a b⟩ id

def upperBound (pairs : Finset Index) (a b : Index → ℝ) : Option ℝ := by
  classical
  exact if h : (negativeSet pairs a).Nonempty then some ((negativeSet pairs a).inf' h (fun t => - b t / a t)) else none

def Below (r : ℝ) (bound : Option ℝ) : Prop :=
  match bound with
  | some u => r < u
  | none => True

theorem lower_bound_iff (pairs : Finset Index) (a b : Index → ℝ) (r : ℝ) :
    lowerBound pairs a b < r ↔ 0 < r ∧ ∀ t ∈ pairs, 0 < a t → - b t / a t < r := by
  classical
  unfold lowerBound
  rw [Finset.sup'_lt_iff]
  simp only [id_eq, lowerSet, Finset.mem_insert, Finset.mem_image, Finset.mem_filter]
  constructor
  · intro h
    exact ⟨h 0 (Or.inl rfl), fun t ht ha => h _ (Or.inr ⟨t, ⟨ht, ha⟩, rfl⟩)⟩
  · rintro ⟨h0, h⟩ x (rfl | ⟨t, ⟨ht, ha⟩, rfl⟩)
    · exact h0
    · exact h t ht ha

theorem below_upper_iff (pairs : Finset Index) (a b : Index → ℝ) (r : ℝ) :
    Below r (upperBound pairs a b) ↔ ∀ t ∈ pairs, a t < 0 → r < - b t / a t := by
  classical
  unfold upperBound
  split
  · next h =>
    simp only [Below, Finset.lt_inf'_iff, negativeSet, Finset.mem_filter, and_imp]
  · next h =>
    constructor
    · intro _ t ht hn
      exact False.elim (h ⟨t, by simp [negativeSet, ht, hn]⟩)
    · intro _
      trivial

/-- The sharp global interval intersects all comparisons and the positive domain. -/
theorem exact_open_interval (pairs : Finset Index) (a b : Index → ℝ) (r : ℝ) :
    Feasible pairs a b r ↔ zeroGuard pairs a b ∧ lowerBound pairs a b < r ∧ Below r (upperBound pairs a b) := by
  rw [lower_bound_iff, below_upper_iff]
  constructor
  · rintro ⟨rp, passes⟩
    refine ⟨?_, ⟨rp, ?_⟩, ?_⟩
    · intro i hi hz
      simpa [hz] using passes i hi
    · intro i hi hp
      exact (positive_slope_cutoff _ _ _ hp).mp (passes i hi)
    · intro i hi hn
      exact (negative_slope_cutoff _ _ _ hn).mp (passes i hi)
  · rintro ⟨zeros, ⟨rp, pos⟩, neg⟩
    refine ⟨rp, fun i hi => ?_⟩
    rcases lt_trichotomy (a i) 0 with hn | hz | hp
    · exact (negative_slope_cutoff _ _ _ hn).mpr (neg i hi hn)
    · simpa [hz] using zeros i hi hz
    · exact (positive_slope_cutoff _ _ _ hp).mpr (pos i hi hp)

/-- A finite upper endpoint is necessary only when negative slopes are present. -/
theorem exists_ratio_iff (pairs : Finset Index) (a b : Index → ℝ) :
    (∃ r, Feasible pairs a b r) ↔ zeroGuard pairs a b ∧ Below (lowerBound pairs a b) (upperBound pairs a b) := by
  simp only [exact_open_interval]
  generalize upperBound pairs a b = u
  cases u with
  | none =>
    simp only [Below, and_true]
    constructor
    · rintro ⟨_, h, _⟩
      exact h
    · intro h
      exact ⟨lowerBound pairs a b + 1, h, by linarith⟩
  | some upper =>
    simp only [Below]
    constructor
    · rintro ⟨_, z, low, top⟩
      exact ⟨z, low.trans top⟩
    · rintro ⟨z, h⟩
      refine ⟨(lowerBound pairs a b + upper)/2, z, ?_, ?_⟩ <;> linarith

/-- Strict feasibility throughout a closed ratio band is decided by its two endpoints. -/
theorem robust_band_iff_endpoints (pairs : Finset Index) (a b : Index → ℝ) (l u : ℝ) (hlu : l ≤ u) :
    (∀ r ∈ Set.Icc l u, Feasible pairs a b r) ↔ Feasible pairs a b l ∧ Feasible pairs a b u := by
  constructor
  · intro h
    exact ⟨h l ⟨le_rfl,hlu⟩,h u ⟨hlu,le_rfl⟩⟩
  · rintro ⟨fl, fu⟩ r hr
    obtain ⟨healthy, low, _⟩ := (exact_open_interval pairs a b l).mp fl
    have top := ((exact_open_interval pairs a b u).mp fu).2.2
    apply (exact_open_interval pairs a b r).mpr
    refine ⟨healthy, low.trans_le hr.1, ?_⟩
    cases h : upperBound pairs a b with
    | none => trivial
    | some top' =>
      rw [h] at top
      exact hr.2.trans_lt top

/-- The finite interval is exact for an unrestricted common-bias oracle on the original score rows. -/
theorem finite_oracle_open_interval (pairs : Finset (Key × Key)) (first second : Key → ℝ) (r : ℝ) :
    (0 < r ∧ Oracle (fun p => p ∈ pairs) (scale r first) second) ↔
    zeroGuard pairs (firstDirected first) (secondDirected second) ∧
      lowerBound pairs (firstDirected first) (secondDirected second) < r ∧
      Below r (upperBound pairs (firstDirected first) (secondDirected second)) := by
  rw [oracle_ratio_iff]
  exact exact_open_interval pairs _ _ _

def SameOrder (f g : Key → ℝ) : Prop :=
  ∀ u v, (f u < f v ↔ g u < g v) ∧ (f u = f v ↔ g u = g v)

/-- Robustness to every rank-and-tie-preserving realization equals robustness to positive rescaling. -/
theorem ordinal_robust_iff_uniform (pairs : Key × Key → Prop) (first second : Key → ℝ) :
    (∀ f g, SameOrder first f → SameOrder second g → Oracle pairs f g) ↔
    ∀ r : ℝ, 0 < r → Oracle pairs (scale r first) second := by
  constructor
  · intro h r rp
    apply h (scale r first) second
    · intro x y
      obtain ⟨hl, he⟩ := native_orders_ties r rp first x y
      exact ⟨hl.symm, he.symm⟩
    · intro x y
      exact ⟨Iff.rfl, Iff.rfl⟩
  · intro h f g h₁ h₂
    have ordinal := (oracle_uniform_iff pairs first second).mp h
    have out : ∀ p, pairs p → 0 < 1 * firstDirected f p + secondDirected g p := by
      intro p hp
      obtain ⟨a,b,one⟩ := ordinal p hp
      have fa : 0 ≤ firstDirected f p := by
        apply sub_nonneg.mpr
        apply le_of_not_gt
        intro bad
        exact (not_lt_of_ge (sub_nonneg.mp a)) ((h₁ p.1 p.2).1.mpr bad)
      have gb : 0 ≤ secondDirected g p := by
        apply sub_nonneg.mpr
        apply le_of_not_gt
        intro bad
        exact (not_lt_of_ge (sub_nonneg.mp b)) ((h₂ p.2 p.1).1.mpr bad)
      rcases one with apos | bpos
      · have strong : 0 < firstDirected f p := sub_pos.mpr ((h₁ p.2 p.1).1.mp (sub_pos.mp apos))
        linarith
      · have strong : 0 < secondDirected g p := sub_pos.mpr ((h₂ p.1 p.2).1.mp (sub_pos.mp bpos))
        linarith
    have ratio := (oracle_ratio_iff pairs f g 1).mpr out
    have rs : scale 1 f = f := by
      funext z
      simp [scale]
    rwa [rs] at ratio

inductive WitnessKey where
  | leftFirst | leftSecond | rival

def scoreFirst : WitnessKey → ℝ
  | .leftFirst => 1
  | .leftSecond => -2
  | .rival => 0

def scoreSecond : WitnessKey → ℝ
  | .leftFirst => 2
  | .leftSecond => -1
  | .rival => 0

def firstComparison : WitnessKey × WitnessKey := (.leftFirst,.rival)

def secondComparison : WitnessKey × WitnessKey := (.leftSecond,.rival)

def required (p : WitnessKey × WitnessKey) : Prop := p = firstComparison ∨ p = secondComparison

/-- Two comparisons on the same original rows and same rival can impose incompatible cutoffs. -/
theorem shared_key_obstruction :
    (∃ r : ℝ, 0 < r ∧ Oracle (fun p => p = firstComparison) (scale r scoreFirst) scoreSecond) ∧
    (∃ r : ℝ, 0 < r ∧ Oracle (fun p => p = secondComparison) (scale r scoreFirst) scoreSecond) ∧
    ¬ (∃ r : ℝ, 0 < r ∧ Oracle required (scale r scoreFirst) scoreSecond) := by
  refine ⟨⟨3, by norm_num, ?_⟩, ⟨1/4, by norm_num, ?_⟩, ?_⟩
  · apply (oracle_ratio_iff _ _ _ _).mpr
    rintro p rfl
    norm_num [firstComparison, firstDirected, secondDirected, scoreFirst, scoreSecond]
  · apply (oracle_ratio_iff _ _ _ _).mpr
    rintro p rfl
    norm_num [secondComparison, firstDirected, secondDirected, scoreFirst, scoreSecond]
  · rintro ⟨r, _, both⟩
    have one := (oracle_ratio_iff _ _ _ _).mp both firstComparison (Or.inl rfl)
    have two := (oracle_ratio_iff _ _ _ _).mp both secondComparison (Or.inr rfl)
    norm_num [firstComparison, secondComparison, firstDirected, secondDirected, scoreFirst, scoreSecond] at one two
    linarith

def sameOrderedAlternative : WitnessKey → ℝ
  | .leftFirst => 3
  | .leftSecond => -(1/2)
  | .rival => 0

/-- A score realization with the same ranks can resolve the joint obstruction outside the linear-scale family. -/
theorem same_ranks_can_restore_oracle :
    SameOrder scoreFirst sameOrderedAlternative ∧ Oracle required sameOrderedAlternative scoreSecond := by
  constructor
  · intro x y
    cases x <;> cases y <;> norm_num [scoreFirst, sameOrderedAlternative]
  · have pass : Oracle required (scale 1 sameOrderedAlternative) scoreSecond := by
      apply (oracle_ratio_iff _ _ _ _).mpr
      rintro p (rfl | rfl) <;>
        norm_num [firstComparison, secondComparison, firstDirected, secondDirected, sameOrderedAlternative, scoreSecond]
    have h : scale 1 sameOrderedAlternative = sameOrderedAlternative := by
      funext z
      simp [scale]
    rwa [h] at pass

end

end KAM.EndpointScaleDirection
