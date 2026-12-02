import Mathlib.Data.Finset.Lattice.Fold
import Mathlib.Data.Finset.Prod
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.FinCases

namespace KAM.CenterDoseInterval

/-- One affine constraint with a registered equality policy. -/
structure Margin where
  intercept : ℝ
  slope : ℝ
  strict : Bool

structure Boundary where
  value : ℝ
  strict : Bool

def Margin.passes (c : Margin) (x : ℝ) : Prop :=
  if c.strict then 0 < c.intercept + c.slope * x else 0 ≤ c.intercept + c.slope * x

def Boundary.lower (b : Boundary) (x : ℝ) : Prop :=
  b.value < x ∨ (b.value = x ∧ b.strict = false)

def Boundary.upper (b : Boundary) (x : ℝ) : Prop :=
  x < b.value ∨ (x = b.value ∧ b.strict = false)

noncomputable def leftThreshold (c : Margin) : Boundary := ⟨-c.intercept / c.slope, c.strict⟩
noncomputable def rightThreshold (c : Margin) : Boundary := ⟨c.intercept / -c.slope, c.strict⟩

theorem rising_half_line (c : Margin) (x : ℝ) (s : 0 < c.slope) :
    c.passes x ↔ (leftThreshold c).lower x := by
  rcases c with ⟨b,m,strict⟩
  change 0 < m at s
  cases strict
  · simp [Margin.passes, leftThreshold, Boundary.lower, ← le_iff_lt_or_eq, div_le_iff₀ s]
    constructor <;> intro h <;> nlinarith
  · simp [Margin.passes, leftThreshold, Boundary.lower, div_lt_iff₀ s]
    constructor <;> intro h <;> nlinarith

theorem falling_half_line (c : Margin) (x : ℝ) (s : c.slope < 0) :
    c.passes x ↔ (rightThreshold c).upper x := by
  rcases c with ⟨b,m,strict⟩
  change m < 0 at s
  have pos : 0 < -m := neg_pos.mpr s
  cases strict
  · simp [Margin.passes, rightThreshold, Boundary.upper, ← le_iff_lt_or_eq, le_div_iff₀ pos]
    constructor <;> intro h <;> nlinarith
  · simp [Margin.passes, rightThreshold, Boundary.upper, lt_div_iff₀ pos]
    constructor <;> intro h <;> nlinarith

theorem zero_slope_everywhere (c : Margin) (x : ℝ) (s : c.slope = 0) :
    c.passes x ↔ if c.strict then 0 < c.intercept else 0 ≤ c.intercept := by
  simp [Margin.passes, s]

theorem threshold_tie_policy (b : Boundary) :
    (b.lower b.value ↔ b.strict = false) ∧ (b.upper b.value ↔ b.strict = false) := by
  simp [Boundary.lower, Boundary.upper]

noncomputable def lowerBounds (C : Finset Margin) : Finset Boundary := by
  classical
  exact insert ⟨0,false⟩ ((C.filter fun c => 0 < c.slope).image leftThreshold)

noncomputable def upperBounds (C : Finset Margin) : Finset Boundary := by
  classical
  exact insert ⟨1,false⟩ ((C.filter fun c => c.slope < 0).image rightThreshold)

private theorem mem_lowerBounds (C : Finset Margin) (b : Boundary) :
    b ∈ lowerBounds C ↔ b = ⟨0,false⟩ ∨ ∃ c ∈ C, 0 < c.slope ∧ b = leftThreshold c := by
  classical
  simp [lowerBounds, Finset.mem_image, Finset.mem_filter, and_assoc, eq_comm]

private theorem mem_upperBounds (C : Finset Margin) (b : Boundary) :
    b ∈ upperBounds C ↔ b = ⟨1,false⟩ ∨ ∃ c ∈ C, c.slope < 0 ∧ b = rightThreshold c := by
  classical
  simp [upperBounds, Finset.mem_image, Finset.mem_filter, and_assoc, eq_comm]

private theorem lower_inhabited (C : Finset Margin) : (lowerBounds C).Nonempty :=
  ⟨⟨0,false⟩,(mem_lowerBounds C _).mpr (Or.inl rfl)⟩
private theorem upper_inhabited (C : Finset Margin) : (upperBounds C).Nonempty :=
  ⟨⟨1,false⟩,(mem_upperBounds C _).mpr (Or.inl rfl)⟩

noncomputable def lo (C : Finset Margin) : ℝ := (lowerBounds C).sup' (lower_inhabited C) Boundary.value
noncomputable def hi (C : Finset Margin) : ℝ := (upperBounds C).inf' (upper_inhabited C) Boundary.value

def loOpen (C : Finset Margin) : Prop := ∃ b ∈ lowerBounds C, b.value = lo C ∧ b.strict = true

def hiOpen (C : Finset Margin) : Prop := ∃ b ∈ upperBounds C, b.value = hi C ∧ b.strict = true

def zeroPass (C : Finset Margin) : Prop := ∀ c ∈ C, c.slope = 0 → c.passes 0

def Accepts (C : Finset Margin) (x : ℝ) : Prop := 0 ≤ x ∧ x ≤ 1 ∧ ∀ c ∈ C, c.passes x

private theorem normalized_bounds (C : Finset Margin) (x : ℝ) : Accepts C x ↔
    zeroPass C ∧ (∀ b ∈ lowerBounds C, b.lower x) ∧ (∀ b ∈ upperBounds C, b.upper x) := by
  constructor
  · rintro ⟨l, u, p⟩
    refine ⟨?_, ?_, ?_⟩
    · intro c hc flat
      exact (zero_slope_everywhere c 0 flat).mpr ((zero_slope_everywhere c x flat).mp (p c hc))
    · intro b hb
      rcases (mem_lowerBounds C b).mp hb with h | ⟨c,hc,sc,rfl⟩
      · subst b
        simpa [Boundary.lower, ← le_iff_lt_or_eq] using l
      · exact (rising_half_line c x sc).mp (p c hc)
    · intro b hb
      rcases (mem_upperBounds C b).mp hb with h | ⟨c,hc,sc,rfl⟩
      · subst b
        simpa [Boundary.upper, ← le_iff_lt_or_eq] using u
      · exact (falling_half_line c x sc).mp (p c hc)
  · rintro ⟨z, l, u⟩
    refine ⟨?_, ?_, ?_⟩
    · have zero := l ⟨0,false⟩ ((mem_lowerBounds C _).mpr (Or.inl rfl))
      simpa [Boundary.lower, ← le_iff_lt_or_eq] using zero
    · have one := u ⟨1,false⟩ ((mem_upperBounds C _).mpr (Or.inl rfl))
      simpa [Boundary.upper, ← le_iff_lt_or_eq] using one
    · intro c hc
      rcases lt_trichotomy c.slope 0 with neg | flat | pos
      · exact (falling_half_line c x neg).mpr (u _ ((mem_upperBounds C _).mpr (Or.inr ⟨c,hc,neg,rfl⟩)))
      · exact (zero_slope_everywhere c x flat).mpr ((zero_slope_everywhere c 0 flat).mp (z c hc flat))
      · exact (rising_half_line c x pos).mpr (l _ ((mem_lowerBounds C _).mpr (Or.inr ⟨c,hc,pos,rfl⟩)))

private theorem lower_extreme (C : Finset Margin) (x : ℝ) :
    (∀ b ∈ lowerBounds C, b.lower x) ↔ lo C < x ∨ (lo C = x ∧ ¬loOpen C) := by
  constructor
  · intro l
    obtain ⟨b,hb,top⟩ := Finset.exists_mem_eq_sup' (lower_inhabited C) Boundary.value
    have top' : lo C = b.value := top
    have below : lo C ≤ x := by
      rw [top']
      rcases l b hb with h | ⟨h,_⟩
      · exact h.le
      · exact h.le
    rcases below.lt_or_eq with h | h
    · exact Or.inl h
    · refine Or.inr ⟨h,?_⟩
      rintro ⟨a,ha,active,openend⟩
      rcases l a ha with lt | ⟨_,notOpen⟩
      · rw [active,h] at lt
        exact (lt_irrefl x) lt
      · simp [notOpen] at openend
  · intro h b hb
    have cap : b.value ≤ lo C := Finset.le_sup' Boundary.value hb
    rcases h with h | ⟨h,no⟩
    · exact Or.inl (cap.trans_lt h)
    rcases cap.lt_or_eq with left | tie
    · exact Or.inl (left.trans_le h.le)
    · refine Or.inr ⟨tie.trans h,?_⟩
      cases openend : b.strict
      · rfl
      · exact False.elim (no ⟨b,hb,tie,openend⟩)

private theorem upper_extreme (C : Finset Margin) (x : ℝ) :
    (∀ b ∈ upperBounds C, b.upper x) ↔ x < hi C ∨ (x = hi C ∧ ¬hiOpen C) := by
  constructor
  · intro u
    obtain ⟨b,hb,bottom⟩ := Finset.exists_mem_eq_inf' (upper_inhabited C) Boundary.value
    have bottom' : hi C = b.value := bottom
    have below : x ≤ hi C := by
      rw [bottom']
      rcases u b hb with h | ⟨h,_⟩
      · exact h.le
      · exact h.le
    rcases below.lt_or_eq with h | h
    · exact Or.inl h
    · refine Or.inr ⟨h,?_⟩
      rintro ⟨a,ha,active,openend⟩
      rcases u a ha with lt | ⟨_,notOpen⟩
      · rw [active,← h] at lt
        exact (lt_irrefl x) lt
      · simp [notOpen] at openend
  · intro h b hb
    have cap : hi C ≤ b.value := Finset.inf'_le Boundary.value hb
    rcases h with h | ⟨h,no⟩
    · exact Or.inl (h.trans_le cap)
    rcases cap.lt_or_eq with right | tie
    · exact Or.inl (h.le.trans_lt right)
    · refine Or.inr ⟨h.trans tie,?_⟩
      cases openend : b.strict
      · rfl
      · exact False.elim (no ⟨b,hb,tie.symm,openend⟩)

/-- Largest lower and smallest upper threshold describe the exact feasible interval. -/
theorem finite_intersection_interval (C : Finset Margin) (x : ℝ) :
    Accepts C x ↔ zeroPass C ∧ (lo C < x ∨ (lo C = x ∧ ¬loOpen C)) ∧
      (x < hi C ∨ (x = hi C ∧ ¬hiOpen C)) := by
  rw [normalized_bounds, lower_extreme, upper_extreme]

/-- A zero-width intersection is feasible exactly when both active boundaries are closed. -/
theorem nonempty_interval_iff (C : Finset Margin) :
    (∃ x, Accepts C x) ↔ zeroPass C ∧ (lo C < hi C ∨
      (lo C = hi C ∧ ¬loOpen C ∧ ¬hiOpen C)) := by
  constructor
  · rintro ⟨x,h⟩
    obtain ⟨z,l,u⟩ := (finite_intersection_interval C x).mp h
    refine ⟨z,?_⟩
    rcases l with lt | ⟨tie,lclosed⟩ <;> rcases u with ut | ⟨eq,uclosed⟩
    · exact Or.inl (lt.trans ut)
    · exact Or.inl (lt.trans_le eq.le)
    · exact Or.inl (tie.le.trans_lt ut)
    · exact Or.inr ⟨tie.trans eq,lclosed,uclosed⟩
  · rintro ⟨z,d⟩
    rcases d with between | ⟨tie,lclosed,uclosed⟩
    · refine ⟨(lo C + hi C) / 2, (finite_intersection_interval C _).mpr ⟨z,Or.inl ?_,Or.inl ?_⟩⟩ <;>
        linarith
    · exact ⟨lo C,(finite_intersection_interval C _).mpr ⟨z,Or.inr ⟨rfl,lclosed⟩,Or.inr ⟨tie,uclosed⟩⟩⟩

/-- Any dose between two passing doses also passes, with the same open-boundary policies. -/
theorem feasible_doses_order_convex (C : Finset Margin) (x y z : ℝ)
    (hx : Accepts C x) (hy : Accepts C y) (left : x ≤ z) (right : z ≤ y) : Accepts C z := by
  obtain ⟨valid,l,_⟩ := (normalized_bounds C x).mp hx
  obtain ⟨_,_,u⟩ := (normalized_bounds C y).mp hy
  refine (normalized_bounds C z).mpr ⟨valid,?_,?_⟩
  · intro b hb
    rcases l b hb with h | ⟨h,weak⟩
    · exact Or.inl (h.trans_le left)
    · rcases left.lt_or_eq with lt | eq
      · exact Or.inl (h.le.trans_lt lt)
      · exact Or.inr ⟨h.trans eq,weak⟩
  · intro b hb
    rcases u b hb with h | ⟨h,weak⟩
    · exact Or.inl (right.trans_lt h)
    · rcases right.lt_or_eq with lt | eq
      · exact Or.inl (lt.trans_le h.le)
      · exact Or.inr ⟨eq.trans h,weak⟩

section StableRanking
variable {K : Type*}

def dosed (stock common : K → ℝ) (x : ℝ) (k : K) : ℝ := stock k - x * common k

def scoreMargin (stock common : K → ℝ) (a b : K) (strict : Bool) : Margin :=
  ⟨stock a - stock b, common b - common a, strict⟩

def ordinalBefore (score : K → ℝ) (ord : K → ℕ) (a b : K) : Prop :=
  score b < score a ∨ (score b = score a ∧ ord a < ord b)

def StableTop [DecidableEq K] (score : K → ℝ) (ord : K → ℕ) (k : ℕ) (selected : Finset K) : Prop :=
  selected.card = k ∧ ∀ a ∈ selected, ∀ b ∉ selected, ordinalBefore score ord a b

/-- Strict and weak score constraints both evaluate the same affine difference. -/
theorem score_comparison_affine (stock common : K → ℝ) (a b : K) (x : ℝ) (strict : Bool) :
    (scoreMargin stock common a b strict).passes x ↔
      if strict then dosed stock common x b < dosed stock common x a
      else dosed stock common x b ≤ dosed stock common x a := by
  have diff : (stock a - stock b) + (common b - common a) * x =
      dosed stock common x a - dosed stock common x b := by
    unfold dosed
    ring
  simp [scoreMargin, Margin.passes, diff, sub_pos, sub_nonneg]

/-- Earlier source ordinal permits equality. A later source ordinal needs strict improvement. -/
theorem stable_comparison_affine (stock common : K → ℝ) (ord : K → ℕ) (a b : K) (x : ℝ) :
    ordinalBefore (dosed stock common x) ord a b ↔
      (scoreMargin stock common a b (decide (¬ord a < ord b))).passes x := by
  rw [score_comparison_affine]
  by_cases earlier : ord a < ord b
  · simp [ordinalBefore, earlier, le_iff_lt_or_eq]
  · simp [ordinalBefore, earlier]

/-- Keeping the original stable top-k set is exactly a roster of affine comparisons. -/
theorem stable_top_affine [DecidableEq K] (stock common : K → ℝ) (ord : K → ℕ) (x : ℝ)
    (k : ℕ) (S : Finset K) : StableTop (dosed stock common x) ord k S ↔
    S.card = k ∧ ∀ a ∈ S, ∀ b ∉ S, (scoreMargin stock common a b (decide (¬ord a < ord b))).passes x := by
  simp only [StableTop, stable_comparison_affine]

/-- Turn the complete selected/nonselected cross-product into a finite margin roster. -/
noncomputable def cutChecks [Fintype K] [DecidableEq K] (stock common : K → ℝ)
    (ord : K → ℕ) (S : Finset K) : Finset Margin := by
  classical
  exact (S ×ˢ (Finset.univ \ S)).image (fun p => scoreMargin stock common p.1 p.2 (decide (¬ord p.1 < ord p.2)))

/-- The finite intersection theorem can read the exact stable-cut constraints directly. -/
theorem stable_top_finite_roster [Fintype K] [DecidableEq K] (stock common : K → ℝ)
    (ord : K → ℕ) (x : ℝ) (k : ℕ) (S : Finset K) : StableTop (dosed stock common x) ord k S ↔
    S.card = k ∧ ∀ margin ∈ cutChecks stock common ord S, margin.passes x := by
  classical
  rw [stable_top_affine, and_congr_right_iff]
  intro _
  constructor
  · intro all margin hm
    obtain ⟨⟨a,b⟩, h, rfl⟩ := Finset.mem_image.mp hm
    simp [Finset.mem_product] at h
    exact all a h.1 b h.2
  · intro all a ha b hb
    apply all
    apply Finset.mem_image.mpr
    exact ⟨(a,b), by simp [Finset.mem_product,ha,hb],rfl⟩

/-- Once a fixed already-complete shortlist is preserved, it still contains the gold set. -/
theorem preserved_cut_keeps_gold [DecidableEq K] (stock common : K → ℝ) (ord : K → ℕ)
    (S gold : Finset K) (k : ℕ) (x : ℝ) (covered : gold ⊆ S) (width : S.card = k)
    (margins : ∀ a ∈ S, ∀ b ∉ S, (scoreMargin stock common a b (decide (¬ord a < ord b))).passes x) :
    StableTop (dosed stock common x) ord k S ∧ gold ⊆ S :=
  ⟨(stable_top_affine stock common ord x k S).mpr ⟨width,margins⟩,covered⟩

/-- Correction cancels from the sum of the two opposing margins, for any dose. -/
theorem shared_bias_direction_invariant (s₁ s₂ common : K → ℝ) (a b : K) (x : ℝ) :
    (dosed s₁ common x a - dosed s₁ common x b) + (dosed s₂ common x b - dosed s₂ common x a) =
    (s₁ a - s₁ b) + (s₂ b - s₂ a) := by
  unfold dosed
  ring

end StableRanking

section Example

/-- Literal seven-key stock and common scores from the generated retrieval fixture. -/
def leftStock (i : Fin 7) : ℝ := if i.val = 0 then 80 else if i.val = 1 then -20 else if i.val = 6 then 120 else 0

def rightStock (i : Fin 7) : ℝ := if i.val = 0 then 40 else if i.val = 1 then 20 else if i.val = 6 then 120 else 0

def exampleCommon (i : Fin 7) : ℝ := if i.val = 0 then 60 else if i.val = 6 then 120 else 0

def originalLeft : Finset (Fin 7) := {0, 2, 3, 4, 6}
def originalRight : Finset (Fin 7) := {0, 1, 2, 3, 6}
def laterRight : Finset (Fin 7) := {1, 2, 3, 4, 6}
def fullLeft : Finset (Fin 7) := {0, 2, 3, 4, 5}
def fullRight : Finset (Fin 7) := {1, 2, 3, 4, 5}
def leftGold : Finset (Fin 7) := {0, 6}
def rightGold : Finset (Fin 7) := {1, 6}

def exactStrict (x : ℝ) : Prop :=
  dosed leftStock exampleCommon x 1 < dosed leftStock exampleCommon x 0 ∧
  dosed rightStock exampleCommon x 0 < dosed rightStock exampleCommon x 1

/-- The lower crossing at one-third is excluded by the strict metric. -/
theorem example_strict_iff (x : ℝ) (leOne : x ≤ 1) : exactStrict x ↔ 1 / 3 < x := by
  norm_num [exactStrict, dosed, leftStock, rightStock, exampleCommon, Fin.val_natCast]
  constructor
  · rintro ⟨_,h⟩
    linarith
  · intro h
    constructor <;> linarith

set_option maxHeartbeats 2500000 in
private theorem left_preserved (x : ℝ) (cap : x ≤ 2 / 3) :
    StableTop (dosed leftStock exampleCommon x) Fin.val 5 originalLeft := by
  refine ⟨by decide,?_⟩
  intro a ha b hb
  fin_cases a <;> fin_cases b <;>
    simp [originalLeft, Fin.ext_iff, ordinalBefore, dosed, leftStock, exampleCommon] at * <;>
    first | linarith | (left; linarith)

set_option maxHeartbeats 2500000 in
private theorem right_preserved (x : ℝ) (cap : x ≤ 2 / 3) :
    StableTop (dosed rightStock exampleCommon x) Fin.val 5 originalRight := by
  refine ⟨by decide,?_⟩
  intro a ha b hb
  fin_cases a <;> fin_cases b <;>
    simp [originalRight, Fin.ext_iff, ordinalBefore, dosed, rightStock, exampleCommon] at * <;>
    first
    | linarith
    | rcases (show 0 ≤ 40 - x * 60 by linarith).lt_or_eq with positive | tied
      · left; linarith
      · right; exact tied

/-- The simultaneous strict and both-fixed-set dose interval is (1/3, 2/3]. -/
theorem example_strict_fixed_interval (x : ℝ) (high : x ≤ 1) :
    (exactStrict x ∧ StableTop (dosed leftStock exampleCommon x) Fin.val 5 originalLeft ∧
      StableTop (dosed rightStock exampleCommon x) Fin.val 5 originalRight) ↔ 1 / 3 < x ∧ x ≤ 2 / 3 := by
  constructor
  · rintro ⟨strict,_,keep⟩
    refine ⟨(example_strict_iff x high).mp strict,?_⟩
    have hinge := keep.2 0 (by decide) 4 (by decide)
    norm_num [ordinalBefore, dosed, rightStock, exampleCommon, Fin.val_natCast] at hinge
    rcases hinge with h | h <;> linarith
  · rintro ⟨inside,cap⟩
    exact ⟨(example_strict_iff x high).mpr inside, left_preserved x cap, right_preserved x cap⟩

/-- At zero both original sets contain the gold, but strict reversal fails. -/
theorem example_zero_complete_not_strict :
    StableTop (dosed leftStock exampleCommon 0) Fin.val 5 originalLeft ∧
    StableTop (dosed rightStock exampleCommon 0) Fin.val 5 originalRight ∧
    leftGold ⊆ originalLeft ∧ rightGold ⊆ originalRight ∧ ¬exactStrict 0 := by
  refine ⟨left_preserved 0 (by norm_num), right_preserved 0 (by norm_num),
    by decide, by decide, ?_⟩
  rw [example_strict_iff 0 (by norm_num)]
  norm_num

/-- The half-dose fixes strict reversal while preserving both already-complete sets. -/
theorem example_half_dose_both_complete :
    exactStrict (1 / 2) ∧ StableTop (dosed leftStock exampleCommon (1 / 2)) Fin.val 5 originalLeft ∧
    StableTop (dosed rightStock exampleCommon (1 / 2)) Fin.val 5 originalRight ∧
    leftGold ⊆ originalLeft ∧ rightGold ⊆ originalRight := by
  obtain ⟨ok,left,right⟩ := (example_strict_fixed_interval (1/2) (by norm_num)).mpr (by norm_num)
  exact ⟨ok,left,right, by decide, by decide⟩

set_option maxHeartbeats 2500000 in
/-- At three-quarters a changed right shortlist still retains all its gold evidence. -/
theorem example_later_complete_after_fixed_set_failure :
    exactStrict (3 / 4) ∧ StableTop (dosed leftStock exampleCommon (3 / 4)) Fin.val 5 originalLeft ∧
    StableTop (dosed rightStock exampleCommon (3 / 4)) Fin.val 5 laterRight ∧
    leftGold ⊆ originalLeft ∧ rightGold ⊆ laterRight ∧ laterRight ≠ originalRight := by
  refine ⟨(example_strict_iff (3/4) (by norm_num)).mpr (by norm_num), ?_, ?_, by decide, by decide, by decide⟩
  · refine ⟨by decide,?_⟩
    intro a ha b hb
    fin_cases a <;> fin_cases b <;>
      simp [originalLeft, Fin.ext_iff, ordinalBefore, dosed, leftStock, exampleCommon] at * <;> norm_num
  · refine ⟨by decide,?_⟩
    intro a ha b hb
    fin_cases a <;> fin_cases b <;>
      simp [laterRight, Fin.ext_iff, ordinalBefore, dosed, rightStock, exampleCommon] at * <;> norm_num

set_option maxHeartbeats 2500000 in
/-- At full subtraction both verified top-five sets exclude the common positive. -/
theorem example_full_dose_drops_shared :
    exactStrict 1 ∧ StableTop (dosed leftStock exampleCommon 1) Fin.val 5 fullLeft ∧
    StableTop (dosed rightStock exampleCommon 1) Fin.val 5 fullRight ∧ (6 : Fin 7) ∉ fullLeft ∧ (6 : Fin 7) ∉ fullRight := by
  refine ⟨(example_strict_iff 1 (by norm_num)).mpr (by norm_num), ?_, ?_, by decide, by decide⟩
  · refine ⟨by decide,?_⟩
    intro a ha b hb
    fin_cases a <;> fin_cases b <;>
      simp [fullLeft, Fin.ext_iff, ordinalBefore, dosed, leftStock, exampleCommon] at * <;> norm_num
  · refine ⟨by decide,?_⟩
    intro a ha b hb
    fin_cases a <;> fin_cases b <;>
      simp [fullRight, Fin.ext_iff, ordinalBefore, dosed, rightStock, exampleCommon] at * <;> norm_num

end Example
end KAM.CenterDoseInterval
