import TwinSharedBias
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Data.Set.Finite.Basic
import Mathlib.Topology.Order.Compact
import Mathlib.Tactic.NormNum

namespace KAM.GlobalTwinBias

open scoped BigOperators
open KAM.TwinSharedBias

variable {K I J : Type*}

/-- The pooled directed lift in flattened outer-product coordinates. -/
def pooledFeature (q₁ q₂ : I → ℝ) (kₐ kᵦ : J → ℝ) (ij : I × J) : ℝ :=
  (q₁ ij.1 - q₂ ij.1) * (kₐ ij.2 - kᵦ ij.2)

/-- A common linear readout on flattened query-key products. -/
def tensorScore [Fintype I] [Fintype J] (W : I × J → ℝ) (q : I → ℝ) (k : J → ℝ) : ℝ :=
  ∑ ij, W ij * (q ij.1 * k ij.2)

/-- The four-score contrast is one linear read of the paired directional feature. -/
theorem paired_tensor_lift [Fintype I] [Fintype J] (W : I × J → ℝ)
    (q₁ q₂ : I → ℝ) (kₐ kᵦ : J → ℝ) :
    (tensorScore W q₁ kₐ - tensorScore W q₁ kᵦ) -
      (tensorScore W q₂ kₐ - tensorScore W q₂ kᵦ) = ∑ ij, W ij * pooledFeature q₁ q₂ kₐ kᵦ ij := by
  simp only [tensorScore, ← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro ij _
  unfold pooledFeature
  ring

/-- A raw margin is an edge from a comparison's losing key to its winning key. -/
abbrev Edges (K : Type*) := K → K → ℝ → Prop

/-- A path records the exact number and sum of its edges, allowing repeats and parallel edges. -/
inductive Walk (edge : Edges K) : K → K → ℕ → ℝ → Prop where
  | nil (a : K) : Walk edge a a 0 0
  | step {a b c : K} {n : ℕ} {w t : ℝ} :
      Walk edge a b n w → edge b c t → Walk edge a c (n + 1) (w + t)

/-- A global bias obeys a requested increment on every edge. -/
def Feasible (edge : Edges K) (bias : K → ℝ) : Prop :=
  ∀ a b t, edge a b t → t ≤ bias b - bias a

/-- Single-edge biases telescope to a bound on arbitrary paths. -/
theorem walk_weight_le_bias_difference (edge : Edges K) (bias : K → ℝ) (fit : Feasible edge bias)
    {a b : K} {n : ℕ} {w : ℝ} (path : Walk edge a b n w) : w ≤ bias b - bias a := by
  induction path with
  | nil => simp
  | @step b c n w t prev next ih =>
    have endStep := fit b c t next
    linarith

/-- A positive required-weight closed walk obstructs every shared bias. -/
theorem closed_weight_nonpositive (edge : Edges K) (bias : K → ℝ) (fit : Feasible edge bias)
    {a : K} {n : ℕ} {w : ℝ} (path : Walk edge a a n w) : w ≤ 0 := by
  simpa using walk_weight_le_bias_difference edge bias fit path

/-- Adjusting every edge to raw margin at least m is a difference-constraint system. -/
def RawFloor (raw : Edges K) (m : ℝ) (bias : K → ℝ) : Prop :=
  ∀ a b t, raw a b t → m ≤ t + bias b - bias a

/-- The required bias increment equals the floor minus the raw score margin. -/
def Required (raw : Edges K) (m : ℝ) : Edges K :=
  fun a b t => ∃ w, raw a b w ∧ t = m - w

/-- Either sign convention gives exactly the same feasible bias field. -/
theorem raw_floor_iff_feasible (raw : Edges K) (m : ℝ) (bias : K → ℝ) :
    RawFloor raw m bias ↔ Feasible (Required raw m) bias := by
  constructor
  · rintro fit a b t ⟨w, original, rfl⟩
    have bound := fit a b w original
    linarith
  · intro fit a b w original
    have bound := fit a b (m - w) ⟨w, original, rfl⟩
    linarith

/-- Reweight a raw walk into required increments and keep its exact length. -/
theorem required_walk_reweight (raw : Edges K) (m : ℝ) {a b : K} {n : ℕ} {w : ℝ}
    (path : Walk raw a b n w) : Walk (Required raw m) a b n ((n : ℝ) * m - w) := by
  induction path with
  | nil => simpa using Walk.nil (edge := Required raw m) a
  | @step b c n w t prev next ih =>
    have take := Walk.step ih (show Required raw m b c (m - t) from ⟨t, next, rfl⟩)
    convert take using 1
    push_cast
    ring

/-- A fixed shared additive key bias can never raise the mean raw margin of a closed walk. -/
theorem cycle_raw_budget_necessary (raw : Edges K) (m : ℝ) (bias : K → ℝ)
    (fit : RawFloor raw m bias) {a : K} {n : ℕ} {w : ℝ} (cycle : Walk raw a a n w) :
    (n : ℝ) * m ≤ w := by
  have total := closed_weight_nonpositive (Required raw m) bias ((raw_floor_iff_feasible raw m bias).mp fit)
    (required_walk_reweight raw m cycle)
  linarith

/-- Under strict comparison, every nonempty raw closed walk has positive weight. -/
theorem nonempty_cycle_strict_budget_necessary (raw : Edges K) (m : ℝ) (bias : K → ℝ)
    (fit : ∀ a b t, raw a b t → m < t + bias b - bias a)
    {a : K} {n : ℕ} {w : ℝ} (cycle : Walk raw a a n w) (nonempty : 0 < n) :
    (n : ℝ) * m < w := by
  have weak : RawFloor raw m bias := fun x y t ht => (fit x y t ht).le
  cases cycle with
  | nil => simp at nonempty
  | @step middle finish n u t prev next =>
    have before := walk_weight_le_bias_difference (Required raw m) bias
      ((raw_floor_iff_feasible raw m bias).mp weak) (required_walk_reweight raw m prev)
    have last := fit middle a t next
    push_cast
    linarith

/-- All walk weights ending at the same vertex, including the empty walk. -/
def ReachableWeights (edge : Edges K) (endpoint : K) : Set ℝ :=
  {w | ∃ start n, Walk edge start endpoint n w}

/-- An upper bound on each reachable-weight set suffices via the longest-walk supremum. -/
theorem bounded_walks_suffice (edge : Edges K)
    (bounded : ∀ v, BddAbove (ReachableWeights edge v)) :
    Feasible edge (fun v => sSup (ReachableWeights edge v)) := by
  intro a b t e
  have inhabited : (ReachableWeights edge a).Nonempty := ⟨0, a, 0, Walk.nil (edge := edge) a⟩
  have maxA : sSup (ReachableWeights edge a) ≤ sSup (ReachableWeights edge b) - t := by
    apply csSup_le inhabited
    rintro w ⟨start, n, seen⟩
    have extended : w + t ∈ ReachableWeights edge b := ⟨start, n + 1, Walk.step seen e⟩
    have bound := le_csSup (bounded b) extended
    linarith
  linarith

/-- On finitely many keys, bounded reachable path weights exactly characterize shared bias. -/
theorem finite_bias_iff_bounded_walks [Finite K] (edge : Edges K) :
    (∃ bias : K → ℝ, Feasible edge bias) ↔ ∀ v, BddAbove (ReachableWeights edge v) := by
  constructor
  · rintro ⟨bias, fit⟩ v
    obtain ⟨lo, lower⟩ := (Set.finite_range bias).bddBelow
    refine ⟨bias v - lo, ?_⟩
    rintro w ⟨start, n, path⟩
    have initial : lo ≤ bias start := lower (Set.mem_range_self start)
    have total := walk_weight_le_bias_difference edge bias fit path
    linarith
  · intro bounds
    exact ⟨_, bounded_walks_suffice edge bounds⟩

/-- A supplied finite dominating family of path weights gives a constructive certificate. -/
theorem finite_dominating_envelopes_suffice (edge : Edges K) (roster : K → Finset ℝ)
    (nonempty : ∀ v, (roster v).Nonempty)
    (cover : ∀ v, ∀ w ∈ ReachableWeights edge v, ∃ u ∈ roster v, w ≤ u) :
    Feasible edge (fun v => sSup (ReachableWeights edge v)) := by
  apply bounded_walks_suffice edge
  intro v
  refine ⟨(roster v).sup' (nonempty v) id, ?_⟩
  intro w hw
  obtain ⟨u, hu, wu⟩ := cover v w hw
  exact wu.trans (Finset.le_sup' id hu)

/-- A finite roster closed under edge extensions yields an executable maximum-envelope potential. -/
theorem finite_closed_envelope_feasible (edge : Edges K) (roster : K → Finset ℝ)
    (nonempty : ∀ v, (roster v).Nonempty)
    (extend : ∀ a b t, edge a b t → ∀ w ∈ roster a, ∃ u ∈ roster b, w + t ≤ u) :
    Feasible edge (fun v => (roster v).sup' (nonempty v) id) := by
  intro a b t step
  obtain ⟨w, hw, top⟩ := Finset.exists_mem_eq_sup' (nonempty a) id
  obtain ⟨u, hu, dominated⟩ := extend a b t step w hw
  have upper : u ≤ (roster b).sup' (nonempty b) id := Finset.le_sup' id hu
  change (roster a).sup' (nonempty a) id = w at top
  linarith

/-- Disjoint assigned key domains let the independent midpoint biases form one global bias. -/
theorem disjoint_domains_global_feasible {T : Type*} (owner : K → T) (pairs : T → K × K → Prop)
    (s₁ s₂ : T → K → ℝ) (m : ℝ)
    (domain : ∀ t p, pairs t p → owner p.1 = t ∧ owner p.2 = t)
    (gap : ∀ t p, pairs t p → 2 * m ≤ directionalGap (s₁ t) (s₂ t) p) :
    ∃ bias : K → ℝ, ∀ t p, pairs t p →
      m ≤ firstMargin (s₁ t) bias p ∧ m ≤ secondMargin (s₂ t) bias p := by
  refine ⟨fun k => midpointBias (s₁ (owner k)) (s₂ (owner k)) k, ?_⟩
  intro t p member
  obtain ⟨left, right⟩ := domain t p member
  have g := gap t p member
  obtain ⟨h₁, h₂⟩ := midpoint_equalizes_every_pair (s₁ t) (s₂ t) p
  simp only [firstMargin, secondMargin] at h₁ h₂ ⊢
  rw [left, right]
  constructor <;> linarith

/-- The indexed twins use the same physically distinguished two keys. -/
def origin : Bool × Bool := (false, true)

def keyFeature (k : Bool) : ℝ := if k then 0 else 1
def badQueryFirst (t : Bool) : ℝ := if t then 2 else -1
def badQuerySecond (t : Bool) : ℝ := if t then 1 else -2
def badFirst (t k : Bool) : ℝ := badQueryFirst t * keyFeature k
def badSecond (t k : Bool) : ℝ := badQuerySecond t * keyFeature k

/-- The contradictory example is itself a one-dimensional dot geometry. -/
def badRaw : Edges Bool := fun a b t =>
  (∃ twin, a = true ∧ b = false ∧ t = badFirst twin false - badFirst twin true) ∨
  (∃ twin, a = false ∧ b = true ∧ t = badSecond twin true - badSecond twin false)

/-- Two losing raw comparisons, taken from different twins, form a negative cycle. -/
theorem bad_two_twin_cycle : Walk badRaw false false 2 (-2) := by
  have e₁ : badRaw false true (-1) := by
    apply Or.inr
    refine ⟨true, rfl, rfl, ?_⟩
    norm_num [badSecond, badQuerySecond, keyFeature]
  have e₂ : badRaw true false (-1) := by
    apply Or.inl
    refine ⟨false, rfl, rfl, ?_⟩
    norm_num [badFirst, badQueryFirst, keyFeature]
  convert (Walk.step (Walk.step (Walk.nil (edge := badRaw) false) e₁) e₂) using 1
  norm_num

/-- Pairwise feasibility can hold at positive uniform margin for every twin. -/
theorem separate_twin_midpoints_positive (t : Bool) :
    directionalGap (badFirst t) (badSecond t) origin = 1 ∧
    firstMargin (badFirst t) (midpointBias (badFirst t) (badSecond t)) origin = 1 / 2 ∧
    secondMargin (badSecond t) (midpointBias (badFirst t) (badSecond t)) origin = 1 / 2 := by
  cases t <;> norm_num [directionalGap, firstMargin, secondMargin, midpointBias, badFirst, badSecond, badQueryFirst, badQuerySecond, keyFeature, origin]

/-- The contradictory family's exact global maximum floor is negative one. -/
theorem bad_family_exact_floor (m : ℝ) :
    (∃ bias : Bool → ℝ, ∀ t, m ≤ firstMargin (badFirst t) bias origin ∧
      m ≤ secondMargin (badSecond t) bias origin) ↔ m ≤ -1 := by
  constructor
  · rintro ⟨bias, feasible⟩
    have h₁ := (feasible false).1
    have h₂ := (feasible true).2
    norm_num [firstMargin, secondMargin, badFirst, badSecond, badQueryFirst, badQuerySecond, keyFeature, origin]
      at h₁ h₂
    linarith
  · intro h
    refine ⟨fun _ => 0, ?_⟩
    intro t
    cases t <;> constructor <;> norm_num [firstMargin, secondMargin, badFirst, badSecond, badQueryFirst,
      badQuerySecond, keyFeature, origin] <;> linarith

/-- Those two individually feasible twins share no globally weakly feasible key field. -/
theorem separately_positive_global_impossible :
    ¬ ∃ bias : Bool → ℝ, ∀ t, 0 ≤ firstMargin (badFirst t) bias origin ∧
      0 ≤ secondMargin (badSecond t) bias origin := by
  intro impossible
  have bound := (bad_family_exact_floor 0).mp impossible
  linarith

noncomputable def goodFirst (t k : Bool) : ℝ := if k then 0 else if t then -1 / 2 else -1

def goodSecond (_t k : Bool) : ℝ := if k then 2 else 0

/-- The analogous compatible family has one explicit global positive-margin repair. -/
theorem common_positive_example :
    ∃ bias : Bool → ℝ, ∀ t, 1 / 2 ≤ firstMargin (goodFirst t) bias origin ∧
      1 / 2 ≤ secondMargin (goodSecond t) bias origin := by
  refine ⟨fun k => if k then 0 else 3 / 2, ?_⟩
  intro t
  cases t <;> norm_num [firstMargin, secondMargin, goodFirst, goodSecond, origin]

end KAM.GlobalTwinBias
