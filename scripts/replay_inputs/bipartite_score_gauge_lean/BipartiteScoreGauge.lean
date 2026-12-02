import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Logic.Relation
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FinCases

open scoped BigOperators InnerProductSpace

namespace KAM.BipartiteScoreGauge

variable {Q K : Type*}

/-- The query and key copies are distinct vertices even when their index types coincide. -/
inductive ObservedEdge (observed : Q → K → Prop) : Q ⊕ K → Q ⊕ K → Prop
  | queryKey {q : Q} {k : K} : observed q k → ObservedEdge observed (.inl q) (.inr k)

/-- Connectivity allows traversing an observed score in either direction. -/
abbrev Connected (observed : Q → K → Prop) := Relation.EqvGen (ObservedEdge observed)

theorem equal_along_path (observed : Q → K → Prop) {A : Type*}
    (value : Q ⊕ K → A)
    (same : ∀ q k, observed q k → value (.inl q) = value (.inr k))
    {x y : Q ⊕ K} (path : Connected observed x y) :
    value x = value y := by
  induction path with
  | rel _ _ step =>
      cases step with
      | queryKey h => exact same _ _ h
  | refl _ => rfl
  | symm _ _ _ ih => exact ih.symm
  | trans _ _ _ _ _ h₁ h₂ => exact h₁.trans h₂

/-- A path of three observed entries connects opposite corners of a missing rectangle. -/
theorem three_observed_edges_connect (observed : Q → K → Prop) (q₀ q₁ : Q) (k₀ k₁ : K)
    (first : observed q₀ k₀) (middle : observed q₁ k₀) (last : observed q₁ k₁) :
    Connected observed (.inl q₀) (.inr k₁) :=
  Relation.EqvGen.trans _ _ _
    (Relation.EqvGen.rel _ _ (ObservedEdge.queryKey first))
    (Relation.EqvGen.trans _ _ _
      (Relation.EqvGen.symm _ _ (Relation.EqvGen.rel _ _ (ObservedEdge.queryKey middle)))
      (Relation.EqvGen.rel _ _ (ObservedEdge.queryKey last)))

/-- Mark exactly the component attached to one chosen vertex. -/
noncomputable def componentFlag (observed : Q → K → Prop) (center x : Q ⊕ K) : Bool := by
  classical
  exact if Connected observed center x then true else false

theorem component_flag_constant_along_path (observed : Q → K → Prop)
    (center : Q ⊕ K) {x y : Q ⊕ K} (path : Connected observed x y) :
    componentFlag observed center x = componentFlag observed center y := by
  classical
  have h : Connected observed center x ↔ Connected observed center y :=
    ⟨fun hx => Relation.EqvGen.trans _ _ _ hx path,
     fun hy => Relation.EqvGen.trans _ _ _ hy (Relation.EqvGen.symm _ _ path)⟩
  simp [componentFlag, h]

/-- The sign map has the same domain and codomain as the original factor. -/
def flip {A : Type*} [Neg A] (flag : Bool) (x : A) : A := if flag then -x else x

theorem flip_ne_zero {flag : Bool} {x : ℝ} (hx : x ≠ 0) : flip flag x ≠ 0 := by
  cases flag <;> simpa [flip]

section InnerProduct

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]


omit [InnerProductSpace ℝ E] in
theorem flip_preserves_norm (flag : Bool) (x : E) : ‖flip flag x‖ = ‖x‖ := by
  cases flag <;> simp [flip]

theorem flip_same_inner (flag : Bool) (x y : E) :
    ⟪flip flag x, flip flag y⟫_ℝ = ⟪x,y⟫_ℝ := by
  cases flag <;> simp [flip]

theorem flip_opposite_inner (a b : Bool) (h : a ≠ b) (x y : E) :
    ⟪flip a x, flip b y⟫_ℝ = -⟪x,y⟫_ℝ := by
  cases a <;> cases b <;> simp_all [flip]

theorem observed_scores_preserved (observed : Q → K → Prop)
    (side : Q ⊕ K → Bool)
    (constantOnEdges : ∀ q k, observed q k → side (.inl q) = side (.inr k))
    (u : Q → E) (v : K → E) :
    (fun e : {p : Q × K // observed p.1 p.2} =>
      ⟪flip (side (.inl e.1.1)) (u e.1.1), flip (side (.inr e.1.2)) (v e.1.2)⟫_ℝ) =
    fun e => ⟪u e.1.1, v e.1.2⟫_ℝ := by
  funext e
  rw [constantOnEdges _ _ e.2, flip_same_inner]

theorem opposite_keys_margin_negated
    (side : Q ⊕ K → Bool) (u : Q → E) (v : K → E)
    (q : Q) (k₀ k₁ : K)
    (opposite₀ : side (.inl q) ≠ side (.inr k₀))
    (opposite₁ : side (.inl q) ≠ side (.inr k₁)) :
    ⟪flip (side (.inl q)) (u q), flip (side (.inr k₀)) (v k₀)⟫_ℝ -
    ⟪flip (side (.inl q)) (u q), flip (side (.inr k₁)) (v k₁)⟫_ℝ =
      -(⟪u q, v k₀⟫_ℝ - ⟪u q, v k₁⟫_ℝ) := by
  rw [flip_opposite_inner _ _ opposite₀, flip_opposite_inner _ _ opposite₁]
  ring

/-- If both candidates are outside the query's observed component, it may be flipped alone. -/
theorem disconnected_candidates_reverse_margin
    (observed : Q → K → Prop) (u : Q → E) (v : K → E)
    (q : Q) (k₀ k₁ : K)
    (outside₀ : ¬ Connected observed (.inl q) (.inr k₀))
    (outside₁ : ¬ Connected observed (.inl q) (.inr k₁)) :
    ∃ u' : Q → E, ∃ v' : K → E,
      (∀ i j, observed i j → ⟪u' i, v' j⟫_ℝ = ⟪u i, v j⟫_ℝ) ∧
      ⟪u' q, v' k₀⟫_ℝ - ⟪u' q, v' k₁⟫_ℝ = -(⟪u q, v k₀⟫_ℝ - ⟪u q, v k₁⟫_ℝ) := by
  let side := componentFlag observed (.inl q)
  refine ⟨fun i => flip (side (.inl i)) (u i), fun j => flip (side (.inr j)) (v j), ?_, ?_⟩
  · intro i j hij
    have hside := component_flag_constant_along_path observed (.inl q)
      (Relation.EqvGen.rel _ _ (ObservedEdge.queryKey hij))
    change side (.inl i) = side (.inr j) at hside
    dsimp only
    rw [hside, flip_same_inner]
  · have hub : Connected observed (.inl q) (.inl q) := Relation.EqvGen.refl _
    apply opposite_keys_margin_negated
    · simp [side, componentFlag, hub, outside₀]
    · simp [side, componentFlag, hub, outside₁]

end InnerProduct

/-- A coordinate-supported component flip can be implemented by one shared linear factor. -/
theorem supported_linear_factor_flip {D : Type*} [Fintype D]
    (side : D → Bool) (requestSide : Bool) (w x : D → ℝ)
    (supported : ∀ i, side i ≠ requestSide → x i = 0) :
    (∑ i, flip (side i) (w i) * x i) = flip requestSide (∑ i, w i * x i) := by
  have pointwise : ∀ i, flip (side i) (w i) * x i = flip requestSide (w i) * x i := by
    intro i
    by_cases h : side i = requestSide
    · rw [h]
    · rw [supported i h, mul_zero, mul_zero]
  simp_rw [pointwise]
  cases requestSide
  · simp [flip]
  · simp [flip, neg_mul, Finset.sum_neg_distrib]

/-- Expected accuracy for a binary selector with common probability p of choosing true. -/
def binaryCorrect (p : ℝ) (gold : Bool) : ℝ := if gold then p else 1 - p

theorem equal_observations_opposite_golds_average_half {O : Type*}
    (predictTrue : O → ℝ) (observed₀ observed₁ : O) (same : observed₀ = observed₁)
    (gold : Bool) :
    (binaryCorrect (predictTrue observed₀) gold +
      binaryCorrect (predictTrue observed₁) (!gold)) / 2 = 1/2 := by
  subst observed₁
  cases gold <;> simp [binaryCorrect]

/-- Ties or abstentions can reduce the unconditional binary success under opposite answers. -/
theorem opposite_golds_with_abstention_upper
    (probTrue probFalse : ℝ) (budget : probTrue + probFalse ≤ 1) :
    (probTrue + probFalse) / 2 ≤ 1/2 :=
  div_le_div_of_nonneg_right budget (by norm_num)

/-- Equality of observed products identifies the reciprocal ratios along every path. -/
theorem rank_one_ratios_along_path (observed : Q → K → Prop)
    (u₀ u₁ : Q → ℝ) (v₀ v₁ : K → ℝ)
    (hu₀ : ∀ q, u₀ q ≠ 0) (hv₁ : ∀ k, v₁ k ≠ 0)
    (equal : ∀ q k, observed q k → u₀ q * v₀ k = u₁ q * v₁ k)
    {x y : Q ⊕ K} (path : Connected observed x y) :
    Sum.elim (fun q => u₁ q / u₀ q) (fun k => v₀ k / v₁ k) x =
      Sum.elim (fun q => u₁ q / u₀ q) (fun k => v₀ k / v₁ k) y := by
  apply equal_along_path observed _ _ path
  intro q k h
  change u₁ q / u₀ q = v₀ k / v₁ k
  apply (div_eq_div_iff (hu₀ q) (hv₁ k)).mpr
  rw [mul_comm (v₀ k), equal q k h]

theorem rank_one_connected_score_forced (observed : Q → K → Prop)
    (u₀ u₁ : Q → ℝ) (v₀ v₁ : K → ℝ)
    (hu₀ : ∀ q, u₀ q ≠ 0) (hv₁ : ∀ k, v₁ k ≠ 0)
    (equal : ∀ q k, observed q k → u₀ q * v₀ k = u₁ q * v₁ k)
    (q : Q) (k : K) (path : Connected observed (.inl q) (.inr k)) :
    u₀ q * v₀ k = u₁ q * v₁ k := by
  have ratios := rank_one_ratios_along_path observed u₀ u₁ v₀ v₁ hu₀ hv₁ equal path
  change u₁ q / u₀ q = v₀ k / v₁ k at ratios
  rw [mul_comm (u₀ q)]
  exact ((div_eq_div_iff (hu₀ q) (hv₁ k)).mp ratios).symm

/-- In rank one with all factors nonzero, endpoint connectivity is also necessary. -/
theorem rank_one_score_identified_iff_connected (observed : Q → K → Prop)
    (u : Q → ℝ) (v : K → ℝ) (hu : ∀ q, u q ≠ 0) (hv : ∀ k, v k ≠ 0)
    (q : Q) (k : K) :
    (∀ (u' : Q → ℝ) (v' : K → ℝ), (∀ i, u' i ≠ 0) → (∀ j, v' j ≠ 0) →
      (∀ i j, observed i j → u i * v j = u' i * v' j) →
      u q * v k = u' q * v' k) ↔ Connected observed (.inl q) (.inr k) := by
  constructor
  · intro identified
    by_contra absent
    let side := componentFlag observed (.inl q)
    let u' := fun i => flip (side (.inl i)) (u i)
    let v' := fun j => flip (side (.inr j)) (v j)
    have hedge : ∀ i j, observed i j → u i * v j = u' i * v' j := by
      intro i j hij
      have hside := component_flag_constant_along_path observed (.inl q)
        (Relation.EqvGen.rel _ _ (ObservedEdge.queryKey hij))
      change side (.inl i) = side (.inr j) at hside
      dsimp [u', v']
      rw [hside]
      cases side (.inr j) <;> simp [flip]
    have hproduct := identified u' v' (fun i => flip_ne_zero (hu i))
      (fun j => flip_ne_zero (hv j)) hedge
    have hub : Connected observed (.inl q) (.inl q) := Relation.EqvGen.refl _
    simp [u', v', side, componentFlag, hub, absent, flip] at hproduct
    have hn : u q * v k ≠ 0 := mul_ne_zero (hu q) (hv k)
    apply hn
    linarith
  · intro path u' v' _ hv' hedge
    exact rank_one_connected_score_forced observed u u' v v' hu hv' hedge q k path

/-- Three exact nonzero-compatible observed entries directly reconstruct a missing rank-one entry. -/
theorem rank_one_missing_rectangle_quotient (a b c d : ℝ) (nonzero : b*c ≠ 0) :
    a*d = ((a*c)*(b*d))/(b*c) :=
  (eq_div_iff nonzero).mpr (by ring)

/-- A zero middle product can leave the missing entry free even along a connected path. -/
theorem rank_one_three_edge_zero_counterexample :
    ∃ a b c d d' : ℝ,
      a*c = 0 ∧ b*c = 0 ∧ b*d = b*d' ∧ a*d = 1 ∧ a*d' = -1 := by
  exact ⟨1,0,0,1,-1,by norm_num⟩

/-- Two-dimensional dot product for an exact finite counterexample. -/
def dotTwo (u v : ℝ × ℝ) : ℝ := u.1 * v.1 + u.2 * v.2

/-- A connected three-edge path need not identify its missing edge at width two. -/
theorem width_two_connected_counterexample :
    ∃ (u₀ u₁ v : Fin 2 → ℝ × ℝ),
      let observed : Fin 2 → Fin 2 → Prop := fun q k => q ≠ 0 ∨ k ≠ 1
      (∀ q k, observed q k → dotTwo (u₀ q) (v k) = dotTwo (u₁ q) (v k)) ∧
      Connected observed (.inl 0) (.inr 1) ∧
      dotTwo (u₀ 0) (v 1) - dotTwo (u₀ 0) (v 0) = 1 ∧
      dotTwo (u₁ 0) (v 1) - dotTwo (u₁ 0) (v 0) = -1 := by
  refine ⟨fun i => if i = 0 then (1,1) else (1,0),
    fun i => if i = 0 then (1,-1) else (1,0),
    fun i => if i = 0 then (1,0) else (1,1), ?_, ?_, ?_, ?_⟩
  · intro q k
    fin_cases q <;> fin_cases k <;> norm_num [dotTwo]
  · exact three_observed_edges_connect _ 0 1 0 1
      (Or.inr (by decide)) (Or.inl (by decide)) (Or.inl (by decide))
  · norm_num [dotTwo]
  · norm_num [dotTwo]

end KAM.BipartiteScoreGauge
