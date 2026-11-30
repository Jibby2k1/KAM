import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Fintype.Card
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
The coverage term scores each query aspect by its best selected item.
The additive relevance term has the same marginal in every selected set.
-/

namespace KAM.AspectCoverage

open scoped BigOperators

variable {I : Type*}

noncomputable def marginal (aspects : Finset I) (current candidate : I → ℝ) : ℝ :=
  ∑ i ∈ aspects, (max (current i) (candidate i) - current i)

theorem individual_gain_nonnegative (current candidate : ℝ) :
    0 ≤ max current candidate - current :=
  sub_nonneg.mpr (le_max_left _ _)

theorem individual_gain_antitone (earlier later candidate : ℝ) (nested : earlier ≤ later) :
    max later candidate - later ≤ max earlier candidate - earlier := by
  by_cases above : candidate ≤ later
  · rw [max_eq_left above, sub_self]
    exact individual_gain_nonnegative _ _
  · have beyond : later ≤ candidate := le_of_not_ge above
    rw [max_eq_right beyond, max_eq_right (nested.trans beyond)]
    linarith

/-- Expanding a selected set can only raise the current per-aspect maxima.
    Under that condition each candidate's remaining coverage gain decreases. -/
theorem aspect_marginal_diminishes (aspects : Finset I) (smaller larger candidate : I → ℝ)
    (nested : ∀ i, smaller i ≤ larger i) :
    marginal aspects larger candidate ≤ marginal aspects smaller candidate := by
  exact Finset.sum_le_sum (fun i _ => individual_gain_antitone _ _ _ (nested i))

theorem aspect_plus_relevance_diminishes (aspects : Finset I) (smaller larger candidate : I → ℝ)
    (mix relevance : ℝ) (nonnegative : 0 ≤ mix) (nested : ∀ i, smaller i ≤ larger i) :
    mix * marginal aspects larger candidate + relevance ≤
      mix * marginal aspects smaller candidate + relevance := by
  exact add_le_add_right (mul_le_mul_of_nonneg_left
    (aspect_marginal_diminishes aspects smaller larger candidate nested) nonnegative) _

/-- If the best remaining item accounts for at least an inverse-budget share
    of the deficit, the greedy update contracts that deficit by one such share. -/
theorem greedy_deficit_step (opt current gain budget : ℝ)
    (share : (opt - current) / budget ≤ gain) :
    opt - (current + gain) ≤ (1 - 1 / budget) * (opt - current) := by
  have h : 1 / budget * (opt - current) = (opt - current) / budget := by ring
  rw [sub_mul, one_mul, h]
  linarith

/-- Iterating a nonnegative contraction gives a geometric residual bound. -/
theorem greedy_deficit_iterate (deficit : ℕ → ℝ) (factor : ℝ) (nonnegative : 0 ≤ factor)
    (contract : ∀ n, deficit (n + 1) ≤ factor * deficit n) (steps : ℕ) :
    deficit steps ≤ factor ^ steps * deficit 0 := by
  induction steps with
  | zero => simp
  | succ n ih =>
      calc
        deficit (n + 1) ≤ factor * deficit n := contract n
        _ ≤ factor * (factor ^ n * deficit 0) := mul_le_mul_of_nonneg_left ih nonnegative
        _ = factor ^ (n + 1) * deficit 0 := by rw [pow_succ]; ring

/-- Covering disjoint evidence groups requires at least one distinct document per group. -/
theorem disjoint_step_budget {Step Doc : Type*} [DecidableEq Step] [DecidableEq Doc]
    (steps : Finset Step) (retrieved : Finset Doc) (support : Step → Finset Doc)
    (separate : ∀ i ∈ steps, ∀ j ∈ steps, i ≠ j → Disjoint (support i) (support j))
    (hit : ∀ i ∈ steps, ∃ d ∈ retrieved, d ∈ support i) :
    steps.card ≤ retrieved.card := by
  classical
  let pick (i : {s // s ∈ steps}) : {d // d ∈ retrieved} :=
    ⟨Classical.choose (hit i.1 i.2), (Classical.choose_spec (hit i.1 i.2)).1⟩
  have member (i : {s // s ∈ steps}) : (pick i).1 ∈ support i.1 :=
    (Classical.choose_spec (hit i.1 i.2)).2
  have distinct : Function.Injective pick := by
    intro i j equal
    apply Subtype.ext
    by_contra h
    exact (Finset.disjoint_left.mp (separate i.1 i.2 j.1 j.2 h))
      (member i) (by rw [equal]; exact member j)
  simpa using Fintype.card_le_of_injective pick distinct

/-- Equal binary relevance at every rank leaves step completion undetermined. -/
theorem identical_relevance_can_miss_step :
    ∃ (gold : Finset (Fin 3)) (groups : List (Finset (Fin 3))) (a b : List (Fin 3)),
      a.map (fun doc => decide (doc ∈ gold)) = b.map (fun doc => decide (doc ∈ gold)) ∧
        (∀ group ∈ groups, ∃ doc ∈ a, doc ∈ group) ∧
        ¬ (∀ group ∈ groups, ∃ doc ∈ b, doc ∈ group) := by
  refine ⟨{0,1,2},[{0,1},{2}],[0,2],[0,1],?_⟩
  decide


/-- If each step has a witness in the pool, one can cover all steps with at most
one selected document per step. Several steps can use the same witness. -/
theorem witness_subset_covers_steps {Step Doc : Type*} [DecidableEq Step] [DecidableEq Doc]
    (steps : Finset Step) (pool : Finset Doc) (support : Step → Finset Doc)
    (hit : ∀ i ∈ steps, ∃ d ∈ pool, d ∈ support i) :
    ∃ selected : Finset Doc, selected ⊆ pool ∧ selected.card ≤ steps.card ∧
      ∀ i ∈ steps, ∃ d ∈ selected, d ∈ support i := by
  classical
  let pick (i : {s // s ∈ steps}) := Classical.choose (hit i.1 i.2)
  let selected := Finset.univ.image pick
  refine ⟨selected, ?_, ?_, ?_⟩
  · intro d hd
    obtain ⟨i, _, equal⟩ := Finset.mem_image.mp hd
    exact equal ▸ (Classical.choose_spec (hit i.1 i.2)).1
  · calc
      selected.card ≤ (Finset.univ : Finset {s // s ∈ steps}).card := Finset.card_image_le
      _ = steps.card := by simp
  · intro i hi
    let x : {s // s ∈ steps} := ⟨i, hi⟩
    exact ⟨pick x, Finset.mem_image.mpr ⟨x, Finset.mem_univ _, rfl⟩,
      (Classical.choose_spec (hit i hi)).2⟩

/-- For a budget no smaller than the number of steps, the presence of one
witness per step in the pool is the exact limit of an oracle reranker. -/
theorem oracle_cover_iff_pool_witnesses {Step Doc : Type*} [DecidableEq Step] [DecidableEq Doc]
    (steps : Finset Step) (pool : Finset Doc) (support : Step → Finset Doc) (budget : ℕ)
    (enough : steps.card ≤ budget) :
    (∃ selected : Finset Doc, selected ⊆ pool ∧ selected.card ≤ budget ∧
       ∀ i ∈ steps, ∃ d ∈ selected, d ∈ support i) ↔
      ∀ i ∈ steps, ∃ d ∈ pool, d ∈ support i := by
  constructor
  · rintro ⟨selected, sub, _, hit⟩ i hi
    obtain ⟨d, member, evidence⟩ := hit i hi
    exact ⟨d, sub member, evidence⟩
  · intro hit
    obtain ⟨selected, sub, size, cover⟩ := witness_subset_covers_steps steps pool support hit
    exact ⟨selected, sub, size.trans enough, cover⟩

end KAM.AspectCoverage
