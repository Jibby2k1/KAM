import Mathlib.Analysis.Normed.Module.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.Module.BigOperators
import Mathlib.Data.Finset.Card
import Mathlib.Data.Finset.Prod
import Mathlib.Data.List.Infix
import Mathlib.Data.List.Nodup
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

/-!
### The idealized protected block read

The specification uses a finite set of selected blocks and real arithmetic. It models the
causal set of readable tokens, online softmax rescaling and the error at fixed query/key/value
states. Exact-weight statements do not require any assumptions about the router's proxies.
-/

open scoped BigOperators

namespace KAM.ProtectedShortlist

/-- Include current, preceding and first blocks, plus the admissible older shortlist. -/
def protectedBlocks (queryBlock : ℕ) (older : Finset ℕ) : Finset ℕ :=
  insert queryBlock (insert (queryBlock - 1) (insert 0 (older.filter (fun b => 0 < b ∧ b < queryBlock - 1))))

def causalTokens (queryPos blockWidth : ℕ) (blocks : Finset ℕ) : Finset ℕ :=
  (Finset.range (queryPos + 1)).filter (fun token => token / blockWidth ∈ blocks)

theorem protected_forced (queryBlock : ℕ) (older : Finset ℕ) :
    queryBlock ∈ protectedBlocks queryBlock older ∧
    queryBlock - 1 ∈ protectedBlocks queryBlock older ∧
    0 ∈ protectedBlocks queryBlock older := by
  simp [protectedBlocks]

theorem protected_budget (queryBlock : ℕ) (older : Finset ℕ) :
    (protectedBlocks queryBlock older).card ≤ older.card + 3 := by
  have h₀ := Finset.card_filter_le (s := older) (p := fun b => 0 < b ∧ b < queryBlock - 1)
  have h₁ := Finset.card_insert_le 0 (older.filter (fun b => 0 < b ∧ b < queryBlock - 1))
  have h₂ := Finset.card_insert_le (queryBlock - 1) (insert 0 (older.filter (fun b => 0 < b ∧ b < queryBlock - 1)))
  have h₃ := Finset.card_insert_le queryBlock
    (insert (queryBlock - 1) (insert 0 (older.filter (fun b => 0 < b ∧ b < queryBlock - 1))))
  unfold protectedBlocks
  omega

theorem causal_read {q width t : ℕ} {blocks : Finset ℕ}
    (h : t ∈ causalTokens q width blocks) : t ≤ q := by
  exact Nat.lt_succ_iff.mp (Finset.mem_range.mp (Finset.mem_filter.mp h).1)

theorem protected_reads_current (q width : ℕ) (older : Finset ℕ) :
    q ∈ causalTokens q width (protectedBlocks (q / width) older) := by
  simp [causalTokens, protectedBlocks]

theorem protected_reads_first {q width t : ℕ} (older : Finset ℕ)
    (visible : t ≤ q) (first : t < width) :
    t ∈ causalTokens q width (protectedBlocks (q / width) older) := by
  refine Finset.mem_filter.mpr ⟨Finset.mem_range.mpr (Nat.lt_succ_iff.mpr visible), ?_⟩
  rw [Nat.div_eq_of_lt first]
  exact (protected_forced (q / width) older).2.2

theorem causal_mask_is_dense_of_complete {q width : ℕ} {blocks : Finset ℕ}
    (complete : ∀ t ≤ q, t / width ∈ blocks) :
    causalTokens q width blocks = Finset.range (q + 1) := by
  ext t
  constructor
  · exact fun h => (Finset.mem_filter.mp h).1
  · intro h
    exact Finset.mem_filter.mpr ⟨h, complete _ (Nat.lt_succ_iff.mp (Finset.mem_range.mp h))⟩

/-- Each query reads at most width times the number of selected blocks. -/
theorem token_budget (q width : ℕ) (blocks : Finset ℕ) (positive : 0 < width) :
    (causalTokens q width blocks).card ≤ blocks.card * width := by
  let key : ℕ → ℕ × ℕ := fun t => (t / width, t % width)
  let pairs : Finset (ℕ × ℕ) := blocks ×ˢ Finset.range width
  have hm : Set.MapsTo key (causalTokens q width blocks) pairs := by
    intro t ht
    change key t ∈ pairs
    apply Finset.mem_product.mpr
    show t / width ∈ blocks ∧ t % width ∈ Finset.range width
    exact ⟨(Finset.mem_filter.mp ht).2, Finset.mem_range.mpr (Nat.mod_lt t positive)⟩
  have hi : Set.InjOn key (causalTokens q width blocks) := by
    intro a _ b _ same
    have div : a / width = b / width := congrArg Prod.fst same
    have mod : a % width = b % width := congrArg Prod.snd same
    calc
      a = width * (a / width) + a % width := (Nat.div_add_mod a width).symm
      _ = width * (b / width) + b % width := by rw [div, mod]
      _ = b := Nat.div_add_mod b width
  calc
    (causalTokens q width blocks).card ≤ pairs.card := Finset.card_le_card_of_injOn key hm hi
    _ = blocks.card * width := by simp [pairs]

section ActiveRoute

/-- Preserve the greedy prefix unless a nonempty prefix lacks block zero.
In that case the final active candidate slot is used for block zero. -/
def forceFirst (chosen : List ℕ) : List ℕ :=
  if chosen = [] ∨ 0 ∈ chosen then chosen else chosen.dropLast ++ [0]

theorem forceFirst_length (chosen : List ℕ) :
    (forceFirst chosen).length = chosen.length := by
  by_cases already : chosen = [] ∨ 0 ∈ chosen
  · simp [forceFirst, already]
  · have h := List.ne_nil_iff_length_pos.mp (fun e => already (Or.inl e))
    simp only [forceFirst, if_neg already, List.length_append, List.length_dropLast, List.length_singleton]
    omega

theorem forceFirst_mem_zero {chosen : List ℕ} (nonempty : chosen ≠ []) :
    0 ∈ forceFirst chosen := by
  by_cases haveZero : 0 ∈ chosen
  · simp [forceFirst, haveZero]
  · simp [forceFirst, nonempty, haveZero]

theorem forceFirst_mem_origin {chosen : List ℕ} {block : ℕ} (selected : block ∈ forceFirst chosen) :
    block = 0 ∨ block ∈ chosen := by
  by_cases already : chosen = [] ∨ 0 ∈ chosen
  · exact Or.inr (by simpa [forceFirst, already] using selected)
  · have h : block ∈ chosen.dropLast ∨ block = 0 := by simpa [forceFirst, already] using selected
    exact h.elim (fun v => Or.inr (List.mem_of_mem_dropLast v)) Or.inl

theorem forceFirst_no_duplicates {chosen : List ℕ} (distinct : chosen.Nodup) :
    (forceFirst chosen).Nodup := by
  by_cases already : chosen = [] ∨ 0 ∈ chosen
  · simpa [forceFirst, already] using distinct
  · rw [forceFirst, if_neg already, List.nodup_append]
    refine ⟨List.Nodup.sublist (List.dropLast_sublist _) distinct, by simp, ?_⟩
    intro a ha b hb equal
    have hz : b = 0 := by simpa using hb
    have hit : 0 ∈ chosen := (equal.trans hz) ▸ List.mem_of_mem_dropLast ha
    exact already (Or.inr hit)

/-- The list models the slots actually read. The current and previous blocks
precede the pinned greedy prefix of a complete ranked list of older candidates. -/
def activeBlockList (query budget : ℕ) (rankedOlder : List ℕ) : List ℕ :=
  match query with
  | 0 => [0]
  | q + 1 => (q+1) :: q :: forceFirst (rankedOlder.take (budget-2))

theorem activeBlockList_length {query budget : ℕ} (rankedOlder : List ℕ)
    (complete : rankedOlder.length = query - 1) (enough : 3 ≤ budget) :
    (activeBlockList query budget rankedOlder).length = min budget (query+1) := by
  cases query with
  | zero => simp [activeBlockList, show 1 ≤ budget by omega]
  | succ q =>
    simp only [activeBlockList, List.length_cons, forceFirst_length, List.length_take, complete,
      Nat.succ_sub_one]
    omega

theorem activeBlockList_contains_forced {query budget : ℕ} (rankedOlder : List ℕ)
    (complete : rankedOlder.length = query - 1) (enough : 3 ≤ budget) :
    query ∈ activeBlockList query budget rankedOlder ∧
      query-1 ∈ activeBlockList query budget rankedOlder ∧
      0 ∈ activeBlockList query budget rankedOlder := by
  cases query with
  | zero => simp [activeBlockList]
  | succ q =>
    simp only [activeBlockList, Nat.succ_sub_one, List.mem_cons, true_or, or_true, true_and]
    by_cases empty : q = 0
    · simp [empty]
    · apply Or.inr
      apply Or.inr
      apply forceFirst_mem_zero
      apply List.ne_nil_iff_length_pos.mpr
      rw [List.length_take, complete, Nat.succ_sub_one]
      omega

theorem activeBlockList_no_duplicates {query budget : ℕ} (rankedOlder : List ℕ)
    (complete : rankedOlder.length = query - 1) (distinct : rankedOlder.Nodup)
    (older : ∀ b ∈ rankedOlder, b < query - 1) :
    (activeBlockList query budget rankedOlder).Nodup := by
  cases query with
  | zero => simp [activeBlockList]
  | succ q =>
    cases q with
    | zero =>
      have empty : rankedOlder = [] := List.length_eq_zero_iff.mp (by simpa using complete)
      simp [activeBlockList, empty, forceFirst]
    | succ q =>
      have strictlyOlder {b : ℕ} (h : b ∈ forceFirst (rankedOlder.take (budget-2))) : b < q+1 := by
        rcases forceFirst_mem_origin h with rfl | prior
        · omega
        · exact older _ (List.mem_of_mem_take prior)
      rw [activeBlockList, List.nodup_cons, List.nodup_cons]
      refine ⟨?_, ?_, forceFirst_no_duplicates (List.Nodup.sublist (List.take_sublist _ _) distinct)⟩
      · simp only [List.mem_cons, Nat.succ.injEq, Nat.succ_ne_self, false_or]
        exact fun h => (not_lt_of_ge (Nat.le_succ _)) (strictlyOlder h)
      · exact fun h => (lt_irrefl _) (strictlyOlder h)

/-- Forcing block zero commutes with prepending a nonzero candidate to any nonempty prefix. -/
theorem forceFirst_cons_nonzero {head : ℕ} {tail : List ℕ} (nonzero : head ≠ 0) (nonempty : tail ≠ []) :
    forceFirst (head :: tail) = head :: forceFirst tail := by
  by_cases contains : 0 ∈ tail
  · simp [forceFirst, contains]
  · have opposite : 0 ≠ head := nonzero.symm
    simp [forceFirst, nonempty, contains, opposite, List.dropLast_cons_of_ne_nil nonempty]

/-- Among a ranked distinct list containing zero, forcing zero in a prefix of
    size k+1 leaves exactly the k highest ranked nonzero candidates. -/
theorem forceFirst_keeps_ranked_nonzero (ranked : List ℕ) (distinct : ranked.Nodup)
    (hasZero : 0 ∈ ranked) (k : ℕ) :
    (forceFirst (ranked.take (k+1))).filter (· != 0) = (ranked.filter (· != 0)).take k := by
  induction ranked generalizing k with
  | nil => simp at hasZero
  | cons head tail ih =>
    by_cases zero : head = 0
    · subst head
      have notZero := (List.nodup_cons.mp distinct).1
      have values : ∀ a ∈ tail, (a != 0) = true := by
        intro a member
        apply bne_iff_ne.mpr
        exact fun same => notZero (same ▸ member)
      have all := List.filter_eq_self.mpr values
      have part : (tail.take k).filter (· != 0) = tail.take k :=
        List.filter_eq_self.mpr (fun a ha => values a (List.mem_of_mem_take ha))
      simp [forceFirst, all, part]
    · have opposite : 0 ≠ head := fun same => zero same.symm
      have inTail : 0 ∈ tail := by simpa [opposite] using hasZero
      have hTail : tail.Nodup := (List.nodup_cons.mp distinct).2
      cases k with
      | zero => simp [forceFirst, zero, opposite]
      | succ n =>
        have nonempty : tail.take (n+1) ≠ [] := by
          apply List.ne_nil_iff_length_pos.mpr
          rw [List.length_take]
          have positive := List.ne_nil_iff_length_pos.mp (List.ne_nil_of_mem inTail)
          omega
        simp only [List.take_succ_cons, forceFirst_cons_nonzero zero nonempty, List.filter_cons,
          bne_iff_ne, zero, ne_eq, not_false_eq_true, if_true]
        rw [ih hTail inTail n]

end ActiveRoute

section RequiredOverlay

variable {Slot : Type*} [DecidableEq Slot]

def replaceSlot (slots : Finset Slot) (removed added : Slot) : Finset Slot :=
  insert added (slots.erase removed)

/-- If a mandatory slot is absent and all mandatory slots fit, an occupied
    nonmandatory slot is available for replacement. -/
theorem missing_required_has_flexible_slot {slots required : Finset Slot} {added : Slot}
    (requiredSize : required.card ≤ slots.card) (wanted : added ∈ required) (absent : added ∉ slots) :
    ∃ removed ∈ slots, removed ∉ required := by
  by_contra! allRequired
  have subset : slots ⊆ required := fun i hi => allRequired i hi
  have equal := Finset.eq_of_subset_of_card_le subset requiredSize
  exact absent (equal.symm ▸ wanted)

/-- Removing an occupied slot and inserting an absent one preserves the physical budget. -/
theorem replace_slot_preserves_card {slots : Finset Slot} {removed added : Slot}
    (occupied : removed ∈ slots) (absent : added ∉ slots) :
    (replaceSlot slots removed added).card = slots.card := by
  have absentInErase : added ∉ slots.erase removed := fun h => absent (Finset.mem_of_mem_erase h)
  rw [replaceSlot, Finset.card_insert_of_notMem absentInErase, Finset.card_erase_add_one occupied]

/-- All previously retained required slots survive when the removed slot was flexible. -/
theorem replace_slot_preserves_required {slots required : Finset Slot} {removed added : Slot}
    (flexible : removed ∉ required) :
    slots ∩ required ⊆ replaceSlot slots removed added := by
  intro i hi
  obtain ⟨wasSelected, needed⟩ := Finset.mem_inter.mp hi
  have different : i ≠ removed := fun eq => flexible (eq ▸ needed)
  exact Finset.mem_insert_of_mem (Finset.mem_erase.mpr ⟨different, wasSelected⟩)

theorem replace_slot_includes_added (slots : Finset Slot) (removed added : Slot) :
    added ∈ replaceSlot slots removed added := by
  simp [replaceSlot]

/-- A fixed-budget overlay stays admissible when every new slot is admissible. -/
theorem replace_slot_preserves_admissibility {slots eligible : Finset Slot} {removed added : Slot}
    (before : slots ⊆ eligible) (valid : added ∈ eligible) :
    replaceSlot slots removed added ⊆ eligible := by
  intro i hi
  rcases Finset.mem_insert.mp hi with rfl | retained
  · exact valid
  · exact before (Finset.mem_of_mem_erase retained)

end RequiredOverlay

section RealAttention

variable {Index V : Type*} [SeminormedAddCommGroup V] [NormedSpace ℝ V]

noncomputable def mass (set : Finset Index) (w : Index → ℝ) : ℝ :=
  ∑ i ∈ set, w i

noncomputable def weighted (set : Finset Index) (w : Index → ℝ) (v : Index → V) : V :=
  ∑ i ∈ set, w i • v i

noncomputable def read (set : Finset Index) (w : Index → ℝ) (v : Index → V) : V :=
  (mass set w)⁻¹ • weighted set w v

theorem retained_mass_mul_read (set : Finset Index) (w : Index → ℝ) (v : Index → V)
    (hm : mass set w ≠ 0) : mass set w • read set w v = weighted set w v := by
  simp [read, smul_smul, hm]

/-- The exact error is the omitted weighted residual around the retained readout. -/
theorem omitted_residual [DecidableEq Index] (full keep : Finset Index) (w : Index → ℝ) (v : Index → V)
    (subset : keep ⊆ full) (normalized : mass full w = 1) (hm : mass keep w ≠ 0) :
    read full w v - read keep w v =
      ∑ i ∈ full \ keep, w i • (v i - read keep w v) := by
  let a := read keep w v
  have hmass : mass (full \ keep) w + mass keep w = 1 := by
    unfold mass
    rw [Finset.sum_sdiff subset]
    exact normalized
  have hvalue : weighted (full \ keep) w v + weighted keep w v = weighted full w v := by
    unfold weighted
    exact Finset.sum_sdiff subset
  have hscaled : mass keep w • a = weighted keep w v := retained_mass_mul_read keep w v hm
  have hfull : read full w v = weighted full w v := by simp [read, normalized]
  change read full w v - a = _
  calc
    read full w v - a = weighted (full \ keep) w v + mass keep w • a - a := by
      rw [hfull, ← hvalue, hscaled]
    _ = weighted (full \ keep) w v - mass (full \ keep) w • a := by
      have hpartition : mass (full \ keep) w • a + mass keep w • a = a := by
        rw [← add_smul, hmass, one_smul]
      calc
        _ = weighted (full \ keep) w v + mass keep w • a -
            (mass (full \ keep) w • a + mass keep w • a) :=
          congrArg (fun x => weighted (full \ keep) w v + mass keep w • a - x) hpartition.symm
        _ = _ := by abel
    _ = ∑ i ∈ full \ keep, w i • (v i - a) := by
      simp only [weighted, mass, Finset.sum_smul, smul_sub, Finset.sum_sub_distrib]

theorem omitted_error_radius [DecidableEq Index] (full keep : Finset Index) (w : Index → ℝ) (v : Index → V)
    (subset : keep ⊆ full) (normalized : mass full w = 1) (hm : mass keep w ≠ 0)
    (positive : ∀ i ∈ full \ keep, 0 ≤ w i) (radius : ℝ)
    (bounded : ∀ i ∈ full \ keep, ‖v i - read keep w v‖ ≤ radius) :
    ‖read full w v - read keep w v‖ ≤ mass (full \ keep) w * radius := by
  rw [omitted_residual full keep w v subset normalized hm]
  calc
    ‖∑ i ∈ full \ keep, w i • (v i - read keep w v)‖ ≤
        ∑ i ∈ full \ keep, ‖w i • (v i - read keep w v)‖ := norm_sum_le _ _
    _ ≤ ∑ i ∈ full \ keep, w i * radius := by
      apply Finset.sum_le_sum
      intro i hi
      rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (positive i hi)]
      exact mul_le_mul_of_nonneg_left (bounded i hi) (positive i hi)
    _ = _ := by simp only [mass, Finset.sum_mul]

/-- A pivot change scales the exact online-softmax denominator by one common factor. -/
theorem pivot_mass (set : Finset Index) (score : Index → ℝ) (old new : ℝ) :
    mass set (fun i => Real.exp (score i - new)) =
      Real.exp (old - new) * mass set (fun i => Real.exp (score i - old)) := by
  unfold mass
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro i _
  have add_delta : score i - new = (old - new) + (score i - old) := by ring
  change Real.exp (score i - new) = Real.exp (old - new) * Real.exp (score i - old)
  rw [add_delta, Real.exp_add]

/-- The value numerator uses the same pivot factor as the denominator. -/
theorem pivot_weighted (set : Finset Index) (score : Index → ℝ) (v : Index → V) (old new : ℝ) :
    weighted set (fun i => Real.exp (score i - new)) v =
      Real.exp (old - new) • weighted set (fun i => Real.exp (score i - old)) v := by
  unfold weighted
  rw [Finset.smul_sum]
  apply Finset.sum_congr rfl
  intro i _
  have add_delta : score i - new = (old - new) + (score i - old) := by ring
  rw [smul_smul]
  change Real.exp (score i - new) • v i = (Real.exp (old - new) * Real.exp (score i - old)) • v i
  rw [add_delta, Real.exp_add]

/-- Append a disjoint block and update both online-softmax accumulators in real arithmetic. -/
theorem online_softmax_append [DecidableEq Index] (past block : Finset Index) (disjoint : Disjoint past block)
    (score : Index → ℝ) (v : Index → V) (old new : ℝ) :
    mass (past ∪ block) (fun i => Real.exp (score i - new)) =
      Real.exp (old - new) * mass past (fun i => Real.exp (score i - old)) +
        mass block (fun i => Real.exp (score i - new)) ∧
    weighted (past ∪ block) (fun i => Real.exp (score i - new)) v =
      Real.exp (old - new) • weighted past (fun i => Real.exp (score i - old)) v +
        weighted block (fun i => Real.exp (score i - new)) v := by
  constructor
  · conv_lhs => unfold mass; rw [Finset.sum_union disjoint]
    exact congrArg (fun x => x + mass block (fun i => Real.exp (score i - new))) (pivot_mass past score old new)
  · conv_lhs => unfold weighted; rw [Finset.sum_union disjoint]
    exact congrArg (fun x => x + weighted block (fun i => Real.exp (score i - new)) v)
      (pivot_weighted past score v old new)

/-- A valid finite row with at least one key has a positive exponential denominator. -/
theorem exponential_mass_positive (set : Finset Index) (nonempty : set.Nonempty)
    (score : Index → ℝ) (pivot : ℝ) : 0 < mass set (fun i => Real.exp (score i - pivot)) := by
  unfold mass
  exact Finset.sum_pos (fun i _ => Real.exp_pos (score i - pivot)) nonempty

/-- The final normalized read is independent of the real-arithmetic pivot. -/
theorem online_softmax_read_invariant (set : Finset Index) (nonempty : set.Nonempty)
    (score : Index → ℝ) (v : Index → V) (old new : ℝ) :
    read set (fun i => Real.exp (score i - new)) v = read set (fun i => Real.exp (score i - old)) v := by
  have hα : Real.exp (old - new) ≠ 0 := (Real.exp_pos _).ne'
  have hz : mass set (fun i => Real.exp (score i - old)) ≠ 0 :=
    (exponential_mass_positive set nonempty score old).ne'
  have cancel : (Real.exp (old - new) * mass set (fun i => Real.exp (score i - old)))⁻¹ *
      Real.exp (old - new) = (mass set (fun i => Real.exp (score i - old)))⁻¹ := by
    field_simp [hα, hz]
  unfold read
  rw [pivot_mass set score old new, pivot_weighted set score v old new, smul_smul, cancel]

/-- Separate perturbations of the value numerator and denominator after normalization. -/
theorem final_normalization_error (numerator approximate : V) (z z' : ℝ) (nonneg : 0 ≤ z') :
    ‖z⁻¹ • numerator - (z')⁻¹ • approximate‖ ≤
      |z⁻¹ - (z')⁻¹| * ‖numerator‖ + (z')⁻¹ * ‖numerator - approximate‖ := by
  have split : z⁻¹ • numerator - (z')⁻¹ • approximate =
      (z⁻¹ - (z')⁻¹) • numerator + (z')⁻¹ • (numerator - approximate) := by
    rw [sub_smul, smul_sub]
    abel
  rw [split]
  apply (norm_add_le _ _).trans_eq
  simp only [norm_smul, Real.norm_eq_abs]
  rw [abs_of_nonneg (inv_nonneg.mpr nonneg)]

/-- If the effective normalized coefficients change, their L1 error bounds the value error. -/
theorem normalized_weight_error (set : Finset Index) (w w' : Index → ℝ) (v : Index → V)
    (total : mass set w = 1) (total' : mass set w' = 1) (radius : ℝ)
    (values : ∀ i ∈ set, ‖v i‖ ≤ radius) :
    ‖read set w v - read set w' v‖ ≤ (∑ i ∈ set, |w i - w' i|) * radius := by
  simp only [read, total, total', inv_one, one_smul]
  have decomposition : weighted set w v - weighted set w' v = ∑ i ∈ set, (w i - w' i) • v i := by
    simp [weighted, sub_smul, Finset.sum_sub_distrib]
  rw [decomposition]
  calc
    ‖∑ i ∈ set, (w i - w' i) • v i‖ ≤ ∑ i ∈ set, ‖(w i - w' i) • v i‖ := norm_sum_le _ _
    _ ≤ ∑ i ∈ set, |w i - w' i| * radius := by
      apply Finset.sum_le_sum
      intro i hi
      rw [norm_smul, Real.norm_eq_abs]
      exact mul_le_mul_of_nonneg_left (values i hi) (abs_nonneg _)
    _ = _ := by rw [Finset.sum_mul]

end RealAttention

section LayerDrift

variable {V : Type*} [SeminormedAddCommGroup V]

/-- A local approximation error and a layer Lipschitz bound propagate additively. -/
theorem layer_error_step (f g : V → V) (x y : V) (L δ : ℝ)
    (smooth : ‖f x - f y‖ ≤ L * ‖x - y‖) (local_error : ‖f y - g y‖ ≤ δ) :
    ‖f x - g y‖ ≤ L * ‖x - y‖ + δ := by
  have split : f x - g y = (f x - f y) + (f y - g y) := by abel
  rw [split]
  exact (norm_add_le _ _).trans (add_le_add smooth local_error)

/-- Inductively compose checked layer bounds along two executions. -/
theorem layer_error_chain (dense sparse : ℕ → V) (L δ bound : ℕ → ℝ)
    (positive : ∀ n, 0 ≤ L n) (initial : ‖dense 0 - sparse 0‖ ≤ bound 0)
    (step : ∀ n, ‖dense (n + 1) - sparse (n + 1)‖ ≤ L n * ‖dense n - sparse n‖ + δ n)
    (budget : ∀ n, L n * bound n + δ n ≤ bound (n + 1)) :
    ∀ n, ‖dense n - sparse n‖ ≤ bound n := by
  intro n
  induction n with
  | zero => exact initial
  | succ n ih =>
      exact (step n).trans ((add_le_add_right (mul_le_mul_of_nonneg_left ih (positive n)) (δ n)).trans (budget n))

end LayerDrift

end KAM.ProtectedShortlist
