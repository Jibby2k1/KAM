import Mathlib.Data.Nat.Basic
import Mathlib.Data.Fin.Basic

/-!
### Checkable invariants for the protected incremental cache

The state holds a projected key/value history, one proxy per complete 16-token
group, and the active route seeded every 32 positions. A deterministic selector
may read only eligible complete groups. The model allows arbitrary uninitialized
future cells and arbitrary starting alignment. All arithmetic and reads here
are exact, with fixed input projections.
-/

namespace KAM.CachedRouting

def put {A : Type*} (buffer : ℕ → A) (pos : ℕ) (entry : A) : ℕ → A :=
  fun i => if i = pos then entry else buffer i

def groupOf {K P : Type*} (proxy : (Fin 16 → K) → P) (keys : ℕ → K) (g : ℕ) : P :=
  proxy (fun i => keys (16 * g + i.val))

def completeKeys {K : Type*} (stored reference : ℕ → K) (n : ℕ) : Prop :=
  ∀ i < n, stored i = reference i

def completeMeans {K P : Type*} (proxy : (Fin 16 → K) → P)
    (keys : ℕ → K) (means : ℕ → P) (n : ℕ) : Prop :=
  ∀ g, 16 * (g + 1) ≤ n → means g = groupOf proxy keys g

def appendMean {K P : Type*} (proxy : (Fin 16 → K) → P) (keys : ℕ → K)
    (means : ℕ → P) (n : ℕ) : ℕ → P :=
  if n % 16 = 15 then put means (n / 16) (groupOf proxy keys (n / 16))
  else means

theorem put_grows_complete_keys {K : Type*} (stored reference : ℕ → K) (n : ℕ)
    (initial : completeKeys stored reference n) :
    completeKeys (put stored n (reference n)) reference (n + 1) := by
  intro i hi
  by_cases same : i = n
  · simp [put, same]
  · have before : i < n := by omega
    simp [put, same, initial i before]

theorem complete_group_eq {K P : Type*} (proxy : (Fin 16 → K) → P)
    (stored reference : ℕ → K) (n g : ℕ)
    (past : completeKeys stored reference n) (complete : 16 * (g + 1) ≤ n) :
    groupOf proxy stored g = groupOf proxy reference g := by
  unfold groupOf
  congr 1
  funext i
  exact past (16 * g + i.val) (by have := i.isLt; omega)

theorem append_mean_grows_complete_groups {K P : Type*} (proxy : (Fin 16 → K) → P)
    (stored reference : ℕ → K) (means : ℕ → P) (n : ℕ)
    (hasKeys : completeKeys stored reference (n + 1))
    (initial : completeMeans proxy reference means n) :
    completeMeans proxy reference (appendMean proxy stored means n) (n + 1) := by
  intro g complete
  by_cases new : 16 * (g + 1) = n + 1
  · have boundary : n % 16 = 15 := by omega
    have current : g = n / 16 := by omega
    unfold appendMean
    rw [if_pos boundary, ← current]
    simpa [put] using complete_group_eq proxy stored reference (n + 1) g hasKeys complete
  · have old : 16 * (g + 1) ≤ n := by omega
    have different : g ≠ n / 16 := by omega
    unfold appendMean
    split
    · simpa [put, different] using initial g old
    · exact initial g old

def seedAt (pos : ℕ) : ℕ := (pos / 32) * 32

def eligible (seed : ℕ) : ℕ := (seed / 64 - 1) * 4

def eagerRoute {K P Q R : Type*} (proxy : (Fin 16 → K) → P)
    (select : ℕ → Q → (ℕ → P) → R) (keys : ℕ → K) (query : ℕ → Q) (pos : ℕ) : R :=
  select (seedAt pos) (query (seedAt pos)) (groupOf proxy keys)

def selectorCausal {P Q R : Type*} (select : ℕ → Q → (ℕ → P) → R) : Prop :=
  ∀ seed q a b, (∀ g < eligible seed, a g = b g) → select seed q a = select seed q b

theorem eligible_groups_are_ready (seed g : ℕ) (ok : g < eligible seed) :
    16 * (g + 1) ≤ seed := by
  unfold eligible at ok
  omega

theorem seed_at_tile_start (n : ℕ) (boundary : n % 32 = 0) : seedAt n = n := by
  unfold seedAt
  omega

theorem interior_seed_unchanged (n : ℕ) (interior : n % 32 ≠ 0) :
    seedAt n = seedAt (n - 1) := by
  unfold seedAt
  omega

structure Buffers (K P R : Type*) where
  keys : ℕ → K
  means : ℕ → P
  route : R

def sound {K P Q R : Type*} (proxy : (Fin 16 → K) → P)
    (select : ℕ → Q → (ℕ → P) → R) (keys : ℕ → K) (query : ℕ → Q)
    (state : Buffers K P R) (n : ℕ) : Prop :=
  completeKeys state.keys keys n ∧ completeMeans proxy keys state.means n ∧
    (0 < n → state.route = eagerRoute proxy select keys query (n - 1))

def advance {K P Q R : Type*} (proxy : (Fin 16 → K) → P)
    (select : ℕ → Q → (ℕ → P) → R) (state : Buffers K P R) (n : ℕ)
    (key : K) (q : Q) : Buffers K P R :=
  let keys := put state.keys n key
  let means := appendMean proxy keys state.means n
  ⟨keys, means, if n % 32 = 0 then select n q means else state.route⟩

/-- A seeded cache can resume at any prefix length, including inside a tile. -/
theorem initialize_sound {K P Q R : Type*} (proxy : (Fin 16 → K) → P)
    (select : ℕ → Q → (ℕ → P) → R) (keys stored : ℕ → K) (query : ℕ → Q) (n : ℕ)
    (ok : completeKeys stored keys n) :
    sound proxy select keys query
      ⟨stored, groupOf proxy stored, eagerRoute proxy select keys query (n - 1)⟩ n := by
  refine ⟨ok, ?_, fun _ => rfl⟩
  intro g hg
  exact complete_group_eq proxy stored keys n g ok hg

theorem advance_sound {K P Q R : Type*} (proxy : (Fin 16 → K) → P)
    (select : ℕ → Q → (ℕ → P) → R) (selectCausal : selectorCausal select)
    (keys : ℕ → K) (query : ℕ → Q) (state : Buffers K P R) (n : ℕ)
    (before : sound proxy select keys query state n) :
    sound proxy select keys query (advance proxy select state n (keys n) (query n)) (n + 1) := by
  have nextKeys := put_grows_complete_keys state.keys keys n before.1
  have nextMeans := append_mean_grows_complete_groups proxy _ keys state.means n nextKeys before.2.1
  refine ⟨nextKeys, nextMeans, ?_⟩
  intro _
  change (if n % 32 = 0 then select n (query n) _ else state.route) =
    eagerRoute proxy select keys query (n + 1 - 1)
  rw [Nat.add_sub_cancel]
  by_cases boundary : n % 32 = 0
  · rw [if_pos boundary, eagerRoute, seed_at_tile_start n boundary]
    apply selectCausal
    intro g hg
    exact nextMeans g (by have cert := eligible_groups_are_ready n g hg; omega)
  · rw [if_neg boundary, before.2.2 (by omega), eagerRoute, eagerRoute, interior_seed_unchanged n boundary]

/-- Any number of sequential cache updates keeps the same prefix invariant. -/
theorem replay_sound {K P Q R : Type*} (proxy : (Fin 16 → K) → P)
    (select : ℕ → Q → (ℕ → P) → R) (selectCausal : selectorCausal select)
    (keys : ℕ → K) (query : ℕ → Q) (initial : ℕ) (state : ℕ → Buffers K P R)
    (start : sound proxy select keys query (state 0) initial)
    (step : ∀ j, state (j + 1) = advance proxy select (state j) (initial + j)
      (keys (initial + j)) (query (initial + j))) :
    ∀ j, sound proxy select keys query (state j) (initial + j) := by
  intro j
  induction j with
  | zero => simpa using start
  | succ j ih =>
      rw [step, ← Nat.add_assoc]
      exact advance_sound proxy select selectCausal keys query (state j) (initial + j) ih

/-- A deterministic causal read has exact equality when applied to a sound state. -/
theorem exact_causal_read {K P Q R O : Type*} (proxy : (Fin 16 → K) → P)
    (select : ℕ → Q → (ℕ → P) → R) (keys : ℕ → K) (query : ℕ → Q)
    (reader : ℕ → Q → R → (ℕ → K) → O)
    (locality : ∀ n q route a b, (∀ i ≤ n, a i = b i) → reader n q route a = reader n q route b)
    (state : Buffers K P R) (n : ℕ) (synced : sound proxy select keys query state (n + 1)) :
    reader n (query n) state.route state.keys =
      reader n (query n) (eagerRoute proxy select keys query n) keys := by
  have same := synced.2.2 (Nat.zero_lt_succ n)
  rw [Nat.add_sub_cancel] at same
  rw [same]
  apply locality
  intro i hi
  exact synced.1 i (by omega)


/-- Initialize the active route using only cached keys in the available prefix. -/
theorem initialize_from_cache {K P Q R : Type*} (proxy : (Fin 16 → K) → P)
    (select : ℕ → Q → (ℕ → P) → R) (selectCausal : selectorCausal select)
    (keys stored : ℕ → K) (query : ℕ → Q) (n : ℕ)
    (ok : completeKeys stored keys n) :
    sound proxy select keys query
      ⟨stored, groupOf proxy stored, eagerRoute proxy select stored query (n - 1)⟩ n := by
  have h := initialize_sound proxy select keys stored query n ok
  refine ⟨h.1, h.2.1, ?_⟩
  intro _
  change eagerRoute proxy select stored query (n - 1) = eagerRoute proxy select keys query (n - 1)
  unfold eagerRoute
  apply selectCausal
  intro g hg
  have ready := eligible_groups_are_ready (seedAt (n - 1)) g hg
  have seedInPrefix : seedAt (n - 1) ≤ n := by unfold seedAt; omega
  exact complete_group_eq proxy stored keys n g ok (ready.trans seedInPrefix)

/-- Every replayed token read agrees with the exact reference after any initial cache alignment. -/
theorem replayed_reads_match {K P Q R O : Type*} (proxy : (Fin 16 → K) → P)
    (select : ℕ → Q → (ℕ → P) → R) (selectCausal : selectorCausal select)
    (keys : ℕ → K) (query : ℕ → Q) (initial : ℕ) (state : ℕ → Buffers K P R)
    (start : sound proxy select keys query (state 0) initial)
    (step : ∀ j, state (j + 1) = advance proxy select (state j) (initial + j)
      (keys (initial + j)) (query (initial + j)))
    (reader : ℕ → Q → R → (ℕ → K) → O)
    (locality : ∀ n q route a b, (∀ i ≤ n, a i = b i) → reader n q route a = reader n q route b) :
    ∀ j, reader (initial + j) (query (initial + j)) (state (j + 1)).route (state (j + 1)).keys =
      reader (initial + j) (query (initial + j)) (eagerRoute proxy select keys query (initial + j)) keys := by
  intro j
  have good := replay_sound proxy select selectCausal keys query initial state start step (j + 1)
  rw [← Nat.add_assoc] at good
  exact exact_causal_read proxy select keys query reader locality (state (j + 1)) (initial + j) good

end KAM.CachedRouting
