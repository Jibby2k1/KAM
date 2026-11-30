import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Data.Finset.Card
import Mathlib.Tactic.Linarith

/-!
### Prefix dependence for protected block routing

Every eligible proxy reads a complete older block. An unchanged token prefix therefore
fixes the ranking inputs for that query tile. This result concerns the exact reference
and requires a deterministic ranker with fixed tie-breaking on the eligible candidates.
-/

namespace KAM.PrefixRouting

def AgreesThrough {A : Type*} (q : ℕ) (left right : ℕ → A) : Prop :=
  ∀ t ≤ q, left t = right t

def PrefixCausal {A B : Type*} (f : (ℕ → A) → ℕ → B) : Prop :=
  ∀ ⦃q left right⦄, AgreesThrough q left right → AgreesThrough q (f left) (f right)

/-- A 32-token query tile never straddles the implementation's 64-token blocks. -/
theorem tile_stays_in_block (q : ℕ) : (q / 32 * 32) / 64 = q / 64 := by omega

theorem tile_starts_in_prefix (q : ℕ) : q / 32 * 32 ≤ q := by omega

/-- A proxy in an eligible block depends only on keys before the tile starts. -/
theorem eligible_group_reads_only_prefix {q block group offset : ℕ}
    (older : block < (q / 32 * 32) / 64 - 1) (hgroup : group < 4) (hoffset : offset < 16) :
    block * 64 + group * 16 + offset < q / 32 * 32 := by omega

/-- Eligible proxy groups never use an end-of-sequence partial mean. -/
theorem eligible_group_is_complete {q tokens block group offset : ℕ}
    (valid : q < tokens) (older : block < (q / 32 * 32) / 64 - 1)
    (hgroup : group < 4) (hoffset : offset < 16) :
    block * 64 + group * 16 + offset < tokens := by
  exact ((eligible_group_reads_only_prefix older hgroup hoffset).trans_le (tile_starts_in_prefix q)).trans valid

/-- Identical prefix keys give identical work for every eligible proxy group. -/
theorem eligible_proxy_eq {K P : Type*} (proxy : (Fin 16 → K) → P)
    {q block group : ℕ} {left right : ℕ → K} (same : AgreesThrough q left right)
    (older : block < (q / 32 * 32) / 64 - 1) (hgroup : group < 4) :
    proxy (fun i => left (block * 64 + group * 16 + i.val)) =
      proxy (fun i => right (block * 64 + group * 16 + i.val)) := by
  apply congrArg proxy
  funext i
  exact same _ ((eligible_group_reads_only_prefix older hgroup i.isLt).le.trans (tile_starts_in_prefix q))

def Eligible (q : ℕ) := {b : ℕ // b < (q / 32 * 32) / 64 - 1}

/-- The fixed query-tile input and all eligible older block scores agree under suffix edits. -/
theorem eligible_scores_eq {Q K P S : Type*} (proxy : (Fin 16 → K) → P)
    (score : Q → (Fin 4 → P) → S) (q : ℕ)
    {lq rq : ℕ → Q} {lk rk : ℕ → K} (sq : AgreesThrough q lq rq) (sk : AgreesThrough q lk rk) :
    (fun b : Eligible q => score (lq (q / 32 * 32))
      (fun g => proxy (fun i => lk (b.val * 64 + g.val * 16 + i.val)))) =
    (fun b : Eligible q => score (rq (q / 32 * 32))
      (fun g => proxy (fun i => rk (b.val * 64 + g.val * 16 + i.val)))) := by
  funext b
  rw [sq _ (tile_starts_in_prefix q)]
  apply congrArg (score _)
  funext g
  exact eligible_proxy_eq proxy sk b.property g.isLt

/-- Any deterministic ranking of these scores has the same route after a suffix edit. -/
theorem protected_route_eq {Q K P S R : Type*} (proxy : (Fin 16 → K) → P)
    (score : Q → (Fin 4 → P) → S) (q : ℕ) (route : (Eligible q → S) → R)
    {lq rq : ℕ → Q} {lk rk : ℕ → K} (sq : AgreesThrough q lq rq) (sk : AgreesThrough q lk rk) :
    route (fun b => score (lq (q / 32 * 32))
      (fun g => proxy (fun i => lk (b.val * 64 + g.val * 16 + i.val)))) =
    route (fun b => score (rq (q / 32 * 32))
      (fun g => proxy (fun i => rk (b.val * 64 + g.val * 16 + i.val)))) :=
  congrArg route (eligible_scores_eq proxy score q sq sk)

theorem interior_tile_start_strictly_earlier {q : ℕ} (interior : q % 32 ≠ 0) :
    q / 32 * 32 < q := by omega

/-- Editing an interior row's query and key cannot change its own shortlist. -/
theorem protected_route_eq_after_interior_row_edit {Q K P S R : Type*} (proxy : (Fin 16 → K) → P)
    (score : Q → (Fin 4 → P) → S) (q : ℕ) (route : (Eligible q → S) → R)
    {lq rq : ℕ → Q} {lk rk : ℕ → K} (interior : q % 32 ≠ 0)
    (sq : ∀ t < q, lq t = rq t) (sk : ∀ t < q, lk t = rk t) :
    route (fun b => score (lq (q / 32 * 32))
      (fun g => proxy (fun i => lk (b.val * 64 + g.val * 16 + i.val)))) =
    route (fun b => score (rq (q / 32 * 32))
      (fun g => proxy (fun i => rk (b.val * 64 + g.val * 16 + i.val)))) := by
  apply congrArg route
  funext b
  have earlier := interior_tile_start_strictly_earlier interior
  rw [sq _ earlier]
  apply congrArg (score _)
  funext g
  apply congrArg proxy
  funext i
  exact sk _ ((eligible_group_reads_only_prefix b.property g.isLt i.isLt).trans earlier)

/-- The two 32-token compute tiles in a block address that block's shared route. -/
theorem shared_route_row (q : ℕ) : (q / 32) / 2 = q / 64 := by omega

theorem shared_seed_is_first_tile (q : ℕ) :
    (q / 64 * 64) / 32 * 32 = q / 64 * 64 := by omega

theorem shared_seed_in_prefix (q : ℕ) : q / 64 * 64 ≤ q := by omega

/-- Sharing the first tile's route requires no key beyond that tile's seed. -/
theorem shared_proxies_before_seed {q block group offset : ℕ}
    (older : block < q / 64 - 1) (hgroup : group < 4) (hoffset : offset < 16) :
    block * 64 + group * 16 + offset < q / 64 * 64 := by omega

/-- For every row in the block, preserving the prefix through the shared seed
preserves every score used by its deterministic route selection. -/
theorem shared_route_eq {Q K P S R : Type*} (proxy : (Fin 16 → K) → P)
    (score : Q → (Fin 4 → P) → S) (q : ℕ) (route : (Eligible (q / 64 * 64) → S) → R)
    {lq rq : ℕ → Q} {lk rk : ℕ → K}
    (sq : AgreesThrough (q / 64 * 64) lq rq) (sk : AgreesThrough (q / 64 * 64) lk rk) :
    route (fun b => score (lq (q / 64 * 64))
      (fun g => proxy (fun i => lk (b.val * 64 + g.val * 16 + i.val)))) =
    route (fun b => score (rq (q / 64 * 64))
      (fun g => proxy (fun i => rk (b.val * 64 + g.val * 16 + i.val)))) := by
  apply congrArg route
  funext b
  rw [sq _ le_rfl]
  apply congrArg (score _)
  funext g
  apply congrArg proxy
  funext i
  have older : b.val < q / 64 - 1 := calc
    b.val < ((q / 64 * 64) / 32 * 32) / 64 - 1 := b.property
    _ = q / 64 - 1 := by omega
  exact sk _ (shared_proxies_before_seed older g.isLt i.isLt).le

/-- A masked read with unchanged inputs at the selected positions has identical output. -/
theorem masked_read_eq {V R : Type*} {q : ℕ} (selected : Finset ℕ)
    (valid : ∀ t ∈ selected, t ≤ q) (read : (↑selected → V) → R) {l r : ℕ → V}
    (same : AgreesThrough q l r) : read (fun t => l t.val) = read (fun t => r t.val) := by
  apply congrArg read
  funext t
  exact same _ (valid _ t.property)

/-- A prefix-dependent router followed by a prefix-masked read is itself causal. -/
theorem routed_read_causal {A B : Type*} (route : (ℕ → A) → ℕ → Finset ℕ)
    (routerCausal : PrefixCausal route)
    (valid : ∀ x q t, t ∈ route x q → t ≤ q)
    (read : ∀ _q (selected : Finset ℕ), (↑selected → A) → B) :
    PrefixCausal (fun x q => read q (route x q) (fun t => x t.val)) := by
  intro q l r h t ht
  have prefixAtT : AgreesThrough t l r := fun i hi => h i (hi.trans ht)
  have eqRoute := routerCausal h t ht
  calc
    read t (route l t) (fun i => l i.val) = read t (route l t) (fun i => r i.val) :=
      masked_read_eq (route l t) (valid l t) (read t (route l t)) prefixAtT
    _ = read t (route r t) (fun i => r i.val) :=
      congrArg (fun selected => read t selected (fun i => r i.val)) eqRoute

/-- Causality composes across tokenwise and masked sequence transformations. -/
theorem causal_comp {A B C : Type*} {f : (ℕ → A) → ℕ → B}
    {g : (ℕ → B) → ℕ → C} (hf : PrefixCausal f) (hg : PrefixCausal g) :
    PrefixCausal (g ∘ f) := by
  intro q l r h
  exact hg (hf h)

def runLayers {A : Type*} (layers : List ((ℕ → A) → ℕ → A)) (x : ℕ → A) : ℕ → A :=
  layers.foldl (fun state layer => layer state) x

/-- If each layer preserves equal prefixes, any finite stack preserves equal prefixes. -/
theorem causal_layers {A : Type*} (layers : List ((ℕ → A) → ℕ → A))
    (causal : ∀ layer ∈ layers, PrefixCausal layer) : PrefixCausal (runLayers layers) := by
  induction layers with
  | nil =>
      intro _ _ _ h
      exact h
  | cons f fs ih =>
      have h₁ : PrefixCausal f := causal f (by simp)
      have h₂ : PrefixCausal (runLayers fs) := ih (fun l hl => causal l (by simp [hl]))
      exact causal_comp h₁ h₂

section GreedyReplay

/-- Overwrite the first token outside an already available prefix. -/
def writeNext {A : Type*} (q : ℕ) (token : A) (buffer : ℕ → A) : ℕ → A :=
  fun t => if t = q + 1 then token else buffer t

/-- Matching writes extend prefix agreement by exactly the next index. -/
theorem equal_next_write {A : Type*} {q : ℕ} {left right : ℕ → A}
    (same : AgreesThrough q left right) (token : A) :
    AgreesThrough (q + 1) (writeNext q token left) (writeNext q token right) := by
  intro t ht
  by_cases atNext : t = q + 1
  · simp [writeNext, atNext]
  · simp [writeNext, atNext, same t (by omega)]

/-- Fixed-budget deterministic decoding that fills the envelope one token at a time. -/
def greedyReplay {A B : Type*} (reader : (ℕ → A) → ℕ → B) (pick : B → A) :
    ℕ → ℕ → (ℕ → A) → (ℕ → A)
  | 0, _, buffer => buffer
  | n + 1, q, buffer =>
    greedyReplay reader pick n (q + 1) (writeNext q (pick (reader buffer q)) buffer)

/-- Every generated token is independent of the initially unused suffix. -/
theorem greedy_replay_prefix_independent {A B : Type*} {reader : (ℕ → A) → ℕ → B}
    (causal : PrefixCausal reader) (pick : B → A) (steps q : ℕ)
    {left right : ℕ → A} (same : AgreesThrough q left right) :
    AgreesThrough (q + steps) (greedyReplay reader pick steps q left) (greedyReplay reader pick steps q right) := by
  induction steps generalizing q left right with
  | zero => simpa [greedyReplay] using same
  | succ n ih =>
    have readEqual := causal same q le_rfl
    have nextPrefix := equal_next_write same (pick (reader left q))
    have updated := ih (q + 1) nextPrefix
    rw [show q + (n + 1) = q + 1 + n by omega]
    simpa only [greedyReplay, ← readEqual] using updated

/-- An EOS predicate cannot disagree at any generated index in the used envelope. -/
theorem greedy_replay_eos_agrees {A B : Type*} {reader : (ℕ → A) → ℕ → B}
    (causal : PrefixCausal reader) (pick : B → A) (steps q t : ℕ) {left right : ℕ → A}
    (same : AgreesThrough q left right) (generated : t ≤ q + steps) (eos : A → Prop) :
    eos (greedyReplay reader pick steps q left t) ↔ eos (greedyReplay reader pick steps q right t) := by
  rw [greedy_replay_prefix_independent causal pick steps q same t generated]

/-- Every accepted next token in a fixed proposal also occurs in ordinary replay
when the verifier depends only on the prefix ending before that token. -/
theorem verified_proposal_agrees_with_greedy_replay {A B : Type*} {reader : (ℕ → A) → ℕ → B}
    (causal : PrefixCausal reader) (pick : B → A) (steps q : ℕ)
    {initial proposal : ℕ → A} (same : AgreesThrough q initial proposal)
    (verified : ∀ t, q ≤ t → t < q + steps → pick (reader proposal t) = proposal (t + 1)) :
    AgreesThrough (q + steps) (greedyReplay reader pick steps q initial) proposal := by
  induction steps generalizing q initial with
  | zero => simpa [greedyReplay] using same
  | succ n ih =>
    have head : pick (reader initial q) = proposal (q + 1) := by
      rw [causal same q le_rfl]
      exact verified q le_rfl (by omega)
    have next : AgreesThrough (q + 1) (writeNext q (pick (reader initial q)) initial) proposal := by
      intro t ht
      by_cases atNext : t = q + 1
      · simp [writeNext, atNext, head]
      · simp [writeNext, atNext, same t (by omega)]
    have replay := ih (q + 1) next (fun t lower upper => verified t (by omega) (by omega))
    rw [show q + (n + 1) = q + 1 + n by omega]
    exact replay

/-- If verification stops before a candidate token, the verifier's corrected
next token depends only on the already verified prefix. -/
theorem verified_prefix_corrects_next {A B : Type*} {reader : (ℕ → A) → ℕ → B}
    (causal : PrefixCausal reader) (pick : B → A) (steps q : ℕ)
    {initial proposal : ℕ → A} (same : AgreesThrough q initial proposal)
    (verified : ∀ t, q ≤ t → t < q + steps → pick (reader proposal t) = proposal (t + 1)) :
    pick (reader (greedyReplay reader pick steps q initial) (q + steps)) = pick (reader proposal (q + steps)) := by
  rw [causal (verified_proposal_agrees_with_greedy_replay causal pick steps q same verified) _ le_rfl]

/-- Correcting the first unverified token establishes the prefix needed for
another independent proposal, even if the cached continuation itself is approximate. -/
theorem corrected_verified_prefix_agrees {A B : Type*} {reader : (ℕ → A) → ℕ → B}
    (causal : PrefixCausal reader) (pick : B → A) (steps q : ℕ)
    {initial proposal : ℕ → A} (same : AgreesThrough q initial proposal)
    (verified : ∀ t, q ≤ t → t < q + steps → pick (reader proposal t) = proposal (t + 1)) :
    let target := greedyReplay reader pick steps q initial
    AgreesThrough (q + steps + 1)
      (writeNext (q + steps) (pick (reader target (q + steps))) target)
      (writeNext (q + steps) (pick (reader proposal (q + steps))) proposal) := by
  dsimp only
  rw [verified_prefix_corrects_next causal pick steps q same verified]
  exact equal_next_write
    (verified_proposal_agrees_with_greedy_replay causal pick steps q same verified) _

end GreedyReplay

end KAM.PrefixRouting
