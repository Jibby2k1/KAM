import Mathlib.Data.List.Range
import Mathlib.Logic.Function.Basic

namespace KAM.CausalDonorPrefix

variable {H Q K V Token : Type*}

abbrev Tape (S : Type*) := ℕ → S
abbrev KVRow (K V : Type*) := ℕ × K × V

/-- At each row, only its own absolute-position state is normalized and projected. -/
structure Layer (H Q K V : Type*) where
  normalize : ℕ → H → H
  query : ℕ → H → Q
  key : ℕ → H → K
  value : ℕ → H → V
  allow : ℕ → ℕ → Bool
  update : ℕ → H → Q → List (KVRow K V) → H

def embed (embedding : ℕ → Token → H) (tokens : Tape Token) : Tape H :=
  fun i => embedding i (tokens i)

def keyValue (layer : Layer H Q K V) (states : Tape H) (cue : ℕ) : K × V :=
  let here := layer.normalize cue (states cue)
  (layer.key cue here, layer.value cue here)

def visibleKeys (layer : Layer H Q K V) (states : Tape H) (cue : ℕ) : List (KVRow K V) :=
  ((List.range (cue+1)).filter (layer.allow cue)).map
    (fun p => (p, keyValue layer states p))

def advance (layer : Layer H Q K V) (states : Tape H) : Tape H := fun cue =>
  layer.update cue (states cue) (layer.query cue (layer.normalize cue (states cue)))
    (visibleKeys layer states cue)

def runLayers (layers : List (Layer H Q K V)) (states : Tape H) : Tape H :=
  layers.foldl (fun h layer => advance layer h) states

def agreesThrough (cue : ℕ) (a b : Tape H) : Prop := ∀ p ≤ cue, a p = b p

theorem row_local_key_value (layer : Layer H Q K V) (a b : Tape H) (cue : ℕ)
    (same : a cue = b cue) : keyValue layer a cue = keyValue layer b cue := by
  simp only [keyValue, same]

theorem same_visible_prefix_inputs (layer : Layer H Q K V) (a b : Tape H) (cut q : ℕ)
    (hprefix : agreesThrough cut a b) (qbound : q ≤ cut) :
    visibleKeys layer a q = visibleKeys layer b q := by
  unfold visibleKeys
  apply List.map_congr_left
  intro p hp
  have bounded : p ≤ q := Nat.lt_succ_iff.mp (List.mem_range.mp (List.mem_of_mem_filter hp))
  rw [row_local_key_value layer a b p (hprefix p (bounded.trans qbound))]

theorem prefix_preserved_by_layer (layer : Layer H Q K V) (a b : Tape H) (cut : ℕ)
    (hprefix : agreesThrough cut a b) : agreesThrough cut (advance layer a) (advance layer b) := by
  intro q hq
  simp only [advance, hprefix q hq, same_visible_prefix_inputs layer a b cut q hprefix hq]

theorem prefix_preserved_through_depth (layers : List (Layer H Q K V)) (a b : Tape H) (cut : ℕ)
    (hprefix : agreesThrough cut a b) : agreesThrough cut (runLayers layers a) (runLayers layers b) := by
  induction layers generalizing a b with
  | nil => exact hprefix
  | cons layer rest ih =>
    change agreesThrough cut (runLayers rest (advance layer a)) (runLayers rest (advance layer b))
    exact ih _ _ (prefix_preserved_by_layer layer a b cut hprefix)

theorem token_prefix_forces_every_layer_key_value (embedding : ℕ → Token → H) (a b : Tape Token)
    (earlier : List (Layer H Q K V)) (observedLayer : Layer H Q K V) (cue : ℕ)
    (hprefix : agreesThrough cue a b) :
    keyValue observedLayer (runLayers earlier (embed embedding a)) cue =
      keyValue observedLayer (runLayers earlier (embed embedding b)) cue := by
  have embedded : agreesThrough cue (embed embedding a) (embed embedding b) := by
    intro p hp
    exact congrArg (embedding p) (hprefix p hp)
  exact row_local_key_value observedLayer _ _ cue
    (prefix_preserved_through_depth earlier _ _ cue embedded cue le_rfl)

theorem later_single_edit_cannot_change_cue_key_value (embedding : ℕ → Token → H) (tokens : Tape Token)
    (earlier : List (Layer H Q K V)) (observedLayer : Layer H Q K V) (cue edited : ℕ)
    (later : cue < edited) (replacement : Token) :
    keyValue observedLayer (runLayers earlier (embed embedding tokens)) cue =
      keyValue observedLayer (runLayers earlier (embed embedding (Function.update tokens edited replacement))) cue := by
  apply token_prefix_forces_every_layer_key_value
  intro p hp
  rw [Function.update_of_ne (ne_of_lt (hp.trans_lt later))]

theorem cue_token_alone_forces_layer_zero_key_value (embedding : ℕ → Token → H)
    (a b : Tape Token) (first : Layer H Q K V) (cue : ℕ) (cueToken : a cue = b cue) :
    keyValue first (embed embedding a) cue = keyValue first (embed embedding b) cue :=
  row_local_key_value first _ _ cue (congrArg (embedding cue) cueToken)

theorem distinct_key_value_requires_some_prefix_change (embedding : ℕ → Token → H)
    (a b : Tape Token) (earlier : List (Layer H Q K V)) (observedLayer : Layer H Q K V) (cue : ℕ)
    (observedDifferent :
      keyValue observedLayer (runLayers earlier (embed embedding a)) cue ≠
        keyValue observedLayer (runLayers earlier (embed embedding b)) cue) :
    ∃ p ≤ cue, a p ≠ b p := by
  by_contra no
  have hprefix : agreesThrough cue a b := by
    intro p hp
    by_contra difference
    exact no ⟨p,hp,difference⟩
  exact observedDifferent (token_prefix_forces_every_layer_key_value embedding a b earlier observedLayer cue hprefix)

theorem distinct_layer_zero_key_value_requires_cue_token_change (embedding : ℕ → Token → H)
    (a b : Tape Token) (first : Layer H Q K V) (cue : ℕ)
    (observedDifferent : keyValue first (embed embedding a) cue ≠ keyValue first (embed embedding b) cue) :
    a cue ≠ b cue := fun h => observedDifferent (cue_token_alone_forces_layer_zero_key_value embedding a b first cue h)

end KAM.CausalDonorPrefix
