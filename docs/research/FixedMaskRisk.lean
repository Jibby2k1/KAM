import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Analysis.Normed.Field.Basic
import Mathlib.Data.Finset.Card
import Mathlib.Tactic.Linarith

/-!
### Expected accuracy of a fixed read with an uncertain second address

The two possible payloads are equally likely at each address. If an address
is masked out, the two resulting observations agree, even when the pointer
itself is visible. The address distribution may be nonuniform.
-/

namespace KAM.FixedMaskRisk

open scoped BigOperators

def correctCount (onFalse onTrue : Bool) : ℕ :=
  (if onFalse = false then 1 else 0) + (if onTrue = true then 1 else 0)

theorem correctCount_at_most_two (a b : Bool) : correctCount a b ≤ 2 := by
  cases a <;> cases b <;> decide

theorem identical_read_exactly_one (a : Bool) : correctCount a a = 1 := by
  cases a <;> decide

noncomputable def accuracy {I State : Type*} (addresses : Finset I) (p : I → ℝ)
    (observe : I → Bool → State) (decode : State → Bool) : ℝ :=
  ∑ i ∈ addresses, p i * (correctCount (decode (observe i false)) (decode (observe i true)) : ℝ) / 2

noncomputable def visibleMass {I : Type*} [DecidableEq I]
    (addresses mask : Finset I) (p : I → ℝ) : ℝ :=
  ∑ i ∈ addresses, if i ∈ mask then p i else 0

theorem fixed_mask_accuracy_upper {I State : Type*} [DecidableEq I]
    (addresses mask : Finset I) (p : I → ℝ) (positive : ∀ i ∈ addresses, 0 ≤ p i)
    (norm : (∑ i ∈ addresses, p i) = 1) (observe : I → Bool → State) (decode : State → Bool)
    (hidden : ∀ i ∈ addresses, i ∉ mask → observe i false = observe i true) :
    accuracy addresses p observe decode ≤ (1 + visibleMass addresses mask p) / 2 := by
  unfold accuracy visibleMass
  have h : (∑ i ∈ addresses, p i * (correctCount (decode (observe i false)) (decode (observe i true)) : ℝ) / 2)
      ≤ ∑ i ∈ addresses, (p i + if i ∈ mask then p i else 0) / 2 := by
    apply Finset.sum_le_sum
    intro i hi
    by_cases read : i ∈ mask
    · rw [if_pos read]
      have cnt : (correctCount (decode (observe i false)) (decode (observe i true)) : ℝ) ≤ 2 := by
        exact_mod_cast correctCount_at_most_two (decode (observe i false)) (decode (observe i true))
      linarith [mul_le_mul_of_nonneg_left cnt (positive i hi)]
    · simp [read, hidden i hi read, identical_read_exactly_one]
  simpa only [div_eq_mul_inv, ← Finset.sum_mul, Finset.sum_add_distrib, norm] using h

def reveal {I : Type*} [DecidableEq I] (mask : Finset I) (i : I) (bit : Bool) : Option Bool :=
  if i ∈ mask then some bit else none

theorem reveal_independent_outside {I : Type*} [DecidableEq I] (mask : Finset I) {i : I} (h : i ∉ mask) :
    reveal mask i false = reveal mask i true := by
  simp [reveal, h]

theorem fixed_mask_accuracy_attainable {I : Type*} [DecidableEq I]
    (addresses mask : Finset I) (p : I → ℝ) (norm : (∑ i ∈ addresses, p i) = 1) :
    accuracy addresses p (reveal mask) (fun o => o.getD false) = (1 + visibleMass addresses mask p) / 2 := by
  unfold accuracy visibleMass
  calc
    _ = ∑ i ∈ addresses, (p i + if i ∈ mask then p i else 0) / 2 := by
      apply Finset.sum_congr rfl
      intro i _
      by_cases h : i ∈ mask
      · simp [reveal, h, correctCount]
      · simp [reveal, h, correctCount]
    _ = _ := by simp only [div_eq_mul_inv, ← Finset.sum_mul, Finset.sum_add_distrib, norm]

theorem uniform_visible_mass {I : Type*} [DecidableEq I] (addresses mask : Finset I) :
    visibleMass addresses mask (fun _ => 1 / (addresses.card : ℝ)) =
      (addresses.filter (· ∈ mask)).card / (addresses.card : ℝ) := by
  unfold visibleMass
  rw [← Finset.sum_filter]
  simp [nsmul_eq_mul, div_eq_mul_inv]

theorem uniform_fixed_mask_accuracy_upper {I State : Type*} [DecidableEq I]
    (addresses mask : Finset I) (nonempty : addresses.Nonempty)
    (observe : I → Bool → State) (decode : State → Bool)
    (hidden : ∀ i ∈ addresses, i ∉ mask → observe i false = observe i true) :
    accuracy addresses (fun _ => 1 / (addresses.card : ℝ)) observe decode ≤
      (1 + (addresses.filter (· ∈ mask)).card / (addresses.card : ℝ)) / 2 := by
  have card_pos : 0 < (addresses.card : ℝ) := by exact_mod_cast nonempty.card_pos
  have norm : (∑ _i ∈ addresses, 1 / (addresses.card : ℝ)) = 1 := by
    simp [nsmul_eq_mul, div_eq_mul_inv, card_pos.ne']
  rw [← uniform_visible_mass]
  exact fixed_mask_accuracy_upper addresses mask _ (fun _ _ => (one_div_pos.mpr card_pos).le) norm observe decode hidden

/-- Averaging independently chosen masks cannot exceed a common deterministic ceiling. -/
theorem independent_mixture_cannot_exceed_ceiling {M : Type*} (masks : Finset M)
    (prob score : M → ℝ) (bound : ℝ) (positive : ∀ m ∈ masks, 0 ≤ prob m)
    (normalized : (∑ m ∈ masks, prob m) = 1) (perMask : ∀ m ∈ masks, score m ≤ bound) :
    (∑ m ∈ masks, prob m * score m) ≤ bound := by
  calc
    _ ≤ ∑ m ∈ masks, prob m * bound :=
      Finset.sum_le_sum (fun m hm => mul_le_mul_of_nonneg_left (perMask m hm) (positive m hm))
    _ = _ := by rw [← Finset.sum_mul, normalized, one_mul]

theorem uniform_fixed_budget_accuracy_upper {I State : Type*} [DecidableEq I]
    (addresses mask : Finset I) (nonempty : addresses.Nonempty) (budget : ℕ)
    (size : mask.card ≤ budget) (observe : I → Bool → State) (decode : State → Bool)
    (hidden : ∀ i ∈ addresses, i ∉ mask → observe i false = observe i true) :
    accuracy addresses (fun _ => 1 / (addresses.card : ℝ)) observe decode ≤
      (1 + budget / (addresses.card : ℝ)) / 2 := by
  have count : (addresses.filter (· ∈ mask)).card ≤ budget :=
    (Finset.card_le_card (fun _ h => (Finset.mem_filter.mp h).2)).trans size
  have card_pos : 0 < (addresses.card : ℝ) := by exact_mod_cast nonempty.card_pos
  have ratio := div_le_div_of_nonneg_right (by exact_mod_cast count :
    ((addresses.filter (· ∈ mask)).card : ℝ) ≤ (budget : ℝ)) card_pos.le
  exact (uniform_fixed_mask_accuracy_upper addresses mask nonempty observe decode hidden).trans (by linarith)

/-- A second read given the returned pointer can fetch its payload directly. -/
theorem sequential_read_recovers_payload {I : Type*} [DecidableEq I] (next : I) (bit : Bool) :
    (fun i => if i = next then bit else false) next = bit := by
  simp

section UniformPayload

variable {Address Payload State : Type*} [DecidableEq Address] [DecidableEq Payload]

/-- Correct replies among equally likely possible payloads at a single address. -/
def payloadCount (labels : Finset Payload) (predict : Payload → Payload) : ℕ :=
  (labels.filter fun y => predict y = y).card

/-- If the observation is constant across all payloads, at most one label can be correct. -/
theorem constant_payload_correct_at_most_one (labels : Finset Payload) (guess : Payload) :
    payloadCount labels (fun _ => guess) ≤ 1 := by
  unfold payloadCount
  calc
    _ ≤ ({guess} : Finset Payload).card := by
      apply Finset.card_le_card
      intro y hy
      simpa [eq_comm] using (Finset.mem_filter.mp hy).2
    _ = 1 := Finset.card_singleton guess

/-- A guess from the set of possible payloads attains one correct answer. -/
theorem constant_payload_correct_one_of_mem (labels : Finset Payload) (guess : Payload)
    (allowed : guess ∈ labels) : payloadCount labels (fun _ => guess) = 1 := by
  unfold payloadCount
  have rest : labels.filter (fun y => guess = y) = {guess} := by
    ext y
    simp only [Finset.mem_filter, Finset.mem_singleton]
    constructor
    · exact fun h => h.2.symm
    · rintro rfl
      exact ⟨allowed, rfl⟩
  rw [rest, Finset.card_singleton]

noncomputable def uniformPayloadAccuracy (addresses : Finset Address) (p : Address → ℝ)
    (labels : Finset Payload) (observe : Address → Payload → State) (decode : State → Payload) : ℝ :=
  ∑ i ∈ addresses, p i * (payloadCount labels (fun y => decode (observe i y)) : ℝ) / labels.card

theorem mixture_with_uniform_guess (addresses mask : Finset Address) (p : Address → ℝ)
    (norm : (∑ i ∈ addresses, p i) = 1) (n : ℝ) :
    (∑ i ∈ addresses, p i * (if i ∈ mask then 1 else n⁻¹)) =
      visibleMass addresses mask p + (1 - visibleMass addresses mask p) / n := by
  have combine : ∀ i, p i * (if i ∈ mask then 1 else n⁻¹) =
      p i * n⁻¹ + (if i ∈ mask then p i else 0) * (1-n⁻¹) := by
    intro i
    by_cases kept : i ∈ mask
    · simp only [if_pos kept, mul_one]
      ring
    · simp [kept]
  simp_rw [combine, Finset.sum_add_distrib, ← Finset.sum_mul, norm, one_mul]
  unfold visibleMass
  ring

/-- A fixed mask allows perfect reads at retained addresses and only chance guessing at a miss. -/
theorem fixed_mask_uniform_payload_upper (addresses mask : Finset Address) (p : Address → ℝ)
    (positive : ∀ i ∈ addresses, 0 ≤ p i) (norm : (∑ i ∈ addresses, p i) = 1)
    (labels : Finset Payload) (known : labels.Nonempty) (observe : Address → Payload → State)
    (decode : State → Payload) (common : Address → State)
    (hidden : ∀ i ∈ addresses, i ∉ mask → ∀ y ∈ labels, observe i y = common i) :
    uniformPayloadAccuracy addresses p labels observe decode ≤
      visibleMass addresses mask p + (1 - visibleMass addresses mask p) / labels.card := by
  rw [← mixture_with_uniform_guess addresses mask p norm]
  have nPos : 0 < (labels.card : ℝ) := by exact_mod_cast known.card_pos
  unfold uniformPayloadAccuracy
  apply Finset.sum_le_sum
  intro i hi
  rw [mul_div_assoc]
  apply mul_le_mul_of_nonneg_left _ (positive i hi)
  by_cases kept : i ∈ mask
  · rw [if_pos kept, div_le_iff₀ nPos, one_mul]
    exact_mod_cast Finset.card_filter_le labels (fun y => decode (observe i y) = y)
  · rw [if_neg kept, ← one_div]
    apply div_le_div_of_nonneg_right _ nPos.le
    have eq : payloadCount labels (fun y => decode (observe i y)) =
        payloadCount labels (fun _ => decode (common i)) := by
      unfold payloadCount
      congr 1
      apply Finset.filter_congr
      intro y hy
      change (decode (observe i y) = y) ↔ (decode (common i) = y)
      rw [hidden i hi kept y hy]
    rw [eq]
    exact_mod_cast constant_payload_correct_at_most_one labels (decode (common i))

/-- Revealing the payload exactly on hits and guessing a valid default on misses reaches the bound. -/
theorem fixed_mask_uniform_payload_attains (addresses mask : Finset Address) (p : Address → ℝ)
    (norm : (∑ i ∈ addresses, p i) = 1) (labels : Finset Payload) (guess : Payload) (allowed : guess ∈ labels) :
    uniformPayloadAccuracy addresses p labels
      (fun i y => if i ∈ mask then some y else none) (fun obs => obs.getD guess) =
      visibleMass addresses mask p + (1 - visibleMass addresses mask p) / labels.card := by
  rw [← mixture_with_uniform_guess addresses mask p norm]
  unfold uniformPayloadAccuracy
  apply Finset.sum_congr rfl
  intro i _
  have nPos : 0 < (labels.card : ℝ) := by exact_mod_cast (Finset.card_pos.mpr ⟨guess, allowed⟩)
  by_cases kept : i ∈ mask
  · simp [kept, payloadCount, nPos.ne']
  · simp [kept, constant_payload_correct_one_of_mem labels guess allowed, div_eq_mul_inv]

end UniformPayload

end KAM.FixedMaskRisk
