import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-! A fixed token partition, crossed prediction components, and measured log gains.
A positive gain is a decrease in negative log likelihood. -/
namespace SupportSplit
noncomputable section
open Finset

/-- At one recorded target, only the conditional on the observed side is needed. -/
structure Forecast where
  mass : ℝ
  inside : ℝ
  outside : ℝ

def event (h : Bool) (p : Forecast) : ℝ := if h then p.mass else 1-p.mass
def within (h : Bool) (p : Forecast) : ℝ := if h then p.inside else p.outside
def prob (h : Bool) (p : Forecast) : ℝ := event h p * within h p
def valid (h : Bool) (p : Forecast) : Prop := 0 < event h p ∧ 0 < within h p
def gain (h : Bool) (p q : Forecast) : ℝ := Real.log (prob h q) - Real.log (prob h p)
def binary (h : Bool) (p q : Forecast) : ℝ := Real.log (event h q) - Real.log (event h p)
def inside (p q : Forecast) : ℝ := Real.log q.inside - Real.log p.inside
def outside (p q : Forecast) : ℝ := Real.log q.outside - Real.log p.outside

def cross (m a b : Bool) (p q : Forecast) : Forecast :=
  ⟨if m then q.mass else p.mass, if a then q.inside else p.inside,
   if b then q.outside else p.outside⟩

/-- Covers the empty-support case whenever the observed token is outside.
Neither log of an absent event nor positivity of its conditional is required. -/
theorem pointwise (h : Bool) (p q : Forecast) (hp : valid h p) (hq : valid h q) :
    gain h p q = binary h p q + (if h then inside p q else 0)
      + (if h then 0 else outside p q) := by
  unfold gain prob binary
  rw [Real.log_mul hq.1.ne' hq.2.ne', Real.log_mul hp.1.ne' hp.2.ne']
  cases h <;> simp [within, inside, outside] <;> ring

/-- All eight independently chosen recombinations have additive gains. -/
theorem crossed (m a b h : Bool) (p q : Forecast) (hp : valid h p) (hq : valid h q) :
    gain h p (cross m a b p q) = (if m then binary h p q else 0) +
      (if a && h then inside p q else 0) + (if b && !h then outside p q else 0) := by
  have hc : valid h (cross m a b p q) := by
    cases h <;> cases m <;> cases a <;> cases b <;>
      simp [valid, event, within, cross] at hp hq ⊢ <;> exact ⟨by tauto, by tauto⟩
  rw [pointwise _ _ _ hp hc]
  cases h <;> cases m <;> cases a <;> cases b <;>
    simp [cross, binary, event, inside, outside]

/-- The stock reference is divided by its own normalizer Z first.
Log gain against raw stock includes the correction minus log Z. -/
theorem raw_reference {stock Z : ℝ} (hs : 0 < stock) (hz : 0 < Z) (learned : ℝ) :
    Real.log learned - Real.log stock =
      (Real.log learned - Real.log (stock/Z)) + (-Real.log Z) := by
  rw [Real.log_div hs.ne' hz.ne']
  ring

variable {ι : Type*} [Fintype ι]

def total (w : ι → ℝ) := ∑ i, w i
def weighted (w f : ι → ℝ) := ∑ i, w i * f i
def hits (w : ι → ℝ) (h : ι → Bool) := fun i => if h i then w i else 0
def misses (w : ι → ℝ) (h : ι → Bool) := fun i => if h i then 0 else w i
def average (w f : ι → ℝ) := weighted w f / total w

/-- An empty group contributes zero. No conditional law has to be fitted there. -/
theorem weighted_average (w f : ι → ℝ) (hw : ∀ i, 0 ≤ w i) :
    weighted w f = total w * average w f := by
  unfold average
  by_cases ht : total w = 0
  · have z : ∀ i ∈ univ, w i = 0 :=
      (sum_eq_zero_iff_of_nonneg (fun i _ => hw i)).mp ht
    rw [ht, zero_mul]
    exact sum_eq_zero (fun i hi => by rw [z i hi, zero_mul])
  · rw [mul_div_cancel₀ _ ht]

/-- Frequencies come from the observed labels. Each forecast and each
support may vary by context, provided both forecasts share the partition. -/
theorem observed_split (w : ι → ℝ) (h : ι → Bool) (p q : ι → Forecast)
    (hw : ∀ i, 0 ≤ w i) (hn : total w = 1)
    (hp : ∀ i, valid (h i) (p i)) (hq : ∀ i, valid (h i) (q i)) :
    weighted w (fun i => gain (h i) (p i) (q i)) =
      weighted w (fun i => binary (h i) (p i) (q i)) +
      total (hits w h) * average (hits w h) (fun i => inside (p i) (q i)) +
      (1-total (hits w h)) * average (misses w h) (fun i => outside (p i) (q i)) := by
  have hh : ∀ i, 0 ≤ hits w h i := by
    intro i
    unfold hits
    split <;> simp [hw i]
  have hm : ∀ i, 0 ≤ misses w h i := by
    intro i
    unfold misses
    split <;> simp [hw i]
  have complement : 1 - total (hits w h) = total (misses w h) := by
    rw [sub_eq_iff_eq_add, ← hn]
    unfold total
    rw [← sum_add_distrib]
    apply sum_congr rfl
    intro i _
    cases e : h i <;> simp [hits, misses, e]
  rw [complement, ← weighted_average _ _ hh, ← weighted_average _ _ hm]
  unfold weighted
  rw [← sum_add_distrib, ← sum_add_distrib]
  apply sum_congr rfl
  intro i _
  dsimp only
  rw [pointwise _ _ _ (hp i) (hq i)]
  cases e : h i <;> simp [hits, misses, e, mul_add]

/-- Finite relative entropy on a strictly positive common support. -/
def kl (p q : ι → ℝ) : ℝ := ∑ i, p i * (Real.log (p i) - Real.log (q i))

/-- For normalized laws the expected gain is the reduction of KL from
the same truth. The cancellation identity itself uses only algebra. -/
theorem expected_gain (truth p q : ι → ℝ) :
    weighted truth (fun i => Real.log (q i) - Real.log (p i)) =
      kl truth p - kl truth q := by
  unfold weighted kl
  rw [← sum_sub_distrib]
  apply sum_congr rfl
  intro i _
  dsimp only
  ring

/-- One side of the relative entropy chain rule. The two conditional
laws are normalized when interpreting the expression as a KL term. -/
theorem side_kl (t p : ι → ℝ) (T P : ℝ) (ht : ∀ i, 0 < t i)
    (hp : ∀ i, 0 < p i) (hn : total t = 1) (hT : 0 < T) (hP : 0 < P) :
    kl (fun i => T * t i) (fun i => P * p i) =
      T * (Real.log T - Real.log P) + T * kl t p := by
  calc
    _ = ∑ i, (T * (Real.log T - Real.log P) * t i +
        T * (t i * (Real.log (t i) - Real.log (p i)))) := by
      apply sum_congr rfl
      intro i _
      rw [Real.log_mul hT.ne' (ht i).ne', Real.log_mul hP.ne' (hp i).ne']
      ring
    _ = _ := by
      unfold total at hn
      rw [sum_add_distrib, ← mul_sum, ← mul_sum, hn, mul_one]
      rfl

variable {κ : Type*} [Fintype κ]

/-- Normalized conditionals may come from different predictors.
Their recombination on the two disjoint sides still sums to one. -/
theorem normalized_mixture (m : ℝ) (a : ι → ℝ) (b : κ → ℝ)
    (ha : total a = 1) (hb : total b = 1) :
    total (fun i => m * a i) + total (fun j => (1-m) * b j) = 1 := by
  unfold total at *
  rw [← mul_sum, ← mul_sum, ha, hb]
  ring

/-- Add both disjoint sides. In a probability model p and q are each
normalized within their own side. The two weights are the truth masses. -/
theorem kl_split (a p : ι → ℝ) (b q : κ → ℝ) (T P : ℝ)
    (ha : ∀ i, 0 < a i) (hb : ∀ j, 0 < b j)
    (hp : ∀ i, 0 < p i) (hq : ∀ j, 0 < q j) (na : total a = 1) (nb : total b = 1)
    (ht : 0 < T) (hp' : 0 < P) (ht' : T < 1) (hp'' : P < 1) :
    kl (fun i => T*a i) (fun i => P*p i) +
    kl (fun j => (1-T)*b j) (fun j => (1-P)*q j) =
    T * (Real.log T - Real.log P) + (1-T) * (Real.log (1-T) - Real.log (1-P)) +
    T * kl a p + (1-T) * kl b q := by
  rw [side_kl a p T P ha hp na ht hp',
      side_kl b q (1-T) (1-P) hb hq nb (sub_pos.mpr ht') (sub_pos.mpr hp'')]
  ring

/-- The same hit and miss log gains can accompany opposite changes to
membership. Each displayed conditional can be completed to a two-token
law by assigning the remaining probability to a second token. -/
theorem reversal :
    let old : Forecast := ⟨1/2, 1/2, 1/2⟩
    let raise : Forecast := ⟨3/5, 1/2, 1/2⟩
    let lower : Forecast := ⟨2/5, 3/4, 1/3⟩
    lower.mass < old.mass ∧ old.mass < raise.mass ∧
    prob true raise = 3/10 ∧ prob false raise = 1/5 ∧
    (∀ h, gain h old raise = gain h old lower) ∧
    binary true old lower < 0 ∧ 0 < binary true old raise := by
  dsimp
  refine ⟨by norm_num, by norm_num, by norm_num [prob, event, within],
          by norm_num [prob, event, within], ?_, ?_, ?_⟩
  · intro h
    cases h <;> norm_num [gain, prob, event, within]
  · unfold binary
    apply sub_neg.mpr
    apply Real.log_lt_log <;> norm_num [event]
  · unfold binary
    apply sub_pos.mpr
    apply Real.log_lt_log <;> norm_num [event]

#print axioms pointwise
#print axioms crossed
#print axioms raw_reference
#print axioms weighted_average
#print axioms observed_split
#print axioms expected_gain
#print axioms normalized_mixture
#print axioms side_kl
#print axioms kl_split
#print axioms reversal
end
end SupportSplit
