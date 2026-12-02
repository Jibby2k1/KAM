import Mathlib.Data.Real.Basic
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp

open scoped BigOperators

namespace KAM.PrefixCrossedFiberRisk

noncomputable section

variable {World Info : Type*} [Fintype World]

def risk (weight target forecast : World → ℝ) : ℝ :=
  ∑ x, weight x * (target x - forecast x)^2

/-- Cancel a weighted odd quantity by reindexing the finite worlds. -/
theorem weighted_odd_sum_zero (flip : Equiv.Perm World) (weight term : World → ℝ)
    (hw : ∀ x, weight (flip x) = weight x) (ht : ∀ x, term (flip x) = -term x) :
    (∑ x, weight x * term x) = 0 := by
  let f := fun x => weight x * term x
  have h : (∑ x, f x) = -(∑ x, f x) := calc
    (∑ x, f x) = ∑ x, f (flip x) := (Equiv.sum_comp flip f).symm
    _ = ∑ x, -f x := by
      apply Finset.sum_congr rfl
      intro x _
      simp [f, hw, ht]
    _ = -(∑ x, f x) := Finset.sum_neg_distrib f
  change (∑ x, f x) = 0
  linarith

/-- The visible information may include any permitted prefix computation. -/
theorem adaptive_risk_decomposition (flip : Equiv.Perm World) (observe : World → Info)
    (weight signal : World → ℝ) (learner : Info → ℝ)
    (ho : ∀ x, observe (flip x) = observe x)
    (hw : ∀ x, weight (flip x) = weight x)
    (hs : ∀ x, signal (flip x) = -signal x) :
    risk weight signal (learner ∘ observe) =
      risk weight signal (fun _ => 0) + ∑ x, weight x * learner (observe x)^2 := by
  have hc : (∑ x, weight x * (signal x * learner (observe x))) = 0 :=
    weighted_odd_sum_zero flip weight (fun x => signal x * learner (observe x)) hw
      (fun x => by simp only [hs, ho, neg_mul])
  calc
    risk weight signal (learner ∘ observe) =
        (∑ x, weight x * (signal x)^2) + (∑ x, weight x * learner (observe x)^2) -
          2 * (∑ x, weight x * (signal x * learner (observe x))) := by
      rw [risk, ← Finset.sum_add_distrib, Finset.mul_sum, ← Finset.sum_sub_distrib]
      apply Finset.sum_congr rfl
      intro x _
      simp only [Function.comp_apply]
      ring
    _ = risk weight signal (fun _ => 0) + ∑ x, weight x * learner (observe x)^2 := by
      simp [hc, risk]

theorem no_adaptive_gain (flip : Equiv.Perm World) (observe : World → Info)
    (weight signal : World → ℝ) (learner : Info → ℝ)
    (ho : ∀ x, observe (flip x) = observe x)
    (hw : ∀ x, weight (flip x) = weight x)
    (hs : ∀ x, signal (flip x) = -signal x) (hn : ∀ x, 0 ≤ weight x) :
    risk weight signal (fun _ => 0) ≤ risk weight signal (learner ∘ observe) := by
  rw [adaptive_risk_decomposition flip observe weight signal learner ho hw hs]
  exact le_add_of_nonneg_right (Finset.sum_nonneg fun x _ => mul_nonneg (hn x) (sq_nonneg _))

/-- Unnormalized weights for one exact history-and-cue fiber. -/
def fiberWeight (observe : World → Info) (weight : World → ℝ) (i : Info) (x : World) : ℝ := by
  classical
  exact if observe x = i then weight x else 0

def mass (observe : World → Info) (weight : World → ℝ) (i : Info) : ℝ :=
  ∑ x, fiberWeight observe weight i x

omit [Fintype World] in
theorem fiber_weight_preserved (flip : Equiv.Perm World) (observe : World → Info)
    (weight : World → ℝ) (i : Info)
    (ho : ∀ x, observe (flip x) = observe x) (hw : ∀ x, weight (flip x) = weight x) (x : World) :
    fiberWeight observe weight i (flip x) = fiberWeight observe weight i x := by
  classical
  by_cases h : observe x = i
  · have hf : observe (flip x) = i := (ho x).trans h
    simp [fiberWeight, h, hf, hw x]
  · have hf : observe (flip x) ≠ i := fun e => h ((ho x).symm.trans e)
    simp [fiberWeight, h, hf]

theorem weighted_fiber_signal_centered (flip : Equiv.Perm World) (observe : World → Info)
    (weight signal : World → ℝ) (i : Info)
    (ho : ∀ x, observe (flip x) = observe x)
    (hw : ∀ x, weight (flip x) = weight x)
    (hs : ∀ x, signal (flip x) = -signal x) :
    (∑ x, fiberWeight observe weight i x * signal x) = 0 := by
  exact weighted_odd_sum_zero flip _ _ (fiber_weight_preserved flip observe weight i ho hw) hs

theorem conditional_risk_decomposition (flip : Equiv.Perm World) (observe : World → Info)
    (weight signal : World → ℝ) (i : Info) (learner : Info → ℝ)
    (ho : ∀ x, observe (flip x) = observe x)
    (hw : ∀ x, weight (flip x) = weight x)
    (hs : ∀ x, signal (flip x) = -signal x)
    (positive : 0 < mass observe weight i) :
    risk (fiberWeight observe weight i) signal (learner ∘ observe) / mass observe weight i =
      (∑ x, fiberWeight observe weight i x * (signal x)^2) / mass observe weight i +
        (learner i)^2 := by
  have preserve := fiber_weight_preserved flip observe weight i ho hw
  rw [adaptive_risk_decomposition flip observe (fiberWeight observe weight i) signal learner ho preserve hs]
  have hp : (∑ x, fiberWeight observe weight i x * learner (observe x)^2) =
      mass observe weight i * (learner i)^2 := by
    rw [mass, Finset.sum_mul]
    apply Finset.sum_congr rfl
    intro x _
    classical
    by_cases h : observe x = i <;> simp [fiberWeight, h]
  rw [hp, add_div, risk]
  simp only [sub_zero]
  congr 1
  field_simp

def polarity (b : Bool) : ℝ := if b then -1 else 1

theorem polarity_not (b : Bool) : polarity (!b) = -polarity b := by
  cases b <;> norm_num [polarity]

theorem polarity_mul_sq (b : Bool) (a : ℝ) : (polarity b * a)^2 = a^2 := by
  cases b <;> simp [polarity]

/-- The amplitude may still vary within the observed fiber. -/
theorem conditional_signed_amplitude_risk (flip : Equiv.Perm World) (observe : World → Info)
    (weight amplitude : World → ℝ) (bit : World → Bool) (i : Info) (learner : Info → ℝ)
    (ho : ∀ x, observe (flip x) = observe x) (hw : ∀ x, weight (flip x) = weight x)
    (ha : ∀ x, amplitude (flip x) = amplitude x) (hb : ∀ x, bit (flip x) = !(bit x))
    (positive : 0 < mass observe weight i) :
    risk (fiberWeight observe weight i) (fun x => polarity (bit x) * amplitude x)
      (learner ∘ observe) / mass observe weight i =
      (∑ x, fiberWeight observe weight i x * (amplitude x)^2) / mass observe weight i +
        (learner i)^2 := by
  have hs : ∀ x, polarity (bit (flip x)) * amplitude (flip x) =
      -(polarity (bit x) * amplitude x) := by
    intro x
    rw [hb, ha, polarity_not, neg_mul]
  simpa only [polarity_mul_sq] using
    conditional_risk_decomposition flip observe weight (fun x => polarity (bit x) * amplitude x)
      i learner ho hw hs positive

theorem conditional_known_amplitude_risk (flip : Equiv.Perm World) (observe : World → Info)
    (weight : World → ℝ) (amplitude learner : Info → ℝ) (bit : World → Bool) (i : Info)
    (ho : ∀ x, observe (flip x) = observe x) (hw : ∀ x, weight (flip x) = weight x)
    (hb : ∀ x, bit (flip x) = !(bit x)) (positive : 0 < mass observe weight i) :
    risk (fiberWeight observe weight i) (fun x => polarity (bit x) * amplitude (observe x))
      (learner ∘ observe) / mass observe weight i = (amplitude i)^2 + (learner i)^2 := by
  have split := conditional_signed_amplitude_risk flip observe weight (amplitude ∘ observe) bit i learner
    ho hw (fun x => by simp [ho x]) hb positive
  simp only [Function.comp_apply] at split
  rw [split]
  have hp : (∑ x, fiberWeight observe weight i x * (amplitude (observe x))^2) =
      mass observe weight i * (amplitude i)^2 := by
    rw [mass, Finset.sum_mul]
    apply Finset.sum_congr rfl
    intro x _
    classical
    by_cases h : observe x = i <;> simp [fiberWeight, h]
  rw [hp]
  congr 1
  field_simp

theorem known_amplitude_optimum_iff_zero (flip : Equiv.Perm World) (observe : World → Info)
    (weight : World → ℝ) (amplitude learner : Info → ℝ) (bit : World → Bool) (i : Info)
    (ho : ∀ x, observe (flip x) = observe x) (hw : ∀ x, weight (flip x) = weight x)
    (hb : ∀ x, bit (flip x) = !(bit x)) (positive : 0 < mass observe weight i) :
    risk (fiberWeight observe weight i) (fun x => polarity (bit x) * amplitude (observe x))
      (learner ∘ observe) / mass observe weight i ≤ (amplitude i)^2 ↔ learner i = 0 := by
  rw [conditional_known_amplitude_risk flip observe weight amplitude learner bit i ho hw hb positive]
  constructor
  · intro bound
    have zeroSq : (learner i)^2 = 0 := le_antisymm (by linarith) (sq_nonneg _)
    exact pow_eq_zero zeroSq
  · intro zeroForecast
    simp [zeroForecast]

abbrev Cues := Bool × Bool × Bool × Bool

def twist (s : Cues) : Cues := (s.1, !s.2.1, s.2.2.1, !s.2.2.2)

def firstProduct (s : Cues) : Bool := xor s.1 s.2.1

def secondProduct (s : Cues) : Bool := xor s.2.2.1 s.2.2.2

def crossPair (s : Cues) : Bool × Bool := (xor s.1 s.2.2.1, xor s.2.1 s.2.2.2)

theorem twist_involutive : Function.Involutive twist := by
  intro s
  rcases s with ⟨a,b,c,d⟩
  cases b <;> cases d <;> rfl

theorem twist_no_fixed_point (s : Cues) : twist s ≠ s := by
  rcases s with ⟨a,b,c,d⟩
  intro bad
  have h := congrArg (fun p : Cues => p.2.1) bad
  change (!b) = b at h
  cases b <;> contradiction

theorem twist_first_product (s : Cues) : firstProduct (twist s) = !firstProduct s := by
  rcases s with ⟨a,b,c,d⟩
  cases a <;> cases b <;> rfl

theorem twist_second_product (s : Cues) : secondProduct (twist s) = !secondProduct s := by
  rcases s with ⟨a,b,c,d⟩
  cases c <;> cases d <;> rfl

theorem twist_preserves_crossed_and_first_raw (s : Cues) :
    crossPair (twist s) = crossPair s ∧ (twist s).1 = s.1 := by
  rcases s with ⟨a,b,c,d⟩
  cases b <;> cases d <;> exact ⟨rfl,rfl⟩

def twistHistory (History : Type*) : Equiv.Perm (History × Cues) where
  toFun x := (x.1, twist x.2)
  invFun x := (x.1, twist x.2)
  left_inv x := Prod.ext rfl (twist_involutive x.2)
  right_inv x := Prod.ext rfl (twist_involutive x.2)

def historyCross {History : Type*} (x : History × Cues) : History × Bool × Bool × Bool :=
  (x.1, x.2.1, crossPair x.2)

theorem twist_preserves_permitted_history {History : Type*} (x : History × Cues) :
    historyCross (twistHistory History x) = historyCross x := by
  exact Prod.ext rfl (Prod.ext (twist_preserves_crossed_and_first_raw x.2).2
    (twist_preserves_crossed_and_first_raw x.2).1)

/-- Any amplitude inferred from earlier observations and known crossed cues is permitted. -/
theorem exact_history_adaptive_risk_of_crossed_cues {History : Type*} [Fintype History]
    (weight : History × Cues → ℝ) (amplitude learner : History × Bool × Bool × Bool → ℝ)
    (i : History × Bool × Bool × Bool)
    (fair : ∀ x, weight (twistHistory History x) = weight x)
    (positive : 0 < mass historyCross weight i) :
    risk (fiberWeight historyCross weight i)
      (fun x => polarity (firstProduct x.2) * amplitude (historyCross x)) (learner ∘ historyCross) /
      mass historyCross weight i = (amplitude i)^2 + (learner i)^2 := by
  exact conditional_known_amplitude_risk (twistHistory History) historyCross
    weight amplitude learner (fun x => firstProduct x.2) i twist_preserves_permitted_history
    fair (fun x => twist_first_product x.2) positive

def leakedTarget (b : Bool) : ℝ := polarity b * 2

theorem current_response_leak_breaks_invariance : leakedTarget (!false) ≠ leakedTarget false := by
  norm_num [leakedTarget, polarity]

theorem constant_history_risk_witness (p : ℝ) :
    risk (fun _ : Bool => 1/2) leakedTarget (fun _ => p) = 4 + p^2 := by
  simp [risk, leakedTarget, polarity]
  ring

theorem leaked_current_response_attains_strictly_lower_risk :
    risk (fun _ : Bool => 1/2) leakedTarget ((fun z : ℝ => z) ∘ leakedTarget) = 0 ∧
    risk (fun _ : Bool => 1/2) leakedTarget (fun _ => 0) = 4 := by
  constructor
  · simp [risk]
  · simpa using constant_history_risk_witness 0

end

end KAM.PrefixCrossedFiberRisk
