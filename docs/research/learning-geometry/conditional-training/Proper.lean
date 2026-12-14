import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith

noncomputable section
namespace Absence

theorem scalar {a b : ℝ} (ha : 0 < a) (hb : 0 < b) :
    a - b ≤ a * (-Real.log b) - a * (-Real.log a) := by
  have h := mul_le_mul_of_nonneg_left
    (Real.log_le_sub_one_of_pos (div_pos hb ha)) ha.le
  rw [Real.log_div hb.ne' ha.ne', mul_sub, mul_sub, mul_div_cancel₀ b ha.ne'] at h
  linarith

theorem scalar_strict {a b : ℝ} (ha : 0 < a) (hb : 0 < b) (hne : a ≠ b) :
    a - b < a * (-Real.log b) - a * (-Real.log a) := by
  have hr : b / a ≠ 1 := fun h => hne ((div_eq_one_iff_eq ha.ne').mp h).symm
  have h := mul_lt_mul_of_pos_left
    (Real.log_lt_sub_one_of_pos (div_pos hb ha) hr) ha
  rw [Real.log_div hb.ne' ha.ne', mul_sub, mul_sub, mul_div_cancel₀ b ha.ne'] at h
  linarith

variable {T : Type*} (U : Finset T) (p q : T → ℝ)
def mass := ∑ i ∈ U, p i
def cond (i : T) := p i / mass U p
def nll := ∑ i ∈ U, p i * (-Real.log (q i))

theorem mass_pos (hu : U.Nonempty) (hp : ∀ i, 0 < p i) : 0 < mass U p :=
  Finset.sum_pos (fun i _ => hp i) hu

theorem cond_pos (hu : U.Nonempty) (hp : ∀ i, 0 < p i) (i : T) : 0 < cond U p i :=
  div_pos (hp i) (mass_pos U p hu hp)

theorem cond_mass (hu : U.Nonempty) (hp : ∀ i, 0 < p i) : mass U (cond U p) = 1 := by
  have h := (mass_pos U p hu hp).ne'
  change (∑ i ∈ U, p i / mass U p) = 1
  simp only [div_eq_mul_inv, ← Finset.sum_mul]
  exact mul_inv_cancel₀ h

variable (hp : ∀ i, 0 < p i) (hq : ∀ i, 0 < q i)
include hp hq in
theorem proper (sp : mass U p = 1) (sq : mass U q = 1) :
    nll U p p ≤ nll U p q := by
  have h := Finset.sum_le_sum (s := U) (fun i _ => scalar (hp i) (hq i))
  rw [Finset.sum_sub_distrib, Finset.sum_sub_distrib] at h
  change mass U p - mass U q ≤ nll U p q - nll U p p at h
  rw [sp,sq,sub_self] at h
  exact sub_nonneg.mp h

include hp hq in
theorem strict (sp : mass U p = 1) (sq : mass U q = 1)
    (ne : ∃ i ∈ U, p i ≠ q i) : nll U p p < nll U p q := by
  obtain ⟨i,hi,hne⟩ := ne
  have h := Finset.sum_lt_sum (s := U) (fun j _ => scalar (hp j) (hq j))
    ⟨i, hi, scalar_strict (hp i) (hq i) hne⟩
  rw [Finset.sum_sub_distrib, Finset.sum_sub_distrib] at h
  change mass U p - mass U q < nll U p q - nll U p p at h
  rw [sp,sq,sub_self] at h
  exact sub_pos.mp h

def extra := nll U p (cond U q)

theorem extra_identity (hu : U.Nonempty) (pos : ∀ i, 0 < p i) :
    extra U p q = mass U p * nll U (cond U p) (cond U q) := by
  unfold extra nll
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro i _
  rw [← mul_assoc, show mass U p * cond U p i = p i from
    mul_div_cancel₀ (p i) (mass_pos U p hu pos).ne']

include hp hq in
theorem extra_proper (hu : U.Nonempty) : extra U p p ≤ extra U p q := by
  rw [extra_identity U p p hu hp, extra_identity U p q hu hp]
  exact mul_le_mul_of_nonneg_left (proper U _ _ (cond_pos U p hu hp)
    (cond_pos U q hu hq) (cond_mass U p hu hp) (cond_mass U q hu hq))
    (mass_pos U p hu hp).le

variable [Fintype T] (w : ℝ)
def risk := nll Finset.univ p q + w * extra U p q

include hp hq in
theorem risk_strict (hu : U.Nonempty) (hw : 0 ≤ w)
    (sp : mass Finset.univ p = 1) (sq : mass Finset.univ q = 1)
    (ne : q ≠ p) : risk U p p w < risk U p q w := by
  obtain ⟨i,hi⟩ := Function.ne_iff.mp ne
  exact add_lt_add_of_lt_of_le (strict Finset.univ p q hp hq sp sq
    ⟨i, Finset.mem_univ i, Ne.symm hi⟩)
    (mul_le_mul_of_nonneg_left (extra_proper U p q hp hq hu) hw)

include hp hq in
theorem risk_proper (hu : U.Nonempty) (hw : 0 ≤ w)
    (sp : mass Finset.univ p = 1) (sq : mass Finset.univ q = 1) :
    risk U p p w ≤ risk U p q w := by
  exact add_le_add (proper Finset.univ p q hp hq sp sq)
    (mul_le_mul_of_nonneg_left (extra_proper U p q hp hq hu) hw)

include hp hq in
theorem unique (hu : U.Nonempty) (hw : 0 ≤ w)
    (sp : mass Finset.univ p = 1) (sq : mass Finset.univ q = 1) :
    risk U p q w = risk U p p w ↔ q = p := by
  constructor
  · intro h
    by_contra ne
    exact (risk_strict U p q hp hq w hu hw sp sq ne).ne h.symm
  · intro h
    rw [h]
end Absence
#print axioms Absence.scalar
#print axioms Absence.scalar_strict
#print axioms Absence.mass_pos
#print axioms Absence.cond_pos
#print axioms Absence.cond_mass
#print axioms Absence.proper
#print axioms Absence.strict
#print axioms Absence.extra_identity
#print axioms Absence.extra_proper
#print axioms Absence.risk_strict
#print axioms Absence.risk_proper
#print axioms Absence.unique
