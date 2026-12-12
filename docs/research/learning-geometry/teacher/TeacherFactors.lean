import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

/-!
One nonempty group C of the token vocabulary. These identities apply separately
to every group. Positive group laws need not sum to one within a group.
-/
namespace TeacherFactors
noncomputable section
open Finset
variable {I : Type*} {C : Finset I} {p q : I → ℝ}

def mass (C : Finset I) (p : I → ℝ) := ∑ i ∈ C, p i
def ratio (C : Finset I) (p q : I → ℝ) := mass C q / mass C p
def membership (C : Finset I) (p q : I → ℝ) (i : I) := ratio C p q * p i
def within (C : Finset I) (p q : I → ℝ) (i : I) := q i / ratio C p q
def inner (C : Finset I) (p u v : I → ℝ) := ∑ i ∈ C, u i * v i / p i

theorem mass_pos (hc : C.Nonempty) (hp : ∀ i ∈ C, 0 < p i) : 0 < mass C p :=
  sum_pos hp hc

theorem ratio_pos (hp : 0 < mass C p) (hq : 0 < mass C q) : 0 < ratio C p q :=
  div_pos hq hp

theorem membership_mass (hp : 0 < mass C p) (q : I → ℝ) :
    mass C (membership C p q) = mass C q := by
  unfold mass membership at *
  rw [← mul_sum]
  exact div_mul_cancel₀ _ hp.ne'

theorem within_mass (hp : 0 < mass C p) (hq : 0 < mass C q) :
    mass C (within C p q) = mass C p := by
  unfold mass within
  simp only [div_eq_mul_inv, ← sum_mul]
  rw [← div_eq_mul_inv]
  change mass C q / (mass C q / mass C p) = mass C p
  field_simp [hp.ne',hq.ne']

theorem point_product (hr : 0 < ratio C p q) (i : I) :
    membership C p q i * within C p q i = p i * q i := by
  unfold membership within
  field_simp [hr.ne']

theorem log_score (hr : 0 < ratio C p q) {i : I} (hp : 0 < p i) (hq : 0 < q i) :
    Real.log (membership C p q i) + Real.log (within C p q i) =
      Real.log (p i) + Real.log (q i) := by
  unfold membership within
  rw [Real.log_mul hr.ne' hp.ne',Real.log_div hq.ne' hr.ne']
  ring

theorem group_orthogonal (hp : ∀ i ∈ C, 0 < p i) (q v : I → ℝ)
    (hv : mass C v = 0) :
    inner C p (membership C p q - p) v = 0 := by
  calc
    _ = ∑ i ∈ C, (ratio C p q - 1) * v i := by
      refine sum_congr rfl fun i hi => ?_
      rw [Pi.sub_apply, membership]
      field_simp [(hp i hi).ne']
    _ = 0 := by rw [← mul_sum, show ∑ i ∈ C, v i = 0 from hv, mul_zero]

theorem crossed_orthogonal (hc : C.Nonempty) (hp : ∀ i ∈ C, 0 < p i)
    (hq : ∀ i ∈ C, 0 < q i) :
    inner C p (membership C p q - p) (within C p q - p) = 0 := by
  apply group_orthogonal hp
  change ∑ i ∈ C, (within C p q i - p i) = 0
  rw [sum_sub_distrib]
  exact sub_eq_zero.mpr (within_mass (mass_pos hc hp) (mass_pos hc hq))

theorem complete_orthogonal (hc : C.Nonempty) (hp : ∀ i ∈ C, 0 < p i) (q : I → ℝ) :
    inner C p (membership C p q - p) (q - membership C p q) = 0 := by
  apply group_orthogonal hp
  change ∑ i ∈ C, (q i - membership C p q i) = 0
  rw [sum_sub_distrib]
  exact sub_eq_zero.mpr (membership_mass (mass_pos hc hp) q).symm

theorem pythagorean (hc : C.Nonempty) (hp : ∀ i ∈ C, 0 < p i) (q : I → ℝ) :
    inner C p (q - p) (q - p) =
    inner C p (membership C p q - p) (membership C p q - p) +
    inner C p (q - membership C p q) (q - membership C p q) := by
  have h := complete_orthogonal hc hp q
  conv_rhs => rw [← add_zero (_ + _), ← mul_zero (2:ℝ), ← h]
  unfold inner
  rw [mul_sum, ← sum_add_distrib, ← sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  simp only [Pi.sub_apply]
  ring

theorem interaction (hr : 0 < ratio C p q) (i : I) :
    q i - membership C p q i - within C p q i + p i =
    (ratio C p q - 1) * (within C p q i - p i) := by
  unfold membership within
  field_simp [hr.ne']
  ring

theorem interaction_nonzero (hr : 0 < ratio C p q) (i : I) :
    q i - membership C p q i - within C p q i + p i ≠ 0 ↔
    ratio C p q ≠ 1 ∧ within C p q i ≠ p i := by
  rw [interaction hr i, mul_ne_zero_iff, sub_ne_zero, sub_ne_zero]

def mixedScore (τ u y t : ℝ) := u - ((1-τ)*y + τ*t)

theorem score_interaction (hr : 0 < ratio C p q) (i : I) (τ u y : ℝ) :
    mixedScore τ u y (q i) - mixedScore τ u y (membership C p q i)
      - mixedScore τ u y (within C p q i) + mixedScore τ u y (p i) =
    -τ*(ratio C p q - 1)*(within C p q i - p i) := by
  rw [mul_assoc, ← interaction hr i]
  unfold mixedScore
  ring
end
end TeacherFactors
#print axioms TeacherFactors.mass_pos
#print axioms TeacherFactors.ratio_pos
#print axioms TeacherFactors.membership_mass
#print axioms TeacherFactors.within_mass
#print axioms TeacherFactors.point_product
#print axioms TeacherFactors.log_score
#print axioms TeacherFactors.group_orthogonal
#print axioms TeacherFactors.crossed_orthogonal
#print axioms TeacherFactors.complete_orthogonal
#print axioms TeacherFactors.pythagorean
#print axioms TeacherFactors.interaction
#print axioms TeacherFactors.interaction_nonzero
#print axioms TeacherFactors.score_interaction
