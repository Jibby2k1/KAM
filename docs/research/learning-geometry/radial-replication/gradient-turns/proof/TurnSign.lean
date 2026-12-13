import Mathlib.Data.Real.Sqrt
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

noncomputable section
namespace TurnSign

abbrev Vec (D : Type*) := D → ℝ
variable {D : Type*} [Fintype D]

def dot (x y : Vec D) : ℝ := ∑ i, x i * y i
def keyPart (v u : Vec D) (a : ℝ) : Vec D := fun i => v i + a * u i

theorem dot_nonneg (v : Vec D) : 0 ≤ dot v v :=
  Finset.sum_nonneg fun i _ => mul_self_nonneg (v i)

theorem inner (v u : Vec D) (a b : ℝ) (unit : dot u u = 1) (orth : dot v u = 0) :
    dot (keyPart v u a) (keyPart v u b) = dot v v + a*b := by
  calc
    _ = dot v v + (a+b)*dot v u + a*b*dot u u := by
      simp only [dot, keyPart, Finset.mul_sum, ← Finset.sum_add_distrib]
      apply Finset.sum_congr rfl
      intros
      ring
    _ = _ := by rw [unit, orth]; ring

theorem obtuse (v u : Vec D) (a b : ℝ) (unit : dot u u = 1) (orth : dot v u = 0) :
    dot (keyPart v u a) (keyPart v u b) < 0 ↔
      a*b < 0 ∧ dot v v < |a*b| := by
  rw [inner v u a b unit orth]
  constructor
  · intro h
    have neg : a*b < 0 := by linarith [dot_nonneg v]
    exact ⟨neg, by rw [abs_of_neg neg]; linarith⟩
  · rintro ⟨neg, h⟩
    rw [abs_of_neg neg] at h
    linarith

def penalty (a b d : ℝ) := if a*b < 0 then 2*|a*b| / d else 0
def rest (t a b d : ℝ) := 1 - (t + |a*b|) / d

theorem split_cosine (v u : Vec D) (a b d : ℝ) (unit : dot u u = 1)
    (orth : dot v u = 0) :
    1 - dot (keyPart v u a) (keyPart v u b) / d =
      penalty a b d + rest (dot v v) a b d := by
  rw [inner v u a b unit orth, penalty, rest]
  split
  · rename_i h
    rw [abs_of_neg h]
    ring
  · rename_i h
    rw [abs_of_nonneg (le_of_not_gt h), zero_add]

theorem product_sq (v u : Vec D) (a b s r : ℝ) (unit : dot u u = 1)
    (orth : dot v u = 0)
    (hs : s^2 = dot (keyPart v u a) (keyPart v u a))
    (hr : r^2 = dot (keyPart v u b) (keyPart v u b)) :
    (s*r)^2 = (dot v v + a^2)*(dot v v + b^2) := by
  rw [mul_pow, hs, hr, inner v u a a unit orth, inner v u b b unit orth]
  ring

theorem remainder_formula (t a b d : ℝ) (ht : 0 ≤ t) (hd : 0 < d)
    (prod : d^2 = (t+a^2)*(t+b^2)) :
    rest t a b d = t*(|a|-|b|)^2 / (d*(d+t+|a*b|)) := by
  have hp : 0 < d+t+|a*b| := by linarith [abs_nonneg (a*b)]
  rw [rest]
  field_simp
  rw [abs_mul]
  nlinarith only [prod, sq_abs a, sq_abs b, sq_abs (a*b),
    congrArg (fun z : ℝ => t*z) (sq_abs a), congrArg (fun z : ℝ => t*z) (sq_abs b)]

theorem nonnegative (t a b d : ℝ) (ht : 0 ≤ t) (hd : 0 < d)
    (prod : d^2 = (t+a^2)*(t+b^2)) :
    0 ≤ penalty a b d ∧ 0 ≤ rest t a b d := by
  constructor
  · rw [penalty]
    split
    · exact div_nonneg (mul_nonneg (by norm_num) (abs_nonneg _)) hd.le
    · exact le_rfl
  · rw [remainder_formula t a b d ht hd prod]
    exact div_nonneg (mul_nonneg ht (sq_nonneg _))
      (mul_nonneg hd.le (add_nonneg (add_nonneg hd.le ht) (abs_nonneg _)))

theorem rest_zero (t a b d : ℝ) (ht : 0 ≤ t) (hd : 0 < d)
    (prod : d^2 = (t+a^2)*(t+b^2)) :
    rest t a b d = 0 ↔ t = 0 ∨ |a| = |b| := by
  have hp : 0 < d+t+|a*b| := by linarith [abs_nonneg (a*b)]
  rw [remainder_formula t a b d ht hd prod]
  rw [abs_mul] at hp
  simp [div_eq_zero_iff, hd.ne', hp.ne', sub_eq_zero]

theorem turn45 (t a b d : ℝ) (hd : 0 < d)
    (prod : d^2 = (t+a^2)*(t+b^2)) :
    (t+a*b)/d < 0 ∨ 2*((t+a*b)/d)^2 < 1 ↔
        t+a*b < 0 ∨ (t+a*b)^2 < t*(a-b)^2 := by
  rw [div_lt_iff₀ hd, zero_mul, div_pow, ← mul_div_assoc,
    div_lt_iff₀ (pow_pos hd 2), prod]
  constructor
  · rintro (neg | h)
    · exact Or.inl neg
    · exact Or.inr (by linarith)
  · rintro (neg | h)
    · exact Or.inl neg
    · exact Or.inr (by linarith)

#print axioms nonnegative
#print axioms rest_zero
#print axioms turn45
#print axioms dot_nonneg
#print axioms inner
#print axioms obtuse
#print axioms split_cosine
#print axioms product_sq
#print axioms remainder_formula
end TurnSign
