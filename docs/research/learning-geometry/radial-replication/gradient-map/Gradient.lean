import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

noncomputable section
namespace Gradient
open Finset Real

variable {V : Type*} [Fintype V] {p q : V → ℝ}

def kl (p q : V → ℝ) := ∑ i, p i * log (p i / q i)
def saved (p q : V → ℝ) (y : V) := -log (p y) - (-log (q y))
def norm (p d : V → ℝ) := ∑ i, p i * exp (d i)
def tilt (p d : V → ℝ) (i : V) := p i * exp (d i) / norm p d
def mean (p d : V → ℝ) := ∑ i, p i * d i

theorem kl_nonneg (hp : ∀ i, 0 < p i) (hq : ∀ i, 0 < q i)
    (sp : ∑ i, p i = 1) (sq : ∑ i, q i = 1) : 0 ≤ kl p q := by
  have s : ∑ i, (p i - q i) = 0 := by rw [sum_sub_distrib, sp, sq, sub_self]
  rw [← s, kl]
  apply sum_le_sum
  intro i _
  have h := mul_le_mul_of_nonneg_left (log_le_sub_one_of_pos (div_pos (hq i) (hp i))) (hp i).le
  rw [log_div (hq i).ne' (hp i).ne', mul_sub (p i) (q i / p i), mul_div_cancel₀ _ (hp i).ne'] at h
  rw [log_div (hp i).ne' (hq i).ne']
  linarith only [h]

variable [Nonempty V]

theorem norm_pos (hp : ∀ i, 0 < p i) (d : V → ℝ) : 0 < norm p d :=
  sum_pos (fun i _ => mul_pos (hp i) (exp_pos _)) univ_nonempty

theorem tilt_pos (hp : ∀ i, 0 < p i) (d : V → ℝ) (i : V) : 0 < tilt p d i :=
  div_pos (mul_pos (hp i) (exp_pos _)) (norm_pos hp d)

theorem normalized (hp : ∀ i, 0 < p i) (d : V → ℝ) : ∑ i, tilt p d i = 1 := by
  simp only [tilt, div_eq_mul_inv, ← sum_mul]
  exact mul_inv_cancel₀ (norm_pos hp d).ne'

theorem log_tilt (hp : ∀ i, 0 < p i) (d : V → ℝ) (i : V) :
    log (tilt p d i) = log (p i) + d i - log (norm p d) := by
  rw [tilt, log_div (mul_pos (hp i) (exp_pos _)).ne' (norm_pos hp d).ne',
    log_mul (hp i).ne' (exp_pos _).ne', log_exp]

theorem cost (hp : ∀ i, 0 < p i) (sp : ∑ i, p i = 1) (d : V → ℝ) :
    kl p (tilt p d) = log (norm p d) - mean p d := by
  have e (i : V) : p i * log (p i / tilt p d i) = p i * log (norm p d) - p i * d i := by
    rw [log_div (hp i).ne' (tilt_pos hp d i).ne', log_tilt hp]
    ring
  simp only [kl, e, sum_sub_distrib, ← sum_mul, sp, one_mul, mean]

theorem finite_change (hp : ∀ i, 0 < p i) (sp : ∑ i, p i = 1) (d : V → ℝ) (y : V) :
    saved p (tilt p d) y = d y - mean p d - kl p (tilt p d) ∧ 0 ≤ kl p (tilt p d) := by
  refine ⟨?_, kl_nonneg hp (tilt_pos hp d) sp (normalized hp d)⟩
  rw [saved, log_tilt hp, cost hp sp]
  ring

def softmax (z : V → ℝ) := tilt (fun _ => 1) z

theorem shift (z d : V → ℝ) : tilt (softmax z) d = softmax (z + d) := by
  let u : V → ℝ := fun _ => 1
  have hu : ∀ i, 0 < u i := fun _ => zero_lt_one
  have point (i : V) : softmax z i * exp (d i) = u i * exp ((z + d) i) / norm u z := by
    change u i * exp (z i) / norm u z * exp (d i) = _
    rw [Pi.add_apply, exp_add, div_mul_eq_mul_div, mul_assoc]
  have e : norm (softmax z) d = norm u (z+d) / norm u z := by
    unfold norm
    simp only [point, div_eq_mul_inv, ← sum_mul, norm]
  funext i
  rw [tilt, point, e]
  change _ = u i * exp ((z + d) i) / norm u (z+d)
  exact div_div_div_cancel_right₀ (norm_pos hu z).ne' _ _

theorem raw_change (z d : V → ℝ) (y : V) :
    saved (softmax z) (softmax (z+d)) y =
      d y - mean (softmax z) d - kl (softmax z) (softmax (z+d)) ∧
      0 ≤ kl (softmax z) (softmax (z+d)) := by
  rw [← shift z d]
  exact finite_change (tilt_pos (fun _ => zero_lt_one) z)
    (normalized (fun _ => zero_lt_one) z) d y

omit [Nonempty V] in
theorem group_split (hp : ∀ i, 0 < p i) (hq : ∀ i, 0 < q i)
    (rare : V → Bool) (y : V) :
    let S := univ.filter (fun i => rare i = rare y)
    let a := ∑ i ∈ S, p i
    let b := ∑ i ∈ S, q i
    saved p q y = (log b - log a) + (log (q y / b) - log (p y / a)) := by
  intro S a b
  have hs : S.Nonempty := ⟨y, by simp [S]⟩
  have ha : 0 < a := sum_pos (fun i _ => hp i) hs
  have hb : 0 < b := sum_pos (fun i _ => hq i) hs
  rw [saved, log_div (hq y).ne' hb.ne', log_div (hp y).ne' ha.ne']
  ring

end Gradient
end

#print axioms Gradient.kl_nonneg
#print axioms Gradient.norm_pos
#print axioms Gradient.tilt_pos
#print axioms Gradient.normalized
#print axioms Gradient.log_tilt
#print axioms Gradient.cost
#print axioms Gradient.finite_change
#print axioms Gradient.group_split
#print axioms Gradient.shift
#print axioms Gradient.raw_change
