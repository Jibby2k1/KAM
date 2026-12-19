import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp

noncomputable section
namespace Restore
open Set

structure World where
  q : ℝ
  v : ℝ
  a : ℝ
  target : q ∈ Ioo (0:ℝ) 1
  bank : v ∈ Icc (0:ℝ) 1
  share : a ∈ Ioo (0:ℝ) 1

variable (d : World)

def mix (p : ℝ) := (1 - d.a) * p + d.a * d.v
def loss (p : ℝ) := -(d.q * Real.log p + (1 - d.q) * Real.log (1 - p))
def slope (p : ℝ) := (1 - d.q) / (1 - p) - d.q / p
def assisted (p : ℝ) := (1 - d.a) * slope d (mix d p)
def risk (t p : ℝ) := t * loss d p + (1 - t) * loss d (mix d p)
def grad (t p : ℝ) := t * slope d p + (1 - t) * assisted d p

variable {p x t : ℝ}

theorem mix_lower (p : ℝ) : (1 - d.a) * p ≤ mix d p :=
  le_add_of_nonneg_right (mul_nonneg d.share.1.le d.bank.1)

theorem mix_upper (p : ℝ) : (1 - d.a) * (1 - p) ≤ 1 - mix d p := by
  unfold mix
  linarith [mul_nonneg d.share.1.le (sub_nonneg.mpr d.bank.2)]

theorem mix_open (hp : p ∈ Ioo (0:ℝ) 1) : mix d p ∈ Ioo (0:ℝ) 1 := by
  have h := sub_pos.mpr d.share.2
  exact ⟨lt_of_lt_of_le (mul_pos h hp.1) (mix_lower d p),
    sub_pos.mp (lt_of_lt_of_le (mul_pos h (sub_pos.mpr hp.2)) (mix_upper d p))⟩

theorem increasing : StrictMono (mix d) :=
  fun _ _ h => add_lt_add_right (mul_lt_mul_of_pos_left h (sub_pos.mpr d.share.2)) _

theorem fraction (hp : p ∈ Ioo (0:ℝ) 1) :
    slope d p = (p - d.q) / (p * (1 - p)) := by
  have hp' := hp.1
  have hu := sub_pos.mpr hp.2
  unfold slope
  field_simp
  ring

theorem derivative (hp : p ∈ Ioo (0:ℝ) 1) : HasDerivAt (loss d) (slope d p) p := by
  have h := ((((hasDerivAt_id' p).log hp.1.ne').const_mul d.q).fun_add
    ((((hasDerivAt_id' p).const_sub 1).log (sub_pos.mpr hp.2).ne').const_mul (1-d.q))).neg
  convert h using 1
  unfold slope
  ring

theorem gradient (t : ℝ) (hp : p ∈ Ioo (0:ℝ) 1) :
    HasDerivAt (risk d t) (grad d t p) p := by
  have ha : HasDerivAt (mix d) (1 - d.a) p := by
    simpa only [mul_one] using (((hasDerivAt_id' p).const_mul (1-d.a)).add_const (d.a*d.v))
  have h := ((derivative d hp).const_mul t).fun_add
    (((derivative d (mix_open d hp)).comp p ha).const_mul (1-t))
  unfold grad assisted
  rw [mul_comm (1-d.a)]
  exact h

theorem increasing_slope : StrictMonoOn (slope d) (Ioo (0:ℝ) 1) := by
  intro p hp x hx h
  exact sub_lt_sub (div_lt_div_of_pos_left (sub_pos.mpr d.target.2)
    (sub_pos.mpr hx.2) (sub_lt_sub_left h _)) (div_lt_div_of_pos_left d.target.1 hp.1 h)

theorem increasing_grad (ht : t ∈ Icc (0:ℝ) 1) :
    StrictMonoOn (grad d t) (Ioo (0:ℝ) 1) := by
  intro p hp x hx h
  have u := increasing_slope d hp hx h
  have v : assisted d p < assisted d x := mul_lt_mul_of_pos_left
    (increasing_slope d (mix_open d hp) (mix_open d hx) (increasing d h))
    (sub_pos.mpr d.share.2)
  rcases ht.1.eq_or_lt with e|e
  · simpa [← e, grad] using v
  exact add_lt_add_of_lt_of_le (mul_lt_mul_of_pos_left u e)
    (mul_le_mul_of_nonneg_left v.le (sub_nonneg.mpr ht.2))

theorem tangent (hp : p ∈ Ioo (0:ℝ) 1) (hx : x ∈ Ioo (0:ℝ) 1) (hne : x ≠ p) :
    slope d p * (x - p) < loss d x - loss d p := by
  have u := mul_lt_mul_of_pos_left
    (Real.log_lt_sub_one_of_pos (div_pos hx.1 hp.1)
      (mt (div_eq_one_iff_eq hp.1.ne').mp hne)) d.target.1
  have hu := sub_pos.mpr hp.2
  have hv := sub_pos.mpr hx.2
  have v := mul_le_mul_of_nonneg_left
    (Real.log_le_sub_one_of_pos (div_pos hv hu)) (sub_nonneg.mpr d.target.2.le)
  rw [Real.log_div hx.1.ne' hp.1.ne'] at u
  rw [Real.log_div hv.ne' hu.ne'] at v
  have e : slope d p * (x-p) =
      -(d.q * (x/p - 1) + (1-d.q) * ((1-x)/(1-p)-1)) := by
    have h := hp.1
    unfold slope
    field_simp
    ring
  rw [e]
  unfold loss
  linarith

theorem strict_risk (ht : t ∈ Icc (0:ℝ) 1) (hp : p ∈ Ioo (0:ℝ) 1)
    (hx : x ∈ Ioo (0:ℝ) 1) (hne : x ≠ p) :
    grad d t p * (x - p) < risk d t x - risk d t p := by
  have u := tangent d hp hx hne
  have v := tangent d (mix_open d hp) (mix_open d hx) (fun e => hne ((increasing d).injective e))
  have e : slope d (mix d p) * (mix d x - mix d p) = assisted d p * (x-p) := by
    unfold assisted mix
    ring
  rw [e] at v
  rcases ht.1.eq_or_lt with h|h
  · simpa [← h, risk, grad] using v
  have U := mul_lt_mul_of_pos_left u h
  have V := mul_le_mul_of_nonneg_left v.le (sub_nonneg.mpr ht.2)
  unfold grad risk
  linarith only [U,V]

theorem minimum (ht : t ∈ Icc (0:ℝ) 1) (hp : p ∈ Ioo (0:ℝ) 1)
    (hz : grad d t p = 0) (hx : x ∈ Ioo (0:ℝ) 1) (hne : x ≠ p) :
    risk d t p < risk d t x := by
  have h := strict_risk d ht hp hx hne
  rw [hz, zero_mul] at h
  exact sub_pos.mp h

#print axioms mix_lower
#print axioms mix_upper
#print axioms mix_open
#print axioms increasing
#print axioms fraction
#print axioms derivative
#print axioms gradient
#print axioms increasing_slope
#print axioms increasing_grad
#print axioms tangent
#print axioms strict_risk
#print axioms minimum

end Restore
