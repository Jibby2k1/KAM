import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

open Real Finset
noncomputable section
namespace Calibration

variable {V I : Type*} [Fintype V] [Fintype I]

def avg (x : I → ℝ) := (∑ i, x i) / (Fintype.card I : ℝ)
def pair (x d : V → ℝ) := ∑ v, x v * d v
def mass (p b : V → ℝ) := ∑ v, p v * exp (b v)
def tilt (p b : V → ℝ) (v : V) := p v * exp (b v) / mass p b
def marginal (p : I → V → ℝ) (v : V) := avg (fun i => p i v)
def fitted (p : I → V → ℝ) (b : V → ℝ) := marginal (fun i => tilt (p i) b)
def objective (p : I → V → ℝ) (t b : V → ℝ) :=
  avg (fun i => log (mass (p i) b)) - pair t b
def smooth (p : I → V → ℝ) (e : V → ℝ) (ρ : ℝ) (v : V) :=
  (1 - ρ) * e v + ρ * marginal p v

theorem card_pos (I : Type*) [Fintype I] [Nonempty I] : 0 < (Fintype.card I : ℝ) :=
  Nat.cast_pos.mpr Fintype.card_pos

theorem avg_sub (x y : I → ℝ) :
    avg (fun i => x i - y i) = avg x - avg y := by
  rw [avg, avg, avg, sum_sub_distrib, sub_div]

theorem avg_nonneg (x : I → ℝ) (h : ∀ i, 0 ≤ x i) : 0 ≤ avg x :=
  div_nonneg (sum_nonneg (fun i _ => h i)) (Nat.cast_nonneg _)

theorem avg_zero [Nonempty I] (x : I → ℝ) (h : ∀ i, 0 ≤ x i) :
    avg x = 0 ↔ ∀ i, x i = 0 := by
  unfold avg
  rw [div_eq_zero_iff, or_iff_left (card_pos I).ne',
    sum_eq_zero_iff_of_nonneg (fun i _ => h i)]
  simp

theorem sum_scaled (x : V → ℝ) (a : ℝ) :
    (∑ v, x v) / a = ∑ v, x v / a := by
  simp only [div_eq_mul_inv, sum_mul]

theorem avg_pair (p : I → V → ℝ) (d : V → ℝ) :
    avg (fun i => pair (p i) d) = pair (marginal p) d := by
  unfold pair marginal avg
  rw [sum_comm, sum_scaled]
  apply sum_congr rfl
  intro v _
  rw [← sum_mul]
  ring

theorem mass_pos [Nonempty V] {p : V → ℝ} (hp : ∀ v, 0 < p v) (b : V → ℝ) :
    0 < mass p b :=
  sum_pos (fun v _ => mul_pos (hp v) (exp_pos _)) univ_nonempty

theorem tilt_pos [Nonempty V] {p : V → ℝ} (hp : ∀ v, 0 < p v) (b : V → ℝ) (v : V) :
    0 < tilt p b v := div_pos (mul_pos (hp v) (exp_pos _)) (mass_pos hp b)

theorem tilt_sum [Nonempty V] {p : V → ℝ} (hp : ∀ v, 0 < p v) (b : V → ℝ) :
    ∑ v, tilt p b v = 1 := by
  unfold tilt
  rw [← sum_scaled]
  exact div_self (mass_pos hp b).ne'

theorem tilt_log [Nonempty V] {p : V → ℝ} (hp : ∀ v, 0 < p v) (b : V → ℝ) (v : V) :
    log (tilt p b v) = log (p v) + b v - log (mass p b) := by
  rw [tilt, log_div (mul_pos (hp v) (exp_pos _)).ne' (mass_pos hp b).ne',
    log_mul (hp v).ne' (exp_pos _).ne', log_exp]

theorem tilt_shift (p b : V → ℝ) (k : ℝ) :
    tilt p (fun v => b v + k) = tilt p b := by
  funext v
  simp only [tilt, mass, exp_add, ← mul_assoc, ← sum_mul]
  exact mul_div_mul_right _ _ (exp_pos k).ne'

theorem marginal_sum [Nonempty I] {p : I → V → ℝ} (hp : ∀ i, ∑ v, p i v = 1) :
    ∑ v, marginal p v = 1 := by
  simp only [marginal, avg, ← sum_scaled]
  rw [sum_comm]
  simp only [hp, sum_const, card_univ, nsmul_eq_mul, mul_one]
  exact div_self (card_pos I).ne'

theorem smooth_sum [Nonempty I] {p : I → V → ℝ} (hp : ∀ i, ∑ v, p i v = 1)
    {e : V → ℝ} (he : ∑ v, e v = 1) (ρ : ℝ) :
    ∑ v, smooth p e ρ v = 1 := by
  simp only [smooth, sum_add_distrib, ← Finset.mul_sum, he, marginal_sum hp]
  ring

omit [Fintype V] in
theorem smooth_pos [Nonempty I] {p : I → V → ℝ} (hp : ∀ i v, 0 < p i v)
    {e : V → ℝ} (he : ∀ v, 0 ≤ e v) {ρ : ℝ} (h0 : 0 < ρ) (h1 : ρ ≤ 1) (v : V) :
    0 < smooth p e ρ v :=
  add_pos_of_nonneg_of_pos (mul_nonneg (sub_nonneg.mpr h1) (he v))
    (mul_pos h0 (div_pos (sum_pos (fun i _ => hp i v) univ_nonempty) (card_pos I)))

end Calibration
#print axioms Calibration.card_pos
#print axioms Calibration.avg_sub
#print axioms Calibration.avg_nonneg
#print axioms Calibration.avg_zero
#print axioms Calibration.avg_pair
#print axioms Calibration.mass_pos
#print axioms Calibration.tilt_pos
#print axioms Calibration.tilt_sum
#print axioms Calibration.tilt_log
#print axioms Calibration.tilt_shift
#print axioms Calibration.marginal_sum
#print axioms Calibration.smooth_sum
#print axioms Calibration.smooth_pos
#print axioms Calibration.sum_scaled
