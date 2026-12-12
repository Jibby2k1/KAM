import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Data.Real.Sqrt
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
Changing the law under which two fixed forecasts are scored.
All sums use the same finite alphabet. The empirical law may have zeros.
-/
namespace CueLawShift
noncomputable section
open Finset
variable {I : Type*} [Fintype I]

def Law (p : I → ℝ) := (∀ i, 0 ≤ p i) ∧ ∑ i, p i = 1
def Positive (p : I → ℝ) := (∀ i, 0 < p i) ∧ ∑ i, p i = 1
def avg (p z : I → ℝ) := ∑ i, p i * z i
def kl (p a : I → ℝ) := ∑ i, p i * Real.log (p i / a i)
def score (a b : I → ℝ) (i : I) := Real.log (b i / a i)
def shift (p q z : I → ℝ) := ∑ i, (p i - q i) * z i
def pearson (p q : I → ℝ) := ∑ i, (p i - q i)^2 / q i
def variance (q z : I → ℝ) := ∑ i, q i * (z i - avg q z)^2

variable {p q a b : I → ℝ}

theorem positive_law (hq : Positive q) : Law q :=
  ⟨fun i => (hq.1 i).le, hq.2⟩

theorem reference_gain (q : I → ℝ) (ha : Positive a) (hb : Positive b) :
    avg q (score a b) = kl q a - kl q b := by
  unfold avg score kl
  rw [← sum_sub_distrib]
  refine sum_congr rfl fun i _ => ?_
  by_cases h : q i = 0
  · simp [h]
  rw [Real.log_div (hb.1 i).ne' (ha.1 i).ne', Real.log_div h (ha.1 i).ne',
    Real.log_div h (hb.1 i).ne']
  ring

theorem difference (p q z : I → ℝ) : avg p z - avg q z = shift p q z := by
  unfold avg shift
  rw [← sum_sub_distrib]
  exact sum_congr rfl fun i _ => (sub_mul (p i) (q i) (z i)).symm

theorem law_shift (p q : I → ℝ) (ha : Positive a) (hb : Positive b) :
    avg p (score a b) = kl q a - kl q b + shift p q (score a b) := by
  rw [← reference_gain q ha hb, ← difference]
  ring

theorem centered (hp : Law p) (hq : Law q) (z : I → ℝ) :
    shift p q z = ∑ i, (p i - q i) * (z i - avg q z) := by
  simp_rw [mul_sub]
  rw [sum_sub_distrib, ← sum_mul, sum_sub_distrib, hp.2, hq.2, sub_self, zero_mul, sub_zero]
  rfl

theorem shift_sq (hp : Law p) (hq : Positive q) (z : I → ℝ) :
    (shift p q z)^2 ≤ pearson p q * variance q z := by
  let f := fun i => (p i - q i) / Real.sqrt (q i)
  let g := fun i => Real.sqrt (q i) * (z i - avg q z)
  have hf : (∑ i, f i ^ 2) = pearson p q := by
    refine sum_congr rfl fun i _ => ?_
    dsimp [f]
    rw [div_pow, Real.sq_sqrt (hq.1 i).le]
  have hg : (∑ i, g i ^ 2) = variance q z := by
    refine sum_congr rfl fun i _ => ?_
    dsimp [g]
    rw [mul_pow, Real.sq_sqrt (hq.1 i).le]
  have hfg : (∑ i, f i * g i) = shift p q z := by
    rw [centered hp (positive_law hq)]
    refine sum_congr rfl fun i _ => ?_
    dsimp [f, g]
    rw [← mul_assoc, div_mul_cancel₀ _ (Real.sqrt_pos.mpr (hq.1 i)).ne']
  have h := sum_mul_sq_le_sq_mul_sq univ f g
  rw [hf, hg, hfg] at h
  exact h

theorem law_shift_bound (hp : Law p) (hq : Positive q) (ha : Positive a) (hb : Positive b) :
    |avg p (score a b) - (kl q a - kl q b)| ≤
      Real.sqrt (pearson p q * variance q (score a b)) := by
  rw [← reference_gain q ha hb, difference, ← Real.sqrt_sq_eq_abs]
  exact Real.sqrt_le_sqrt (shift_sq hp hq _)

theorem reversal_margin (hp : Law p) (hq : Positive q) {z : I → ℝ}
    (margin : 0 < avg q z) (loss : avg p z ≤ 0) :
    (avg q z)^2 ≤ pearson p q * variance q z := by
  apply le_trans _ (shift_sq hp hq z)
  rw [← difference]
  nlinarith [mul_nonpos_of_nonpos_of_nonneg loss margin.le, sq_nonneg (avg p z)]

theorem reversal_requires_shift (hp : Law p) (hq : Positive q) (ha : Positive a)
    (hb : Positive b) (margin : 0 < kl q a - kl q b) (loss : avg p (score a b) ≤ 0) :
    (kl q a - kl q b)^2 ≤ pearson p q * variance q (score a b) := by
  rw [← reference_gain q ha hb] at margin ⊢
  exact reversal_margin hp hq margin loss

def mixture (q p : I → ℝ) (t : ℝ) (i : I) := (1-t)*q i + t*p i

theorem mixture_law (hq : Law q) (hp : Law p) {t : ℝ} (lo : 0 ≤ t) (hi : t ≤ 1) :
    Law (mixture q p t) := by
  constructor
  · exact fun i => add_nonneg (mul_nonneg (sub_nonneg.mpr hi) (hq.1 i)) (mul_nonneg lo (hp.1 i))
  · unfold mixture
    rw [sum_add_distrib, ← mul_sum, ← mul_sum, hq.2, hp.2]
    ring

theorem mixture_mean (q p z : I → ℝ) (t : ℝ) :
    avg (mixture q p t) z = (1-t)*avg q z + t*avg p z := by
  unfold mixture avg
  rw [mul_sum, mul_sum, ← sum_add_distrib]
  exact sum_congr rfl fun i _ => by ring

def crossing (q p z : I → ℝ) := avg q z / (avg q z - avg p z)

theorem reversal_threshold {z : I → ℝ} (win : 0 < avg q z) (loss : avg p z < 0) :
    0 < crossing q p z ∧ crossing q p z < 1 ∧
    avg (mixture q p (crossing q p z)) z = 0 ∧
    ∀ t, (0 < avg (mixture q p t) z ↔ t < crossing q p z) ∧
         (avg (mixture q p t) z < 0 ↔ crossing q p z < t) := by
  have den : 0 < avg q z - avg p z := by linarith
  unfold crossing
  refine ⟨div_pos win den, (div_lt_iff₀ den).mpr (by linarith), ?_, ?_⟩
  · rw [mixture_mean]
    field_simp [den.ne']
    ring
  · intro t
    rw [mixture_mean, lt_div_iff₀ den, div_lt_iff₀ den]
    constructor <;> constructor <;> intro h <;> linarith

section Observation
variable [DecidableEq I]

def point (y : I) (i : I) : ℝ := if i = y then 1 else 0

theorem point_law (y : I) : Law (point y) := by
  constructor
  · intro i
    unfold point
    split <;> simp
  · simp [point]

theorem point_mean (y : I) (z : I → ℝ) : avg (point y) z = z y := by
  simp [avg, point, ite_mul]

theorem point_pearson (y : I) (hq : Positive q) :
    pearson (point y) q = 1 / q y - 1 := by
  have h : pearson (point y) q =
      ∑ i, ((point y i)^2 / q i - 2 * point y i + q i) := by
    refine sum_congr rfl fun i _ => ?_
    field_simp [(hq.1 i).ne']
    ring
  have hs : (∑ i, (point y i)^2 / q i) = 1 / q y := by
    rw [sum_eq_single y]
    · simp [point]
    · intro i _ hi
      simp [point, hi]
    · simp
  rw [h, sum_add_distrib, sum_sub_distrib, ← mul_sum, hs, (point_law y).2, hq.2]
  ring

end Observation

/- A feasible centered tilt attains the bound and ties at minimum Pearson cost. -/
def tilt (q z : I → ℝ) (t : ℝ) (i : I) := q i * (1 - t*(z i - avg q z))

theorem tilt_law (hq : Law q) {z : I → ℝ} {t : ℝ}
    (valid : ∀ i, t * (z i - avg q z) ≤ 1) : Law (tilt q z t) := by
  have hc : (∑ i, q i * (z i - avg q z)) = 0 := by
    simp_rw [mul_sub]
    rw [sum_sub_distrib, ← sum_mul, hq.2, one_mul]
    exact sub_self _
  refine ⟨fun i => mul_nonneg (hq.1 i) (sub_nonneg.mpr (valid i)), ?_⟩
  calc
    _ = ∑ i, (q i - t * (q i * (z i - avg q z))) :=
      sum_congr rfl fun i _ => by unfold tilt; ring
    _ = 1 := by rw [sum_sub_distrib, ← mul_sum, hc, hq.2, mul_zero, sub_zero]

theorem tilt_mean (hq : Law q) {z : I → ℝ} {t : ℝ}
    (valid : ∀ i, t * (z i - avg q z) ≤ 1) :
    avg (tilt q z t) z = avg q z - t * variance q z := by
  have h : shift (tilt q z t) q z = -t * variance q z := by
    rw [centered (tilt_law hq valid) hq, variance, mul_sum]
    exact sum_congr rfl fun i _ => by unfold tilt; ring
  rw [← difference] at h
  linarith

theorem tilt_pearson (hq : Positive q) (z : I → ℝ) (t : ℝ) :
    pearson (tilt q z t) q = t^2 * variance q z := by
  rw [variance, mul_sum]
  refine sum_congr rfl fun i _ => ?_
  unfold tilt
  field_simp [(hq.1 i).ne']
  ring

theorem minimum_tie_cost (hq : Positive q) {z : I → ℝ} (win : 0 < avg q z)
    (var : 0 < variance q z) (valid : ∀ i, avg q z / variance q z * (z i - avg q z) ≤ 1) :
    let w := tilt q z (avg q z / variance q z)
    Law w ∧ avg w z = 0 ∧ pearson w q = (avg q z)^2 / variance q z ∧
      ∀ u, Law u → avg u z ≤ 0 → pearson w q ≤ pearson u q := by
  dsimp only
  have cost : pearson (tilt q z (avg q z / variance q z)) q = (avg q z)^2 / variance q z := by
    rw [tilt_pearson hq]
    field_simp [var.ne']
  refine ⟨tilt_law (positive_law hq) valid, ?_, cost, ?_⟩
  · rw [tilt_mean (positive_law hq) valid, div_mul_cancel₀ _ var.ne', sub_self]
  · intro u hu h
    rw [cost]
    exact (div_le_iff₀ var).mpr (reversal_margin hu hq win h)

#print axioms positive_law
#print axioms reference_gain
#print axioms difference
#print axioms law_shift
#print axioms centered
#print axioms shift_sq
#print axioms law_shift_bound
#print axioms reversal_margin
#print axioms reversal_requires_shift
#print axioms mixture_law
#print axioms mixture_mean
#print axioms reversal_threshold
#print axioms point_law
#print axioms point_mean
#print axioms point_pearson
#print axioms tilt_law
#print axioms tilt_mean
#print axioms tilt_pearson
#print axioms minimum_tie_cost
end
end CueLawShift
