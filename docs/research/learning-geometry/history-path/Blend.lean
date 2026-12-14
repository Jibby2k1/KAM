import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp

namespace Blend
open Real Finset
noncomputable section

def gain (t r : ℝ) := log (1 + t * (r - 1))

theorem eligible {m p : ℝ} (hm : 0 < m) (hp : 0 < p) (q t : ℝ) :
    log ((m * ((1-t)*p + t*q)) / (m*p)) = gain t (q/p) := by
  unfold gain
  congr 1
  field_simp
  ring

theorem familiar (t : ℝ) : gain t 1 = 0 := by simp [gain]

theorem factorPos {t r : ℝ} (ht : 0 ≤ t) (ht1 : t < 1) (hr : 0 ≤ r) :
    0 < 1 + t * (r - 1) := by nlinarith [mul_nonneg ht hr]

theorem floorGain {t r : ℝ} (ht : 0 ≤ t) (ht1 : t < 1) (hr : 0 ≤ r) :
    log (1 - t) ≤ gain t r := by
  exact log_le_log (by linarith) (by nlinarith [mul_nonneg ht hr])

theorem eighth {r : ℝ} (hr : 0 ≤ r) :
    log (7/8) ≤ gain (1/8) r := by
  convert floorGain (t := 1/8) (by norm_num) (by norm_num) hr using 2
  norm_num

theorem threshold {t r : ℝ} (ht : 0 < t) (ht1 : t < 1) (hr : 0 ≤ r) (u : ℝ) :
    u < gain t r ↔ 1 + (exp u - 1) / t < r := by
  rw [gain, ← exp_lt_exp, exp_log (factorPos ht.le ht1 hr)]
  rw [add_comm (1 : ℝ) ((exp u - 1)/t), ← lt_sub_iff_add_lt, div_lt_iff₀ ht]
  constructor <;> intro h <;> nlinarith

theorem positive {t r : ℝ} (ht : 0 < t) (ht1 : t < 1) (hr : 0 ≤ r) :
    0 < gain t r ↔ 1 < r := by simpa using threshold ht ht1 hr 0

theorem negative {t r : ℝ} (ht : 0 < t) (ht1 : t < 1) (hr : 0 ≤ r) :
    gain t r < 0 ↔ r < 1 := by
  rw [gain, ← exp_lt_exp, exp_log (factorPos ht.le ht1 hr), exp_zero]
  constructor
  · intro h
    by_contra! he
    nlinarith [mul_nonneg ht.le (sub_nonneg.mpr he)]
  · intro h
    nlinarith [mul_neg_of_pos_of_neg ht (sub_neg.mpr h)]

theorem eighthThreshold {r : ℝ} (hr : 0 ≤ r) (u : ℝ) :
    u < gain (1/8) r ↔ 8 * exp u - 7 < r := by
  rw [threshold (by norm_num) (by norm_num) hr]
  ring_nf

theorem tangent {t r : ℝ} (ht : 0 ≤ t) (ht1 : t < 1) (hr : 0 ≤ r) :
    gain t r ≤ t * (r - 1) := by
  unfold gain
  linarith [log_le_sub_one_of_pos (factorPos ht ht1 hr)]

theorem lower {t r : ℝ} (ht : 0 ≤ t) (ht1 : t ≤ 1/2) (hr : 0 ≤ r) :
    t * (r - 1) - 2 * t^2 * (r - 1)^2 ≤ gain t r := by
  let x := 1 + t * (r - 1)
  have hx : 1/2 ≤ x := by unfold x; nlinarith [mul_nonneg ht hr]
  have h0 : 0 < x := by linarith
  have h := log_le_sub_one_of_pos (inv_pos.mpr h0)
  rw [log_inv] at h
  have hl : 1 - x⁻¹ ≤ log x := by linarith
  apply le_trans _ hl
  have eq : 1 - x⁻¹ = (x - 1) / x := by field_simp
  rw [eq, le_div_iff₀ h0]
  have k := mul_nonneg (sq_nonneg (x-1)) (show 0 ≤ 2*x-1 by linarith)
  unfold x at *
  nlinarith only [k]

variable {ι : Type*} [Fintype ι]
def total (r : ι → ℝ) (t : ℝ) := ∑ i, gain t (r i)
def slope (r : ι → ℝ) := ∑ i, (r i - 1)
def energy (r : ι → ℝ) := ∑ i, (r i - 1)^2

theorem totalUpper {r : ι → ℝ} (hr : ∀ i, 0 ≤ r i) {t : ℝ} (ht : 0 ≤ t) (ht1 : t < 1) :
    total r t ≤ t * slope r := by
  rw [total, slope, mul_sum]
  exact sum_le_sum (fun i _ => tangent ht ht1 (hr i))

theorem totalLower {r : ι → ℝ} (hr : ∀ i, 0 ≤ r i) {t : ℝ} (ht : 0 ≤ t) (ht1 : t ≤ 1/2) :
    t * slope r - 2 * t^2 * energy r ≤ total r t := by
  rw [total, slope, energy, mul_sum, mul_sum, ← sum_sub_distrib]
  exact sum_le_sum (fun i _ => lower ht ht1 (hr i))

theorem canImprove {r : ι → ℝ} (hr : ∀ i, 0 ≤ r i) :
    (∃ t : ℝ, 0 < t ∧ t < 1 ∧ 0 < total r t) ↔ 0 < slope r := by
  constructor
  · rintro ⟨t, ht, ht1, hg⟩
    by_contra! h
    exact (not_lt_of_ge ((totalUpper hr ht.le ht1).trans (mul_nonpos_of_nonneg_of_nonpos ht.le h))) hg
  · intro hs
    have he : 0 ≤ energy r := sum_nonneg (fun i _ => sq_nonneg _)
    let t := min (1/2 : ℝ) (slope r / (4 * (energy r + 1)))
    have hden : 0 < 4 * (energy r + 1) := by linarith
    have ht : 0 < t := lt_min (by norm_num) (div_pos hs hden)
    have ht1 : t ≤ 1/2 := min_le_left _ _
    have hh : t * (4 * (energy r + 1)) ≤ slope r :=
      (le_div_iff₀ hden).mp (min_le_right _ _)
    refine ⟨t, ht, by linarith, lt_of_lt_of_le ?_ (totalLower hr ht.le ht1)⟩
    have hpos : 0 < slope r - 2*t*energy r := by nlinarith [mul_nonneg ht.le he]
    nlinarith [mul_pos ht hpos]


theorem meanBound {r a : ι → ℝ} (hr : ∀ i, 0 ≤ r i) (ha : ∀ i, 0 ≤ a i)
    (hn : ∑ i, a i = 1) {t : ℝ} (ht : 0 ≤ t) (ht1 : t < 1) :
    ∑ i, a i * gain t (r i) ≤ gain t (∑ i, a i * r i) := by
  let v := 1 + t * ((∑ i, a i * r i) - 1)
  have hv : 0 < v := factorPos ht ht1 (sum_nonneg (fun i _ => mul_nonneg (ha i) (hr i)))
  have h : ∀ i, a i * gain t (r i) - a i * log v ≤
      a i * ((1 + t * (r i - 1)) / v - 1) := by
    intro i
    rw [← mul_sub, gain, ← log_div (factorPos ht ht1 (hr i)).ne' hv.ne']
    exact mul_le_mul_of_nonneg_left (log_le_sub_one_of_pos (div_pos (factorPos ht ht1 (hr i)) hv)) (ha i)
  have hh := sum_le_sum (s := univ) (fun i _ => h i)
  rw [sum_sub_distrib, ← sum_mul, hn, one_mul] at hh
  have eq : ∑ i, a i * ((1 + t * (r i - 1)) / v - 1) = 0 := by
    have hid (i : ι) : a i * ((1 + t * (r i - 1)) / v - 1) =
        (a i + t * (a i * r i - a i)) / v - a i := by ring
    simp_rw [hid, div_eq_mul_inv]
    rw [sum_sub_distrib, ← sum_mul, ← div_eq_mul_inv, sum_add_distrib, ← mul_sum, sum_sub_distrib, hn]
    exact sub_eq_zero.mpr (div_self hv.ne')
  rw [eq] at hh
  exact sub_nonpos.mp hh

end
end Blend
#print axioms Blend.eligible
#print axioms Blend.familiar
#print axioms Blend.factorPos
#print axioms Blend.floorGain
#print axioms Blend.eighth
#print axioms Blend.threshold
#print axioms Blend.positive
#print axioms Blend.negative
#print axioms Blend.eighthThreshold
#print axioms Blend.tangent
#print axioms Blend.lower
#print axioms Blend.totalUpper
#print axioms Blend.totalLower
#print axioms Blend.canImprove
#print axioms Blend.meanBound
