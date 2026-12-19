import Tilt
open Real Finset
noncomputable section
namespace Calibration
variable {V I : Type*} [Fintype V] [Fintype I]

def kl (x y : V → ℝ) := ∑ v, x v * log (x v / y v)
def slack (x y : ℝ) := x * log (x / y) - x + y

theorem slack_formula {x y : ℝ} (hx : 0 < x) (hy : 0 < y) :
    slack x y = x * (y / x - 1 - log (y / x)) := by
  rw [slack, log_div hx.ne' hy.ne', log_div hy.ne' hx.ne']
  field_simp
  ring

theorem slack_nonneg {x y : ℝ} (hx : 0 < x) (hy : 0 < y) : 0 ≤ slack x y := by
  rw [slack_formula hx hy]
  exact mul_nonneg hx.le (sub_nonneg.mpr (log_le_sub_one_of_pos (div_pos hy hx)))

theorem slack_eq {x y : ℝ} (hx : 0 < x) (hy : 0 < y) (h : slack x y = 0) : x = y := by
  by_contra hn
  have hne : y / x ≠ 1 := fun he => hn ((div_eq_one_iff_eq hx.ne').mp he).symm
  rw [slack_formula hx hy] at h
  exact (mul_pos hx (sub_pos.mpr (log_lt_sub_one_of_pos (div_pos hy hx) hne))).ne' h

theorem kl_sum {x y : V → ℝ} (hx : ∑ v, x v = 1) (hy : ∑ v, y v = 1) :
    kl x y = ∑ v, slack (x v) (y v) := by
  simp only [kl, slack, sum_add_distrib, sum_sub_distrib, hx, hy]
  ring

variable [Nonempty V] {p : V → ℝ}

theorem row_nonneg (hp : ∀ v, 0 < p v) (b c : V → ℝ) :
    0 ≤ kl (tilt p b) (tilt p c) := by
  rw [kl_sum (tilt_sum hp b) (tilt_sum hp c)]
  exact sum_nonneg (fun v _ => slack_nonneg (tilt_pos hp b v) (tilt_pos hp c v))

theorem row_eq (hp : ∀ v, 0 < p v) (b c : V → ℝ) :
    kl (tilt p b) (tilt p c) = 0 ↔ ∃ k : ℝ, ∀ v, c v = b v + k := by
  constructor
  · intro he
    rw [kl_sum (tilt_sum hp b) (tilt_sum hp c),
      sum_eq_zero_iff_of_nonneg
        (fun v _ => slack_nonneg (tilt_pos hp b v) (tilt_pos hp c v))] at he
    refine ⟨log (mass p c) - log (mass p b), fun v => ?_⟩
    have hlog := congrArg log
      (slack_eq (tilt_pos hp b v) (tilt_pos hp c v) (he v (mem_univ v)))
    rw [tilt_log hp, tilt_log hp] at hlog
    linarith
  · rintro ⟨k, hk⟩
    rw [funext hk, tilt_shift]
    unfold kl
    exact sum_eq_zero (fun v _ => by rw [div_self (tilt_pos hp b v).ne', log_one, mul_zero])

theorem row_kl (hp : ∀ v, 0 < p v) (b c : V → ℝ) :
    kl (tilt p b) (tilt p c) =
      (log (mass p c) - log (mass p b)) - pair (tilt p b) (c - b) := by
  have h (v : V) : tilt p b v * log (tilt p b v / tilt p c v) =
      tilt p b v * (log (mass p c) - log (mass p b)) - tilt p b v * (c - b) v := by
    rw [log_div (tilt_pos hp b v).ne' (tilt_pos hp c v).ne', tilt_log hp, tilt_log hp,
      Pi.sub_apply]
    ring
  simp only [kl, h, sum_sub_distrib, ← sum_mul, tilt_sum hp, one_mul, pair]

variable {P : I → V → ℝ}
def meanKL (P : I → V → ℝ) (b c : V → ℝ) :=
  avg (fun i => kl (tilt (P i) b) (tilt (P i) c))

theorem mean_nonneg (hp : ∀ i v, 0 < P i v) (b c : V → ℝ) :
    0 ≤ meanKL P b c :=
  avg_nonneg _ (fun i => row_nonneg (hp i) b c)

theorem mean_zero [Nonempty I] (hp : ∀ i v, 0 < P i v) (b c : V → ℝ) :
    meanKL P b c = 0 ↔ ∃ k : ℝ, ∀ v, c v = b v + k := by
  rw [meanKL, avg_zero _ (fun i => row_nonneg (hp i) b c)]
  obtain ⟨i⟩ := ‹Nonempty I›
  exact ⟨fun h => (row_eq (hp i) b c).mp (h i), fun h j => (row_eq (hp j) b c).mpr h⟩

theorem excess (hp : ∀ i v, 0 < P i v) (t b c : V → ℝ) :
    objective P t c - objective P t b =
      meanKL P b c + pair (fitted P b - t) (c - b) := by
  have hh : meanKL P b c =
      (avg (fun i => log (mass (P i) c)) - avg (fun i => log (mass (P i) b))) -
        pair (fitted P b) (c - b) := by
    simp only [meanKL, row_kl (hp _), avg_sub, avg_pair, fitted]
  rw [hh]
  simp only [objective, pair, Pi.sub_apply, sub_mul, mul_sub, sum_sub_distrib]
  ring

theorem exact_excess (hp : ∀ i v, 0 < P i v) {t b : V → ℝ} (h : fitted P b = t)
    (c : V → ℝ) : objective P t c - objective P t b = meanKL P b c := by
  rw [excess hp, h]
  simp [pair]

theorem minimal (hp : ∀ i v, 0 < P i v) {t b : V → ℝ} (h : fitted P b = t)
    (c : V → ℝ) : objective P t b ≤ objective P t c := by
  rw [← sub_nonneg, exact_excess hp h]
  exact mean_nonneg hp b c

theorem optimal_equal [Nonempty I] (hp : ∀ i v, 0 < P i v) {t b : V → ℝ}
    (h : fitted P b = t) (c : V → ℝ) :
    objective P t c = objective P t b ↔ ∃ k : ℝ, ∀ v, c v = b v + k := by
  rw [← sub_eq_zero, exact_excess hp h, mean_zero hp]

end Calibration
#print axioms Calibration.slack_formula
#print axioms Calibration.slack_nonneg
#print axioms Calibration.slack_eq
#print axioms Calibration.kl_sum
#print axioms Calibration.row_nonneg
#print axioms Calibration.row_eq
#print axioms Calibration.row_kl
#print axioms Calibration.mean_nonneg
#print axioms Calibration.mean_zero
#print axioms Calibration.excess
#print axioms Calibration.exact_excess
#print axioms Calibration.minimal
#print axioms Calibration.optimal_equal
