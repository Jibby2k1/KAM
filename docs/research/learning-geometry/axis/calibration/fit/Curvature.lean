import Motion
open Real Finset
noncomputable section
namespace Calibration
variable {V I : Type*} [Fintype V] [Fintype I]

def variance (q d : V → ℝ) := ∑ v, q v * (d v - pair q d)^2
def curvature (P : I → V → ℝ) (b d : V → ℝ) :=
  avg (fun i => variance (tilt (P i) b) d)

theorem weighted_center {q : V → ℝ} (hq : ∑ v, q v = 1) (d : V → ℝ) :
    ∑ v, q v * (d v - pair q d) = 0 := by
  simp only [mul_sub, sum_sub_distrib, ← Finset.sum_mul, hq, one_mul, pair, sub_self]

theorem variance_center {q : V → ℝ} (hq : ∑ v, q v = 1) (d : V → ℝ) :
    ∑ v, q v * (d v - pair q d) * d v = variance q d := by
  have h (v : V) : q v * (d v - pair q d) * d v =
      q v * (d v - pair q d)^2 + q v * (d v - pair q d) * pair q d := by ring
  simp only [h, sum_add_distrib, ← Finset.sum_mul, weighted_center hq,
    zero_mul, add_zero, variance]

theorem variance_nonneg {q : V → ℝ} (hq : ∀ v, 0 < q v) (d : V → ℝ) :
    0 ≤ variance q d :=
  sum_nonneg (fun v _ => mul_nonneg (hq v).le (sq_nonneg _))

theorem variance_zero {q : V → ℝ} (hq : ∀ v, 0 < q v) (hs : ∑ v, q v = 1) (d : V → ℝ) :
    variance q d = 0 ↔ ∃ k : ℝ, ∀ v, d v = k := by
  constructor
  · intro h
    rw [variance, sum_eq_zero_iff_of_nonneg
      (fun v _ => mul_nonneg (hq v).le (sq_nonneg _))] at h
    refine ⟨pair q d, fun v => ?_⟩
    have he := (mul_eq_zero.mp (h v (mem_univ v))).resolve_left (hq v).ne'
    exact sub_eq_zero.mp (sq_eq_zero_iff.mp he)
  · rintro ⟨k, hk⟩
    rw [funext hk]
    simp [variance, pair, ← Finset.sum_mul, hs]

variable [Nonempty V] {p : V → ℝ}

theorem tilt_deriv (hp : ∀ v, 0 < p v) (b d : V → ℝ) (x : ℝ) (v : V) :
    HasDerivAt (fun y => tilt p (path b d y) v)
      (tilt p (path b d x) v * (d v - pair (tilt p (path b d x)) d)) x := by
  have hn := (mass_pos hp (path b d x)).ne'
  refine ((weighted_deriv p b d x v).fun_div (mass_deriv hp b d x) hn).congr_deriv ?_
  unfold tilt
  field_simp

theorem mean_deriv (hp : ∀ v, 0 < p v) (b d : V → ℝ) (x : ℝ) :
    HasDerivAt (fun y => pair (tilt p (path b d y)) d)
      (variance (tilt p (path b d x)) d) x := by
  rw [← variance_center (tilt_sum hp (path b d x))]
  exact HasDerivAt.fun_sum (u := univ) (fun v _ => (tilt_deriv hp b d x v).mul_const (d v))

variable {P : I → V → ℝ}

theorem second_deriv (hp : ∀ i v, 0 < P i v) (t b d : V → ℝ) (x : ℝ) :
    HasDerivAt (deriv (fun y => objective P t (path b d y)))
      (curvature P (path b d x) d) x := by
  have he : deriv (fun y => objective P t (path b d y)) =
      fun z => avg (fun i => pair (tilt (P i) (path b d z)) d) - pair t d := by
    funext z
    rw [(objective_deriv hp t b d z).deriv, avg_pair (fun i => tilt (P i) (path b d z))]
    simp only [fitted, pair, Pi.sub_apply, sub_mul, sum_sub_distrib]
  rw [he]
  exact (avg_deriv (fun i => mean_deriv (hp i) b d x)).sub_const (pair t d)

theorem curvature_nonneg (hp : ∀ i v, 0 < P i v) (b d : V → ℝ) :
    0 ≤ curvature P b d :=
  avg_nonneg _ (fun i => variance_nonneg (tilt_pos (hp i) b) d)

theorem curvature_zero [Nonempty I] (hp : ∀ i v, 0 < P i v) (b d : V → ℝ) :
    curvature P b d = 0 ↔ ∃ k : ℝ, ∀ v, d v = k := by
  rw [curvature, avg_zero _ (fun i => variance_nonneg (tilt_pos (hp i) b) d)]
  obtain ⟨i⟩ := ‹Nonempty I›
  have he (j : I) := variance_zero (tilt_pos (hp j) b) (tilt_sum (hp j) b) d
  exact ⟨fun h => (he i).mp (h i), fun h j => (he j).mpr h⟩

end Calibration
#print axioms Calibration.weighted_center
#print axioms Calibration.variance_center
#print axioms Calibration.variance_nonneg
#print axioms Calibration.variance_zero
#print axioms Calibration.tilt_deriv
#print axioms Calibration.mean_deriv
#print axioms Calibration.second_deriv
#print axioms Calibration.curvature_nonneg
#print axioms Calibration.curvature_zero
