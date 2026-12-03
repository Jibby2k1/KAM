import FixedKeySoftmax

namespace KAM.BoundedFixedKeyWrite

open KAM.RadialRefitTangent KAM.FixedKeyWrite

variable {ι : Type*} [Fintype ι]

noncomputable def scoreVariance (p x : ι → ℝ) : ℝ :=
  ∑ i, p i * (center p x i)^2

theorem score_variance_nonnegative (p x : ι → ℝ) (hp : ∀ i, 0 ≤ p i) :
    0 ≤ scoreVariance p x :=
  Finset.sum_nonneg fun i _ => mul_nonneg (hp i) (sq_nonneg _)

theorem score_variance_bound_centered (p x : ι → ℝ) (K : ℝ)
    (hp : ∀ i, 0 ≤ p i) (mass : ∑ i, p i = 1) (centered : ∀ i, |center p x i| ≤ K) :
    scoreVariance p x ≤ K^2 := by
  unfold scoreVariance
  calc
    _ ≤ ∑ i, p i * K^2 := by
      apply Finset.sum_le_sum
      intro i _
      have h := abs_le.mp (centered i)
      exact mul_le_mul_of_nonneg_left (sq_le_sq' h.1 h.2) (hp i)
    _ = _ := by rw [← Finset.sum_mul, mass, one_mul]

/-- For a fixed enclosing interval the mean-dependent bound precedes the uniform range bound. -/
theorem score_variance_bound_interval (p x : ι → ℝ) (lo hi : ℝ)
    (hp : ∀ i, 0 ≤ p i) (mass : ∑ i, p i = 1)
    (interval : ∀ i, lo ≤ x i ∧ x i ≤ hi) :
    scoreVariance p x ≤ (hi-mean p x)*(mean p x-lo) := by
  have point (i : ι) :
      p i*((hi-x i)*(x i-lo)) =
        p i*((hi-mean p x)*(mean p x-lo)) +
          (hi+lo-2*mean p x)*(p i*center p x i) - p i*(center p x i)^2 := by
    unfold center
    ring
  have nonneg : 0 ≤ ∑ i, p i*((hi-x i)*(x i-lo)) :=
    Finset.sum_nonneg fun i _ =>
      mul_nonneg (hp i) (mul_nonneg (sub_nonneg.mpr (interval i).2) (sub_nonneg.mpr (interval i).1))
  simp_rw [point] at nonneg
  simp only [Finset.sum_sub_distrib,Finset.sum_add_distrib,← Finset.sum_mul,← Finset.mul_sum,
    mass,one_mul] at nonneg
  change 0 ≤ (hi-mean p x)*(mean p x-lo) +
    (hi+lo-2*mean p x)*mean p (center p x)-scoreVariance p x at nonneg
  rw [mean_center p x mass,mul_zero,add_zero] at nonneg
  exact sub_nonneg.mp nonneg

theorem score_variance_bound_range (p x : ι → ℝ) (lo hi : ℝ)
    (hp : ∀ i, 0 ≤ p i) (mass : ∑ i, p i = 1)
    (interval : ∀ i, lo ≤ x i ∧ x i ≤ hi) :
    scoreVariance p x ≤ (hi-lo)^2/4 :=
  (score_variance_bound_interval p x lo hi hp mass interval).trans (by
    nlinarith only [sq_nonneg (mean p x-(hi+lo)/2)])

theorem scalar_diagonal_hessian_bound (p x f : ι → ℝ) (D : ℝ)
    (hp : ∀ i, 0 ≤ p i) (mass : ∑ i, p i = 1)
    (rangeF : ∀ i j, |f i-f j| ≤ D) :
    |thirdWrite p x x f| ≤ D*scoreVariance p x := by
  have centers (i : ι) : |f i-write p f| ≤ D := by
    simpa only [Real.norm_eq_abs] using
      value_center_norm_bound p f D hp mass (fun i j => by simpa only [Real.norm_eq_abs] using rangeF i j) i
  have identity : thirdWrite p x x f = ∑ i, (p i*(center p x i)^2)*(f i-write p f) := by
    unfold thirdWrite
    apply Finset.sum_congr rfl
    intro i _
    simp only [smul_eq_mul]
    ring
  rw [identity]
  calc
    _ ≤ ∑ i, |(p i*(center p x i)^2)*(f i-write p f)| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ i, (p i*(center p x i)^2)*D := by
      apply Finset.sum_le_sum
      intro i _
      have posTerm : 0 ≤ p i*(center p x i)^2 := mul_nonneg (hp i) (sq_nonneg _)
      rw [abs_mul,abs_of_nonneg posTerm]
      exact mul_le_mul_of_nonneg_left (centers i) posTerm
    _ = _ := by rw [← Finset.sum_mul,scoreVariance,mul_comm]

end KAM.BoundedFixedKeyWrite
