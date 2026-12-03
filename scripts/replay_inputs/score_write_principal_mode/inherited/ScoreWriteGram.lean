import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Data.Real.Sqrt
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

namespace KAM.ScoreWriteGram

open scoped BigOperators

variable {I D : Type*} [Fintype I] [Fintype D]

noncomputable def mean (p f : I → ℝ) : ℝ := ∑ i, p i * f i

noncomputable def pair (p f g : I → ℝ) : ℝ := ∑ i, p i * f i * g i

noncomputable def euclidean (u v : D → ℝ) : ℝ := ∑ j, u j * v j

noncomputable def center (p : I → ℝ) (v : I → D → ℝ) (i : I) (j : D) : ℝ :=
  v i j - mean p (fun k => v k j)

noncomputable def scoreToWrite (p : I → ℝ) (v : I → D → ℝ) (h : I → ℝ) (j : D) : ℝ :=
  pair p (fun i => v i j) h

noncomputable def writeAdjoint (v : I → D → ℝ) (u : D → ℝ) (i : I) : ℝ :=
  euclidean (v i) u

noncomputable def gram (p : I → ℝ) (v : I → D → ℝ) (j k : D) : ℝ :=
  pair p (fun i => v i j) (fun i => v i k)

theorem pair_symm (p f g : I → ℝ) : pair p f g = pair p g f := by
  unfold pair
  refine Finset.sum_congr rfl (fun i _ => ?_)
  ring

omit [Fintype D] in
theorem center_zero_mean (p : I → ℝ) (v : I → D → ℝ)
    (hp : ∑ i, p i = 1) (j : D) : mean p (fun i => center p v i j) = 0 := by
  unfold center
  simp only [mean, mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, hp, one_mul, sub_self]

omit [Fintype D] in
theorem write_uses_centered_values (p h : I → ℝ) (v : I → D → ℝ)
    (hh : mean p h = 0) (j : D) :
    scoreToWrite p (center p v) h j = scoreToWrite p v h j := by
  simp only [scoreToWrite, pair, center, mul_sub, sub_mul, Finset.sum_sub_distrib]
  suffices hz : (∑ i, p i * mean p (fun k => v k j) * h i) = 0 by rw [hz, sub_zero]
  calc
    (∑ i, p i * mean p (fun k => v k j) * h i) =
        ∑ i, mean p (fun k => v k j) * (p i * h i) := by
      apply Finset.sum_congr rfl
      intro i _
      ring
    _ = 0 := by rw [← Finset.mul_sum, ← mean, hh, mul_zero]

theorem adjoint_identity (p h : I → ℝ) (v : I → D → ℝ) (u : D → ℝ) :
    euclidean (scoreToWrite p v h) u = pair p (writeAdjoint v u) h := by
  simp only [euclidean, scoreToWrite, pair, writeAdjoint]
  simp_rw [Finset.sum_mul, Finset.mul_sum, Finset.sum_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl (fun i _ => Finset.sum_congr rfl (fun j _ => ?_))
  ring

theorem gram_action (p : I → ℝ) (v : I → D → ℝ) (u : D → ℝ) (j : D) :
    scoreToWrite p v (writeAdjoint v u) j = ∑ k, gram p v j k * u k := by
  simp only [scoreToWrite, writeAdjoint, euclidean, gram, pair]
  simp_rw [Finset.mul_sum, Finset.sum_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl (fun k _ => Finset.sum_congr rfl (fun i _ => ?_))
  ring

omit [Fintype D] in
theorem gram_is_covariance (p : I → ℝ) (v : I → D → ℝ)
    (hp : ∑ i, p i = 1) (j k : D) :
    gram p (center p v) j k =
      mean p (fun i => v i j * v i k) -
        mean p (fun i => v i j) * mean p (fun i => v i k) := by
  let a := mean p (fun i => v i j)
  let b := mean p (fun i => v i k)
  calc
    gram p (center p v) j k =
        ∑ i, (p i * (v i j * v i k) - a * (p i * v i k) -
          b * (p i * v i j) + (a * b) * p i) := by
      unfold gram pair center
      apply Finset.sum_congr rfl
      intro i _
      dsimp [a, b]
      ring
    _ = mean p (fun i => v i j * v i k) - a * b := by
      simp only [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, hp, mul_one]
      change mean p (fun i => v i j * v i k) - a * b - b * a + a * b =
        mean p (fun i => v i j * v i k) - a * b
      ring

theorem adjoint_pair_is_gram (p : I → ℝ) (v : I → D → ℝ) (u w : D → ℝ) :
    pair p (writeAdjoint v w) (writeAdjoint v u) =
      ∑ j, (∑ k, gram p v j k * u k) * w j := by
  rw [← adjoint_identity p (writeAdjoint v u) v w]
  simp only [euclidean, gram_action]

theorem gram_positive_semidefinite (p : I → ℝ) (v : I → D → ℝ) (u : D → ℝ)
    (hp : ∀ i, 0 ≤ p i) :
    0 ≤ ∑ j, (∑ k, gram p v j k * u k) * u j := by
  rw [← adjoint_pair_is_gram]
  apply Finset.sum_nonneg
  intro i _
  change 0 ≤ p i * writeAdjoint v u i * writeAdjoint v u i
  rw [mul_assoc]
  exact mul_nonneg (hp i) (mul_self_nonneg _)

omit [Fintype D] in
theorem restricted_write_uses_residual (p h : I → ℝ) (a r : I → D → ℝ)
    (orth : ∀ j, pair p (fun i => a i j) h = 0) (j : D) :
    scoreToWrite p (fun i k => a i k + r i k) h j = scoreToWrite p r h j := by
  simp only [scoreToWrite, pair, mul_add, add_mul, Finset.sum_add_distrib]
  rw [show (∑ i, p i * a i j * h i) = 0 from orth j, zero_add]

theorem restricted_adjoint_is_orthogonal (p h : I → ℝ) (r : I → D → ℝ) (u : D → ℝ)
    (orth : ∀ j, pair p (fun i => r i j) h = 0) :
    pair p (writeAdjoint r u) h = 0 := by
  rw [← adjoint_identity]
  simp [euclidean, scoreToWrite, orth]

omit [Fintype D] in
theorem orthogonal_gram_decomposition (p : I → ℝ) (a r : I → D → ℝ)
    (orth : ∀ j k, pair p (fun i => a i j) (fun i => r i k) = 0) (j k : D) :
    gram p (fun i l => a i l + r i l) j k = gram p a j k + gram p r j k := by
  calc
    gram p (fun i l => a i l + r i l) j k =
        gram p a j k + pair p (fun i => a i j) (fun i => r i k) +
          pair p (fun i => a i k) (fun i => r i j) + gram p r j k := by
      simp only [gram, pair, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl (fun i _ => ?_)
      ring
    _ = gram p a j k + gram p r j k := by rw [orth j k, orth k j, add_zero, add_zero]

theorem restricted_gram_action (p : I → ℝ) (a r : I → D → ℝ) (u : D → ℝ)
    (orth : ∀ j k, pair p (fun i => a i j) (fun i => r i k) = 0) (j : D) :
    scoreToWrite p (fun i k => a i k + r i k) (writeAdjoint r u) j =
      ∑ k, gram p r j k * u k := by
  have cross' (l : D) : pair p (fun i => a i l) (writeAdjoint r u) = 0 := by
    rw [pair_symm]
    exact restricted_adjoint_is_orthogonal p (fun i => a i l) r u (fun k => by
      rw [pair_symm]
      exact orth l k)
  rw [restricted_write_uses_residual p (writeAdjoint r u) a r cross', gram_action]

theorem weighted_pair_whitening (p f g : I → ℝ) (hp : ∀ i, 0 ≤ p i) :
    pair p f g = ∑ i, (Real.sqrt (p i) * f i) * (Real.sqrt (p i) * g i) := by
  unfold pair
  refine Finset.sum_congr rfl (fun i _ => ?_)
  calc
    p i * f i * g i = Real.sqrt (p i) ^ 2 * f i * g i := by rw [Real.sq_sqrt (hp i)]
    _ = _ := by ring

theorem linear_output_commutes {E : Type*} (p h : I → ℝ) (v : I → D → ℝ)
    (L : E → D → ℝ) (j : E) :
    scoreToWrite p (fun i l => ∑ k, L l k * v i k) h j =
      ∑ k, L j k * scoreToWrite p v h k := by
  simp only [scoreToWrite, pair]
  simp_rw [Finset.mul_sum, Finset.sum_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl (fun k _ => Finset.sum_congr rfl (fun i _ => ?_))
  ring

theorem linear_output_gram_congruence {E : Type*} (p : I → ℝ) (v : I → D → ℝ)
    (L : E → D → ℝ) (j l : E) :
    gram p (fun i e => ∑ k, L e k * v i k) j l =
      ∑ k, ∑ m, L j k * gram p v k m * L l m := by
  let projected : I → E → ℝ := fun i e => ∑ k, L e k * v i k
  change scoreToWrite p projected (fun i => projected i l) j = _
  rw [linear_output_commutes p (fun i => projected i l) v L j]
  refine Finset.sum_congr rfl (fun k _ => ?_)
  have right : scoreToWrite p v (fun i => projected i l) k =
      scoreToWrite p projected (fun i => v i k) l := pair_symm _ _ _
  rw [right, linear_output_commutes p (fun i => v i k) v L l, Finset.mul_sum]
  refine Finset.sum_congr rfl (fun m _ => ?_)
  change L j k * (L l m * pair p (fun i => v i m) (fun i => v i k)) =
    L j k * pair p (fun i => v i k) (fun i => v i m) * L l m
  rw [pair_symm p (fun i => v i m) (fun i => v i k)]
  ring

noncomputable def tiltMass (p h : I → ℝ) (t : ℝ) : ℝ :=
  mean p (fun i => Real.exp (t * h i))

noncomputable def tiltWrite (p h : I → ℝ) (v : I → D → ℝ) (t : ℝ) (j : D) : ℝ :=
  mean p (fun i => v i j * Real.exp (t * h i)) / tiltMass p h t

noncomputable def expRemainder (h : I → ℝ) (t : ℝ) (i : I) : ℝ :=
  Real.exp (t * h i) - 1 - t * h i

theorem tilt_mass_positive (p h : I → ℝ) (t : ℝ)
    (nonnegative : ∀ i, 0 ≤ p i) (normal : ∑ i, p i = 1) :
    0 < tiltMass p h t := by
  have somePositive : ∃ i, 0 < p i := by
    by_contra! bad
    have bound : ∑ i, p i ≤ 0 := Finset.sum_nonpos (fun i _ => bad i)
    rw [normal] at bound
    norm_num at bound
  obtain ⟨i, hi⟩ := somePositive
  unfold tiltMass mean
  refine Finset.sum_pos' (fun k _ => mul_nonneg (nonnegative k) (Real.exp_pos _).le) ?_
  exact ⟨i, Finset.mem_univ i, mul_pos hi (Real.exp_pos _)⟩

omit [Fintype D] in
theorem finite_tilt_remainder (p h : I → ℝ) (v : I → D → ℝ) (t : ℝ) (j : D)
    (nonnegative : ∀ i, 0 ≤ p i) (normal : ∑ i, p i = 1) :
    tiltWrite p h v t j - mean p (fun i => v i j) - t * scoreToWrite p (center p v) h j =
      scoreToWrite p (center p v) (expRemainder h t) j / tiltMass p h t +
        (t / tiltMass p h t - t) * scoreToWrite p (center p v) h j := by
  let μ := mean p (fun i => v i j)
  let Z := tiltMass p h t
  let N := mean p (fun i => v i j * Real.exp (t * h i))
  let W := scoreToWrite p (center p v) h j
  let R := scoreToWrite p (center p v) (expRemainder h t) j
  have hZ : Z ≠ 0 := ne_of_gt (tilt_mass_positive p h t nonnegative normal)
  have h₁ : N - μ * Z = mean p (fun i => center p v i j * Real.exp (t * h i)) := by
    change (∑ i, p i * (v i j * Real.exp (t * h i))) - μ * (∑ i, p i * Real.exp (t * h i)) = _
    rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
    unfold mean
    refine Finset.sum_congr rfl (fun i _ => ?_)
    unfold center μ
    ring
  have h₂ : mean p (fun i => center p v i j * Real.exp (t * h i)) =
      mean p (fun i => center p v i j) + t * W + R := by
    change (∑ i, p i * (center p v i j * Real.exp (t * h i))) = (∑ i, p i * center p v i j) +
      t * (∑ i, p i * center p v i j * h i) + (∑ i, p i * center p v i j * expRemainder h t i)
    rw [Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl (fun i _ => ?_)
    unfold expRemainder
    ring
  rw [center_zero_mean p v normal j, zero_add] at h₂
  rw [h₂] at h₁
  change N / Z - μ - t * W = R / Z + (t / Z - t) * W
  have numerator : N = μ * Z + t * W + R := by
    calc
      N = μ * Z + (N - μ * Z) := by ring
      _ = μ * Z + t * W + R := by rw [h₁]; ring
  rw [numerator]
  field_simp
  ring

private theorem tilt_numerator_derivative (p h g : I → ℝ) (t : ℝ) :
    HasDerivAt (fun x => mean p (fun i => g i * Real.exp (x * h i)))
      (∑ i, p i * g i * h i * Real.exp (t * h i)) t := by
  have each (i : I) : HasDerivAt (fun x => p i * (g i * Real.exp (x * h i)))
      (p i * g i * h i * Real.exp (t * h i)) t := by
    have affine : HasDerivAt (fun x : ℝ => x * h i) (h i) t := by
      simpa only [id_eq, one_mul] using (hasDerivAt_id t).mul_const (h i)
    convert (affine.exp.const_mul (g i)).const_mul (p i) using 1
    ring
  convert HasDerivAt.sum (u := Finset.univ) (fun i _ => each i) using 1
  funext x
  simp only [mean, Finset.sum_apply]

omit [Fintype D] in
theorem tilt_write_derivative_at_zero (p h : I → ℝ) (v : I → D → ℝ) (j : D)
    (normal : ∑ i, p i = 1) :
    HasDerivAt (fun t => tiltWrite p h v t j) (scoreToWrite p (center p v) h j) 0 := by
  have num : HasDerivAt (fun t => mean p (fun i => v i j * Real.exp (t * h i)))
      (scoreToWrite p v h j) 0 := by
    simpa only [zero_mul, Real.exp_zero, mul_one, scoreToWrite, pair]
      using tilt_numerator_derivative p h (fun i => v i j) 0
  have den : HasDerivAt (tiltMass p h) (mean p h) 0 := by
    simpa only [zero_mul, Real.exp_zero, mul_one, one_mul, tiltMass, mean]
      using tilt_numerator_derivative p h (fun _ => 1) 0
  have dz : tiltMass p h 0 = 1 := by
    simpa only [tiltMass, mean, zero_mul, Real.exp_zero, mul_one] using normal
  have nz : tiltMass p h 0 ≠ 0 := by rw [dz]; exact one_ne_zero
  convert num.div den nz using 1
  rw [dz]
  simp only [zero_mul, Real.exp_zero, mul_one, one_pow, div_one,
    scoreToWrite, pair, center, mul_sub, sub_mul, Finset.sum_sub_distrib]
  congr 1
  rw [show mean p h = ∑ i, p i * h i from rfl, Finset.mul_sum]
  refine Finset.sum_congr rfl (fun i _ => ?_)
  ring

end KAM.ScoreWriteGram
