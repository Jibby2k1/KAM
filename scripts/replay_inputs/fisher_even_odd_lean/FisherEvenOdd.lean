import ConditionalRouteFisher
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.NormNum

/-! Exact finite endpoint arithmetic at one fixed probability vector. -/

namespace KAM.FisherEvenOdd

open scoped BigOperators

variable {C : Type*} [Fintype C]

noncomputable def weightedMean (p x : C → ℝ) : ℝ := ∑ i, p i * x i

noncomputable def center (p x : C → ℝ) (i : C) : ℝ := x i - weightedMean p x

noncomputable abbrev variance (p x : C → ℝ) : ℝ :=
  KAM.ConditionalRouteFisher.centeredQuadratic p x

noncomputable def midpoint (plus minus : C → ℝ) (i : C) : ℝ := (plus i + minus i) / 2

noncomputable def oddPart (plus minus : C → ℝ) (i : C) : ℝ := (plus i - minus i) / 2

noncomputable def radiusScale (x : C → ℝ) (t : ℝ) (i : C) : ℝ := x i / t

noncomputable def symmetricRate (p plus minus : C → ℝ) (t : ℝ) : ℝ :=
  (variance p (radiusScale plus t) + variance p (radiusScale minus t)) / 2

noncomputable def midpointRate (p plus minus : C → ℝ) (t : ℝ) : ℝ :=
  variance p (radiusScale (midpoint plus minus) t)

noncomputable def centralRate (p plus minus : C → ℝ) (t : ℝ) : ℝ :=
  variance p (radiusScale (oddPart plus minus) t)

private theorem weightedMean_affine (p x y : C → ℝ) (a b : ℝ) :
    weightedMean p (fun i => a * x i + b * y i) =
      a * weightedMean p x + b * weightedMean p y := by
  unfold weightedMean
  simp only [mul_add, Finset.sum_add_distrib, Finset.mul_sum]
  congr 1 <;> apply Finset.sum_congr rfl <;> intro i _ <;> ring

private theorem center_affine (p x y : C → ℝ) (a b : ℝ) (i : C) :
    center p (fun j => a * x j + b * y j) i = a * center p x i + b * center p y i := by
  unfold center
  rw [weightedMean_affine]
  ring

private theorem centered_form (p x : C → ℝ) :
    variance p x = ∑ i, p i * (center p x i)^2 := rfl

/-- Normalization makes centering invariant to any per-view scalar shift. -/
theorem center_common_shift (p x : C → ℝ) (normalized : ∑ i, p i = 1) (s : ℝ) (i : C) :
    center p (fun j => x j + s) i = center p x i := by
  unfold center weightedMean
  simp only [mul_add, Finset.sum_add_distrib, ← Finset.sum_mul, normalized, one_mul]
  ring

/-- A common change in all class logits contributes zero to covariance. -/
theorem variance_common_shift (p x : C → ℝ) (normalized : ∑ i, p i = 1) (s : ℝ) :
    variance p (fun i => x i + s) = variance p x := by
  simp_rw [centered_form, center_common_shift p x normalized s]

/-- For normalized weights, centering subtracts the square of the weighted mean. -/
theorem variance_as_second_moment_minus_mean (p x : C → ℝ) (normalized : ∑ i, p i = 1) :
    variance p x = (∑ i, p i * (x i)^2) - (weightedMean p x)^2 := by
  let mu := weightedMean p x
  rw [centered_form]
  calc
    _ = ∑ i, (p i * (x i)^2 - (2 * mu) * (p i * x i) + p i * mu^2) := by
      apply Finset.sum_congr rfl
      intro i _
      change p i * (x i - mu)^2 = _
      ring
    _ = _ := by
      simp only [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum,
        ← Finset.sum_mul, normalized, one_mul]
      change (∑ i, p i * (x i)^2) - (2 * mu) * mu + mu^2 = _
      change _ = (∑ i, p i * (x i)^2) - mu^2
      ring

/-- Exact finite even/odd decomposition of the mean endpoint variance. -/
theorem symmetric_quadratic_decomposition (p plus minus : C → ℝ) :
    (variance p plus + variance p minus) / 2 =
      variance p (oddPart plus minus) + variance p (midpoint plus minus) := by
  have even (i : C) : center p (midpoint plus minus) i =
      (center p plus i + center p minus i) / 2 := by
    have seq : midpoint plus minus = fun j => (1 / 2) * plus j + (1 / 2) * minus j := by
      funext j; unfold midpoint; ring
    rw [seq, center_affine]
    ring
  have odd (i : C) : center p (oddPart plus minus) i =
      (center p plus i - center p minus i) / 2 := by
    have seq : oddPart plus minus = fun j => (1 / 2) * plus j + (-1 / 2) * minus j := by
      funext j; unfold oddPart; ring
    rw [seq, center_affine]
    ring
  simp only [centered_form, ← Finset.sum_add_distrib, div_eq_mul_inv]
  rw [Finset.sum_mul]
  apply Finset.sum_congr rfl
  intro i _
  rw [odd, even]
  ring

/-- The same equality with one declared radius in both signed displacements. -/
theorem symmetric_radius_decomposition (p plus minus : C → ℝ) (t : ℝ) :
    symmetricRate p plus minus t = centralRate p plus minus t + midpointRate p plus minus t := by
  have e : midpoint (radiusScale plus t) (radiusScale minus t) =
      radiusScale (midpoint plus minus) t := by
    funext i
    unfold midpoint radiusScale
    ring
  have o : oddPart (radiusScale plus t) (radiusScale minus t) =
      radiusScale (oddPart plus minus) t := by
    funext i
    unfold oddPart radiusScale
    ring
  unfold symmetricRate centralRate midpointRate
  rw [symmetric_quadratic_decomposition, o, e]

private theorem nonnegative_variance (p x : C → ℝ) (nonnegative : ∀ i, 0 ≤ p i) :
    0 ≤ variance p x := by
  rw [centered_form]
  exact Finset.sum_nonneg fun i _ => mul_nonneg (nonnegative i) (sq_nonneg _)

/-- The excess of the symmetric quadratic over the central rate is exactly
    the nonnegative midpoint term. -/
theorem nonnegative_midpoint_floor (p plus minus : C → ℝ) (t : ℝ)
    (nonnegative : ∀ i, 0 ≤ p i) :
    symmetricRate p plus minus t - centralRate p plus minus t = midpointRate p plus minus t ∧
      centralRate p plus minus t ≤ symmetricRate p plus minus t := by
  have bound : 0 ≤ midpointRate p plus minus t := nonnegative_variance p _ nonnegative
  rw [symmetric_radius_decomposition]
  constructor <;> linarith

/-- A uniform absolute envelope bounds the variance by its square. -/
theorem uniform_envelope_variance_bound (p x : C → ℝ) (normalized : ∑ i, p i = 1)
    (nonnegative : ∀ i, 0 ≤ p i) (M : ℝ) (envelope : ∀ i, |x i| ≤ M) :
    variance p x ≤ M^2 := by
  have sq_bound (i : C) : (x i)^2 ≤ M^2 := by
    have h := abs_le.mp (envelope i)
    have prod := mul_nonneg (sub_nonneg.mpr h.2) (by linarith [h.1] : 0 ≤ M + x i)
    nlinarith
  have second : (∑ i, p i * (x i)^2) ≤ M^2 := by
    calc
      _ ≤ ∑ i, p i * M^2 := Finset.sum_le_sum (fun i _ => mul_le_mul_of_nonneg_left (sq_bound i) (nonnegative i))
      _ = M^2 := by rw [← Finset.sum_mul, normalized, one_mul]
  rw [variance_as_second_moment_minus_mean p x normalized]
  linarith [sq_nonneg (weightedMean p x)]

/-- If every unscaled midpoint displacement is O(t²), its normalized
    weighted variance is at most t² times the squared envelope constant. -/
theorem quadratic_midpoint_envelope (p plus minus : C → ℝ) (t B : ℝ) (positive : 0 < t)
    (normalized : ∑ i, p i = 1) (nonnegative : ∀ i, 0 ≤ p i)
    (envelope : ∀ i, |midpoint plus minus i| ≤ t^2 * B) :
    midpointRate p plus minus t ≤ t^2 * B^2 := by
  have scaled (i : C) : |radiusScale (midpoint plus minus) t i| ≤ t * B := by
    unfold radiusScale
    rw [abs_div, abs_of_pos positive, div_le_iff₀ positive]
    calc
      _ ≤ t^2 * B := envelope i
      _ = _ := by ring
  unfold midpointRate
  calc
    _ ≤ (t * B)^2 := uniform_envelope_variance_bound p _ normalized nonnegative _ scaled
    _ = _ := by ring

/-- Any pure common-shift midpoint has zero contribution, even at finite radius. -/
theorem common_midpoint_contributes_zero (p plus minus : C → ℝ) (t s : ℝ)
    (normalized : ∑ i, p i = 1) (common : ∀ i, midpoint plus minus i = s) :
    midpointRate p plus minus t = 0 := by
  have eq : radiusScale (midpoint plus minus) t = (fun _ : C => (0 : ℝ) + s / t) := by
    funext i
    simp [radiusScale, common i]
  unfold midpointRate
  rw [eq, variance_common_shift p _ normalized]
  simp [KAM.ConditionalRouteFisher.centeredQuadratic]

/-- Both class probabilities are positive. Opposite midpoint motion attains
    the radius envelope exactly, so its constant cannot be improved. -/
theorem two_class_positive_probability_sharp (t B : ℝ) (positive : 0 < t) (cap : 0 < B) :
    let p : Fin 2 → ℝ := fun _ => 1 / 2
    let x : Fin 2 → ℝ := fun i => if i = 0 then t^2 * B else -(t^2 * B)
    midpointRate p x x t = t^2 * B^2 ∧ 0 < midpointRate p x x t := by
  dsimp only
  have eval : midpointRate (fun _ : Fin 2 => 1 / 2)
      (fun i => if i = 0 then t^2 * B else -(t^2 * B))
      (fun i => if i = 0 then t^2 * B else -(t^2 * B)) t = t^2 * B^2 := by
    unfold midpointRate variance KAM.ConditionalRouteFisher.centeredQuadratic
    simp only [Fin.sum_univ_two]
    norm_num [radiusScale, midpoint]
    field_simp [ne_of_gt positive]
    ring
  rw [eval]
  refine ⟨rfl, ?_⟩
  positivity

end KAM.FisherEvenOdd
