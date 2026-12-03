import FiniteOutputLoss

open scoped BigOperators

namespace KAM.FiniteOutputLoss

noncomputable section

variable {I : Type*} [Fintype I] [DecidableEq I]

def centeredEdit (p d : I → ℝ) (i : I) : ℝ := d i - expectation p d

def centeredIndicator (p : I → ℝ) (y i : I) : ℝ :=
  (if i = y then 1 else 0) - p y

def fisherEnergy (p d : I → ℝ) : ℝ :=
  expectation p (fun i => (centeredEdit p d i)^2)

omit [DecidableEq I] in
private theorem centered_mean (p d : I → ℝ) (mass : ∑ i, p i = 1) :
    expectation p (centeredEdit p d) = 0 := by
  unfold expectation centeredEdit
  simp_rw [mul_sub]
  rw [Finset.sum_sub_distrib, ← Finset.sum_mul, mass, one_mul]
  exact sub_self _

private theorem indicator_cross (p r : I → ℝ) (y : I) :
    expectation p (fun i => centeredIndicator p y i * r i) =
      p y * r y - p y * expectation p r := by
  unfold expectation centeredIndicator
  calc
    _ = ∑ i, ((if i = y then p i * r i else 0) - p y * (p i * r i)) := by
      apply Finset.sum_congr rfl
      intro i _
      split <;> simp_all <;> ring
    _ = _ := by
      rw [Finset.sum_sub_distrib, ← Finset.mul_sum]
      simp

private theorem indicator_mean (p : I → ℝ) (mass : ∑ i, p i = 1) (y : I) :
    expectation p (centeredIndicator p y) = 0 := by
  simpa [expectation, mass] using indicator_cross p (fun _ => 1) y

private theorem indicator_energy (p : I → ℝ) (mass : ∑ i, p i = 1) (y : I) :
    expectation p (fun i => (centeredIndicator p y i)^2) = p y * (1 - p y) := by
  simpa [pow_two, centeredIndicator, indicator_mean p mass y] using
    indicator_cross p (centeredIndicator p y) y

omit [DecidableEq I] in
private theorem weighted_square (p r g : I → ℝ) (a : ℝ) :
    expectation p (fun i => (r i - a * g i)^2) =
      expectation p (fun i => (r i)^2) -
        (2 * a) * expectation p (fun i => g i * r i) +
        a^2 * expectation p (fun i => (g i)^2) := by
  unfold expectation
  calc
    _ = ∑ i, (p i * (r i)^2 - (2 * a) * (p i * (g i * r i)) +
        a^2 * (p i * (g i)^2)) := by
      apply Finset.sum_congr rfl
      intro i _
      ring
    _ = _ := by
      rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.mul_sum]

theorem fisher_target_decomposition (p d : I → ℝ) (mass : ∑ i, p i = 1)
    (y : I) (hy : p y < 1) :
    fisherEnergy p d =
      p y / (1 - p y) * (centeredEdit p d y)^2 +
      expectation p (fun i => (centeredEdit p d i -
        (centeredEdit p d y / (1 - p y)) * centeredIndicator p y i)^2) := by
  rw [weighted_square, indicator_cross, centered_mean p d mass, indicator_energy p mass y]
  unfold fisherEnergy
  have hne : 1 - p y ≠ 0 := (sub_pos.mpr hy).ne'
  field_simp
  ring

theorem target_fisher_energy_bound (p d : I → ℝ) (hp : ∀ i, 0 ≤ p i)
    (mass : ∑ i, p i = 1) (y : I) (hy : p y < 1) :
    p y / (1 - p y) * (centeredEdit p d y)^2 ≤ fisherEnergy p d := by
  rw [fisher_target_decomposition p d mass y hy]
  apply le_add_of_nonneg_right
  unfold expectation
  exact Finset.sum_nonneg (fun i _ => mul_nonneg (hp i) (sq_nonneg _))

theorem target_indicator_attains_bound (p : I → ℝ) (mass : ∑ i, p i = 1)
    (y : I) (hy : p y < 1) :
    fisherEnergy p (centeredIndicator p y) =
      p y / (1 - p y) * (centeredEdit p (centeredIndicator p y) y)^2 := by
  have hc (i : I) : centeredEdit p (centeredIndicator p y) i = centeredIndicator p y i := by
    simp [centeredEdit, indicator_mean p mass y]
  unfold fisherEnergy
  simp_rw [hc]
  rw [indicator_energy p mass y]
  simp [centeredIndicator]
  have hne : 1 - p y ≠ 0 := (sub_pos.mpr hy).ne'
  field_simp

theorem finite_gain_fisher_energy_bound (p d : I → ℝ) (hp : ∀ i, 0 < p i)
    (mass : ∑ i, p i = 1) (y : I) (hy : p y < 1) :
    p y / (1 - p y) * (pointGain p d y + divergence p (tilt p d))^2 ≤
      fisherEnergy p d := by
  have gainCorrection : pointGain p d y + divergence p (tilt p d) = centeredEdit p d y := by
    rw [point_gain_identity p d hp mass y, centeredEdit]
    ring
  rw [gainCorrection]
  exact target_fisher_energy_bound p d (fun i => (hp i).le) mass y hy

#print axioms fisher_target_decomposition
#print axioms target_fisher_energy_bound
#print axioms target_indicator_attains_bound
#print axioms finite_gain_fisher_energy_bound

end

end KAM.FiniteOutputLoss
