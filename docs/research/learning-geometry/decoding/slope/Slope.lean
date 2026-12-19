import Distance

noncomputable section
namespace Broad
open Finset
variable {X F : Type} [Fintype X] [Fintype F]

def kernelSum (v : X → ℝ) (φ : X → F → ℝ) (s : ℝ) :=
  pair v (fun x y => Real.exp (-s * distance φ x y))

def ratio (w m : X → ℝ) (φ : X → F → ℝ) (s : ℝ) :=
  kernelSum (w * m) φ s / kernelSum w φ s

def logScore (w m : X → ℝ) (φ : X → F → ℝ) (s : ℝ) :=
  Real.log (1 + ratio w m φ s)

theorem kernel_zero (v : X → ℝ) (φ : X → F → ℝ) :
    kernelSum v φ 0 = mass v ^ 2 := by
  simp [kernelSum, pair_constant]

theorem kernel_slope (v : X → ℝ) (φ : X → F → ℝ) :
    HasDerivAt (kernelSum v φ) (-pair v (distance φ)) 0 := by
  simp only [pair, ← sum_neg_distrib]
  apply HasDerivAt.fun_sum
  intro x _
  apply HasDerivAt.fun_sum
  intro y _
  have h := ((((hasDerivAt_id' (0 : ℝ)).neg).mul_const (distance φ x y)).exp).const_mul
    (v x * v y)
  simpa only [Pi.neg_apply, neg_zero, zero_mul, Real.exp_zero, one_mul,
    neg_mul, mul_neg] using h

theorem numerator_slope (w m : X → ℝ) (φ : X → F → ℝ)
    (hc : ∑ x, w x * m x = 0) :
    HasDerivAt (kernelSum (w * m) φ) (2 * energy (w * m) φ) 0 := by
  have h := kernel_slope (w * m) φ
  rw [centered_distance w m φ hc, neg_mul, neg_neg] at h
  exact h

theorem ratio_zero (w m : X → ℝ) (φ : X → F → ℝ)
    (hc : ∑ x, w x * m x = 0) : ratio w m φ 0 = 0 := by
  have hz : mass (w * m) = 0 := hc
  rw [ratio, kernel_zero, hz, zero_pow (by decide : 2 ≠ 0), zero_div]

theorem ratio_slope (w m : X → ℝ) (φ : X → F → ℝ)
    (hc : ∑ x, w x * m x = 0) (hw : mass w ≠ 0) :
    HasDerivAt (ratio w m φ) (2 * energy (w * m) φ / mass w ^ 2) 0 := by
  have hden : kernelSum w φ 0 ≠ 0 := by rw [kernel_zero]; exact pow_ne_zero _ hw
  have h := (numerator_slope w m φ hc).fun_div (kernel_slope w φ) hden
  have hz : mass (w * m) = 0 := hc
  rw [kernel_zero, kernel_zero, hz, zero_pow (by decide : 2 ≠ 0), zero_mul, sub_zero] at h
  have he : 2 * energy (w * m) φ * mass w ^ 2 / (mass w ^ 2) ^ 2 =
      2 * energy (w * m) φ / mass w ^ 2 := by
    field_simp
  rw [he] at h
  exact h

theorem log_zero (w m : X → ℝ) (φ : X → F → ℝ)
    (hc : ∑ x, w x * m x = 0) : logScore w m φ 0 = 0 := by
  rw [logScore, ratio_zero w m φ hc, add_zero, Real.log_one]

theorem log_slope (w m : X → ℝ) (φ : X → F → ℝ)
    (hc : ∑ x, w x * m x = 0) (hw : mass w ≠ 0) :
    HasDerivAt (logScore w m φ) (2 * energy (w * m) φ / mass w ^ 2) 0 := by
  have he : 1 + ratio w m φ 0 = 1 := by rw [ratio_zero w m φ hc, add_zero]
  have h := ((ratio_slope w m φ hc hw).const_add (1 : ℝ)).log (by rw [he]; exact one_ne_zero)
  rw [he, div_one] at h
  exact h

theorem probability_slope (w m : X → ℝ) (φ : X → F → ℝ)
    (hc : ∑ x, w x * m x = 0) (hw : ∑ x, w x = 1) :
    HasDerivAt (logScore w m φ) (2 * ∑ f, (∑ x, w x * m x * φ x f) ^ 2) 0 := by
  have he : mass w = 1 := hw
  have h := log_slope w m φ hc (by rw [he]; exact one_ne_zero)
  rw [he, one_pow, div_one] at h
  exact h

#print axioms kernel_zero
#print axioms kernel_slope
#print axioms numerator_slope
#print axioms ratio_zero
#print axioms ratio_slope
#print axioms log_zero
#print axioms log_slope
#print axioms probability_slope

end Broad
