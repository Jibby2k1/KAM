import Projection

noncomputable section
namespace Frozen
open Finset Filter
variable {I F : Type} [Fintype I] [Fintype F]

def optimum (w t : I → ℝ) (φ : I → F → ℝ) (a : F → ℝ) : Prop :=
  ∀ b, loss w t φ a ≤ loss w t φ b

theorem derivative_at_minimum {g : ℝ → ℝ} {d : ℝ}
    (hd : HasDerivAt g d 0) (hm : ∀ x, g 0 ≤ g x) : d = 0 := by
  apply le_antisymm
  · apply le_of_tendsto hd.tendsto_slope_zero_left
    filter_upwards [self_mem_nhdsWithin] with x hx
    rw [smul_eq_mul]
    exact mul_nonpos_of_nonpos_of_nonneg (inv_nonpos.mpr (le_of_lt hx)) (sub_nonneg.mpr (hm _))
  · apply ge_of_tendsto hd.tendsto_slope_zero_right
    filter_upwards [self_mem_nhdsWithin] with x hx
    rw [smul_eq_mul]
    exact mul_nonneg (inv_nonneg.mpr (le_of_lt hx)) (sub_nonneg.mpr (hm _))

def axis (w t : I → ℝ) (φ : I → F → ℝ) (a : F → ℝ) (f : F) (x : ℝ) :=
  ∑ i, w i * (soft (linear φ a i + x * φ i f) - t i * (linear φ a i + x * φ i f))

theorem axis_derivative (w t : I → ℝ) (φ : I → F → ℝ) (a : F → ℝ) (f : F) :
    HasDerivAt (axis w t φ a f) (score w t (prediction φ a) φ f) 0 := by
  unfold axis score
  apply HasDerivAt.fun_sum
  intro i _
  let g := fun x : ℝ => linear φ a i + x * φ i f
  have hg : HasDerivAt g (φ i f) 0 := by
    simpa only [one_mul] using
      (((hasDerivAt_id' (0 : ℝ)).mul_const (φ i f)).const_add (linear φ a i))
  have hs := (soft_derivative (g 0)).comp 0 hg
  have hd := (hs.sub (hg.const_mul (t i))).const_mul (w i)
  rw [show w i * (prediction φ a i - t i) * φ i f =
    w i * (prob (g 0) * φ i f - t i * φ i f) by
      simp only [g, zero_mul, add_zero, prediction]; ring]
  exact hd

theorem minimum_stationary {w t : I → ℝ} {φ : I → F → ℝ} {a : F → ℝ}
    (h : optimum w t φ a) : stationary w t (prediction φ a) φ := by
  classical
  intro f
  apply derivative_at_minimum (axis_derivative w t φ a f)
  intro x
  let b := fun j => a j + if j = f then x else 0
  have hlin (i : I) : linear φ b i = linear φ a i + x * φ i f := by
    simp [linear, b, add_mul, sum_add_distrib, ite_mul]
  simpa only [loss, energy, axis, zero_mul, add_zero, hlin] using h b

theorem stationary_minimum {w t : I → ℝ} {φ : I → F → ℝ} {a : F → ℝ}
    (hw : ∀ i, 0 ≤ w i) (h : stationary w t (prediction φ a) φ) :
    optimum w t φ a := by
  intro b
  rw [← sub_nonneg, log_projection w t φ a b h]
  exact divergence_nonnegative hw
    (fun i => ⟨(interior (linear φ a i)).1.le, (interior (linear φ a i)).2.le⟩)
    (fun i => interior (linear φ b i))

theorem optimum_iff (w t : I → ℝ) (φ : I → F → ℝ) (a : F → ℝ)
    (hw : ∀ i, 0 ≤ w i) :
    optimum w t φ a ↔ stationary w t (prediction φ a) φ :=
  ⟨minimum_stationary, stationary_minimum hw⟩

theorem equal_loss_iff (w t : I → ℝ) (φ : I → F → ℝ) (a b : F → ℝ)
    (hw : ∀ i, 0 ≤ w i) (ha : optimum w t φ a) :
    loss w t φ b = loss w t φ a ↔ ∀ i, 0 < w i → linear φ a i = linear φ b i := by
  rw [← sub_eq_zero, log_projection w t φ a b (minimum_stationary ha),
      divergence_zero (q := prediction φ a) (p := prediction φ b) hw
        (fun i => ⟨(interior (linear φ a i)).1.le, (interior (linear φ a i)).2.le⟩)
        (fun i => interior (linear φ b i))]
  simp only [prediction, prob_injective.eq_iff]

#print axioms derivative_at_minimum
#print axioms axis_derivative
#print axioms minimum_stationary
#print axioms stationary_minimum
#print axioms optimum_iff
#print axioms equal_loss_iff

end Frozen
