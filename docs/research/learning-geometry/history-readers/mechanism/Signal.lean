import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
namespace Signal
variable {ι : Type} (s : Finset ι) (u v d : ι → ℝ)
noncomputable def mixture (a : ℝ) (i : ι) := a * u i + (1-a) * v i

theorem direction (a b : ℝ) :
    (∑ i ∈ s, (mixture u v b i - mixture u v a i) * d i) =
    (b-a) * ((∑ i ∈ s, u i * d i) - ∑ i ∈ s, v i * d i) := by
  rw [← Finset.sum_sub_distrib, Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  unfold mixture
  ring

theorem invisible (a b : ℝ)
    (h : (∑ i ∈ s, u i * d i) = ∑ i ∈ s, v i * d i) :
    (∑ i ∈ s, (mixture u v b i - mixture u v a i) * d i) = 0 := by
  rw [direction s u v d a b, h, sub_self, mul_zero]

theorem pullback (a b t : ℝ)
    (step : ∀ i ∈ s, d i = t * (mixture u v b i - mixture u v a i)) :
    (∑ i ∈ s, u i * d i) - (∑ i ∈ s, v i * d i) =
    t * (b-a) * ∑ i ∈ s, (u i - v i)^2 := by
  rw [← Finset.sum_sub_distrib, Finset.mul_sum]
  refine Finset.sum_congr rfl fun i hi => ?_
  rw [step i hi]
  unfold mixture
  ring

theorem gap (a b η : ℝ) (i j : ι) (h : u i < u j)
    (hv : v i = v j) (hη : 0 < η) (hba : a < b) :
    -η * (mixture u v b j - mixture u v a j) <
    -η * (mixture u v b i - mixture u v a i) := by
  unfold mixture
  rw [hv]
  linarith [mul_pos (mul_pos hη (sub_pos.mpr hba)) (sub_pos.mpr h)]
#print axioms direction
#print axioms invisible
#print axioms pullback
#print axioms gap
end Signal
