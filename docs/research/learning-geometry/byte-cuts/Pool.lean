import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace Pool
noncomputable section
def pooled (u v D : ℝ) := (u+v)/2+D

-- Inputs are log probabilities. D is minus log affinity.
theorem two_labels (au av bu bv D : ℝ) :
    -(au+bv)/2 + (pooled au bu D + pooled av bv D)/2 =
      D - (au-bu+bv-av)/4 := by
  unfold pooled
  ring

theorem same_label (a b D : ℝ) :
    -(a+b)/2 + pooled a b D = D := by
  unfold pooled
  ring

theorem individual (a b D : ℝ) :
    (-pooled a b D < -a ∧ -pooled a b D < -b) ↔ |a-b| < 2*D := by
  unfold pooled
  rw [abs_lt]
  constructor
  · rintro ⟨i,j⟩; constructor <;> linarith
  · rintro ⟨i,j⟩; constructor <;> linarith

variable {ι : Type} [Fintype ι]
theorem affinity (u v : ι → ℝ) (hu : ∑ i, u i^2 = 1) (hv : ∑ i, v i^2 = 1) :
    1 - ∑ i, u i*v i = (∑ i, (u i-v i)^2)/2 := by
  have h : (∑ i, (u i-v i)^2) = (∑ i, u i^2) + (∑ i, v i^2) - 2*(∑ i, u i*v i) := by
    rw [Finset.mul_sum,← Finset.sum_add_distrib,← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl
    intro i _
    ring
  rw [h,hu,hv]
  ring

theorem nonnegative (u v : ι → ℝ) (hu : ∑ i, u i^2 = 1) (hv : ∑ i, v i^2 = 1)
    (h : 0 < ∑ i, u i*v i) : 0 ≤ -Real.log (∑ i, u i*v i) := by
  have e := affinity u v hu hv
  have k : 0 ≤ ∑ i, (u i-v i)^2 := Finset.sum_nonneg fun i _ => sq_nonneg _
  linarith [Real.log_le_sub_one_of_pos h]

end
end Pool
#print axioms Pool.two_labels
#print axioms Pool.same_label
#print axioms Pool.individual
#print axioms Pool.affinity
#print axioms Pool.nonnegative
