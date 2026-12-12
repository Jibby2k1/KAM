import Mathlib.Data.Real.Basic
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace Conditional
noncomputable section

def gate (t : ℝ) := 1 + t / (2 * (1 + |t|))
def q (t : ℝ) := (102 + 17*t)/200
def gap (t : ℝ) := q t - gate t / 2

theorem sign_pattern : 0 < gap 0 ∧ gap 1 < 0 ∧ 0 < gap 2 := by
  norm_num [gap,gate,q]

theorem affine_impossible (a b : ℝ) :
    ¬ (0 < a*0+b ∧ a*1+b < 0 ∧ 0 < a*2+b) := by
  rintro ⟨h,j,k⟩
  linarith

theorem positive_temperature (a b : ℝ) (s : ℝ → ℝ) (h : ∀ t, 0 < s t) :
    ¬ (0 < s 0*(a*0+b) ∧ s 1*(a*1+b) < 0 ∧ 0 < s 2*(a*2+b)) := by
  rintro ⟨i,j,k⟩
  apply affine_impossible a b
  exact ⟨pos_of_mul_pos_right i (h 0).le, neg_of_mul_neg_right j (h 1).le,
    pos_of_mul_pos_right k (h 2).le⟩

theorem fixed_keys (a b k l c t : ℝ) :
    ((a*t+b)*k - c*k^2/2) - ((a*t+b)*l - c*l^2/2) =
      (a*(k-l))*t + (b*(k-l)-c*(k^2-l^2)/2) := by
  ring

end
end Conditional
#print axioms Conditional.sign_pattern
#print axioms Conditional.affine_impossible
#print axioms Conditional.positive_temperature
#print axioms Conditional.fixed_keys

namespace Conditional
noncomputable section
def residual (f : ℝ → ℝ) := -f (-1)/8 + f 0/4 - f 1/8

theorem zero_affine_gradient (a b : ℝ) :
    residual (fun x => a*x+b) = 0 := by
  unfold residual
  ring

theorem product_gradient : residual (fun x => x^2) = -(1/4) := by
  norm_num [residual]


end
end Conditional
#print axioms Conditional.zero_affine_gradient
#print axioms Conditional.product_gradient
