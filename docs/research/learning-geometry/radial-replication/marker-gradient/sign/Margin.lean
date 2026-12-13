import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
namespace Margin
noncomputable section
variable {ι : Type} (s : Finset ι) (v : ι → ℝ)
def energy := ∑ i ∈ s, v i ^ 2
def dot (e : ι → ℝ) := ∑ i ∈ s, e i * v i
def edge (S : ℝ) (i : ι) := (-S / energy s v) * v i

theorem minimum (S : ℝ) (e : ι → ℝ) (pos : 0 < S)
    (hv : 0 < energy s v) (bad : S + dot s v e ≤ 0) :
    S^2 / energy s v ≤ energy s e := by
  apply (div_le_iff₀ hv).mpr
  have c : (dot s v e)^2 ≤ energy s e * energy s v :=
    Finset.sum_mul_sq_le_sq_mul_sq s e v
  have h : S ≤ -dot s v e := by linarith
  nlinarith [mul_nonneg (sub_nonneg.mpr h) (show 0 ≤ -dot s v e + S by linarith)]

theorem attained (S : ℝ) (hv : 0 < energy s v) :
    S + dot s v (edge s v S) = 0 ∧
    energy s (edge s v S) = S^2 / energy s v := by
  have h : dot s v (edge s v S) = (-S / energy s v) * energy s v := by
    unfold dot edge
    conv => rhs; arg 2; unfold energy
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro i _
    ring
  have g : energy s (edge s v S) = (-S / energy s v)^2 * energy s v := by
    conv => rhs; arg 2; unfold energy
    rw [Finset.mul_sum]
    unfold edge energy
    apply Finset.sum_congr rfl
    intro i _
    ring
  rw [h,g]
  constructor <;> field_simp
  ring

theorem zeroMean (S : ℝ) (h : ∑ i ∈ s, v i = 0) :
    ∑ i ∈ s, edge s v S i = 0 := by
  simp only [edge, ← Finset.mul_sum, h, mul_zero]
#print axioms minimum
#print axioms attained
#print axioms zeroMean
end
end Margin
