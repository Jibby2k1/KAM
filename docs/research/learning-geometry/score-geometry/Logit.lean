import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
namespace Logit
open Real
theorem tangent (x z : ℝ) : (x-z+1)*exp z ≤ exp x := by
  have h := Real.add_one_le_exp (x-z)
  rw [exp_sub] at h
  exact (le_div_iff₀ (exp_pos z)).mp h

theorem expChord (x y t : ℝ) (ht : 0 ≤ t) (hu : t ≤ 1) :
    exp ((1-t)*x+t*y) ≤ (1-t)*exp x+t*exp y := by
  let z := (1-t)*x+t*y
  have a := mul_le_mul_of_nonneg_left (tangent x z) (sub_nonneg.mpr hu)
  have b := mul_le_mul_of_nonneg_left (tangent y z) ht
  change exp z ≤ _
  calc
    _ = (1-t)*((x-z+1)*exp z) + t*((y-z+1)*exp z) := by unfold z; ring
    _ ≤ _ := add_le_add a b

variable {n : ℕ}
noncomputable def L (x : Fin (n+1) → ℝ) := log (∑ i, exp (x i))
theorem shifted (x : Fin (n+1) → ℝ) (c : ℝ) :
    ∑ i, exp (x i-c) = exp (L x-c) := by
  have pos : 0 < ∑ i, exp (x i) :=
    Finset.sum_pos (fun i _ => exp_pos (x i)) Finset.univ_nonempty
  simp only [sub_eq_add_neg,exp_add,← Finset.sum_mul,L,exp_log pos]
theorem logChord (x y : Fin (n+1) → ℝ) (t : ℝ) (ht : 0 ≤ t) (hu : t ≤ 1) :
    L (fun i => (1-t)*x i+t*y i) ≤ (1-t)*L x+t*L y := by
  apply sub_nonpos.mp
  apply exp_le_one_iff.mp
  rw [← shifted]
  apply le_trans (b := ∑ i, ((1-t)*exp (x i-L x)+t*exp (y i-L y)))
  · apply Finset.sum_le_sum
    intro i _
    dsimp
    rw [show (1-t)*x i+t*y i-((1-t)*L x+t*L y) =
      (1-t)*(x i-L x)+t*(y i-L y) by ring]
    exact expChord _ _ _ ht hu
  · rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum,
      shifted, shifted, sub_self, sub_self, exp_zero]
    linarith

noncomputable def loss (x : Fin (n+1) → ℝ) (label : Fin (n+1)) := L x - x label
theorem lossChord (x y : Fin (n+1) → ℝ) (label : Fin (n+1)) (t : ℝ)
    (ht : 0 ≤ t) (hu : t ≤ 1) :
    loss (fun i => (1-t)*x i+t*y i) label ≤ (1-t)*loss x label+t*loss y label := by
  unfold loss
  linarith [logChord x y t ht hu]
#print axioms tangent
#print axioms expChord
#print axioms shifted
#print axioms logChord
#print axioms lossChord
end Logit
