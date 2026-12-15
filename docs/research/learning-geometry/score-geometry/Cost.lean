import Logit
namespace Cost
open Real Logit
variable {n : ℕ}
noncomputable def lp (x : Fin (n+1) → ℝ) (i : Fin (n+1)) := x i - L x
theorem normalized (x : Fin (n+1) → ℝ) : ∑ i, exp (lp x i) = 1 := by
  unfold lp
  rw [shifted, sub_self, exp_zero]
noncomputable def kl (x z : Fin (n+1) → ℝ) :=
  ∑ i, exp (lp x i) * (lp x i - lp z i)
theorem nonnegative (x z : Fin (n+1) → ℝ) : 0 ≤ kl x z := by
  have h : ∑ i, (exp (lp x i) - exp (lp z i)) ≤ kl x z := by
    apply Finset.sum_le_sum
    intro i _
    linarith [tangent (lp z i) (lp x i)]
  rw [Finset.sum_sub_distrib, normalized, normalized, sub_self] at h
  exact h
theorem decompose (x v : Fin (n+1) → ℝ) (y : Fin (n+1)) (t : ℝ) :
    loss x y - loss (fun i => x i - t * v i) y =
    t * ((∑ i, exp (lp x i) * v i) - v y) - kl x (fun i => x i - t * v i) := by
  let z := fun i => x i - t * v i
  have eq (i : Fin (n+1)) :
      exp (lp x i) * (lp x i - lp z i) =
      t * (exp (lp x i) * v i) + (L z-L x)*exp (lp x i) := by
    unfold lp
    change exp (x i-L x) * ((x i-L x)-(x i-t*v i-L z)) = _
    ring
  have k : kl x z = t*(∑ i, exp (lp x i)*v i) + (L z - L x) := by
    unfold kl
    simp only [eq, Finset.sum_add_distrib, ← Finset.mul_sum, normalized, mul_one]
  change loss x y - loss z y = _ - kl x z
  rw [k]
  unfold loss
  change L x - x y - (L z - (x y - t*v y)) = _
  ring
theorem noGain (x v : Fin (n+1) → ℝ) (y : Fin (n+1)) (t : ℝ) (ht : 0 ≤ t)
    (h : (∑ i, exp (lp x i) * v i) ≤ v y) :
    loss x y ≤ loss (fun i => x i - t*v i) y := by
  apply sub_nonpos.mp
  rw [decompose]
  exact sub_nonpos.mpr ((mul_nonpos_of_nonneg_of_nonpos ht (sub_nonpos.mpr h)).trans (nonnegative _ _))
#print axioms normalized
#print axioms nonnegative
#print axioms decompose
#print axioms noGain
end Cost
