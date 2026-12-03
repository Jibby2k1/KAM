import Mathlib.Analysis.InnerProductSpace.Projection.FiniteDimensional
import Mathlib.Tactic.Abel
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

namespace KAM.WeightedAffineTransfer

open scoped RealInnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

noncomputable def residual (S : Submodule ℝ E) [S.HasOrthogonalProjection] (x : E) : E :=
  x-S.starProjection x

theorem orthogonal_residual_is_contractive (S : Submodule ℝ E) [S.HasOrthogonalProjection] (x : E) :
    ‖residual S x‖ ≤ ‖x‖ := by
  change ‖(ContinuousLinearMap.id ℝ E - S.starProjection) x‖ ≤ ‖x‖
  rw [← Submodule.starProjection_orthogonal]
  exact Sᗮ.norm_starProjection_apply_le x

private theorem projection_squares (S : Submodule ℝ E) [S.HasOrthogonalProjection] (x : E) :
    ‖S.starProjection x‖^2+‖residual S x‖^2=‖x‖^2 := by
  have h := (S.mem_orthogonal (residual S x)).mp (S.sub_starProjection_mem_orthogonal x)
    (S.starProjection x) (S.starProjection_apply_mem x)
  calc
    _ = ‖S.starProjection x + residual S x‖^2 := by rw [norm_add_sq_real,h]; ring
    _ = _ := by congr 2; unfold residual; abel

private theorem reverse_leak_on_orthogonal (S T : Submodule ℝ E)
    [S.HasOrthogonalProjection] [T.HasOrthogonalProjection] (B : ℝ) (nonnegB : 0 ≤ B)
    (onT : ∀ x ∈ T, ‖residual S x‖ ≤ B*‖x‖) (z : E) (zOrth : z ∈ Sᗮ) :
    ‖T.starProjection z‖ ≤ B*‖z‖ := by
  let y := T.starProjection z
  have yMem : y ∈ T := T.starProjection_apply_mem z
  have Ty : T.starProjection y = y := Submodule.starProjection_eq_self_iff.mpr yMem
  have orth : inner ℝ z (S.starProjection y) = 0 :=
    (real_inner_comm _ _).trans ((S.mem_orthogonal z).mp zOrth _ (S.starProjection_apply_mem y))
  have iffNorm : ‖y‖^2 = inner ℝ z (residual S y) := by
    rw [← real_inner_self_eq_norm_sq, residual,inner_sub_right,orth,sub_zero]
    change inner ℝ (T.starProjection z) y = inner ℝ z y
    rw [T.inner_starProjection_left_eq_right,Ty]
  have h :
      ‖y‖^2 ≤ (B*‖z‖)*‖y‖ := by
    rw [iffNorm]
    calc
      _ ≤ ‖z‖*‖residual S y‖ := real_inner_le_norm _ _
      _ ≤ ‖z‖*(B*‖y‖) := mul_le_mul_of_nonneg_left (onT y yMem) (norm_nonneg z)
      _ = _ := by ring
  by_cases zero : y=0
  · rw [show T.starProjection z=0 from zero,norm_zero]
    exact mul_nonneg nonnegB (norm_nonneg z)
  · have pos : 0 < ‖y‖ := norm_pos_iff.mpr zero
    change ‖y‖ ≤ B*‖z‖
    exact le_of_mul_le_mul_right (by simpa only [pow_two] using h) pos

/-- Bounds on both directional leaks control the difference of orthogonal projections. -/
theorem projection_gap_max_bound (S T : Submodule ℝ E) [S.HasOrthogonalProjection] [T.HasOrthogonalProjection]
    (A B : ℝ) (nonnegA : 0 ≤ A) (nonnegB : 0 ≤ B)
    (onS : ∀ x ∈ S, ‖residual T x‖ ≤ A*‖x‖) (onT : ∀ x ∈ T, ‖residual S x‖ ≤ B*‖x‖) :
    ‖S.starProjection-T.starProjection‖ ≤ max A B := by
  let C := max A B
  have nonnegC : 0 ≤ C := nonnegA.trans (le_max_left A B)
  apply ContinuousLinearMap.opNorm_le_bound _ nonnegC
  intro x
  let w := residual T (S.starProjection x)
  let v := T.starProjection (residual S x)
  have wOrth : w ∈ Tᗮ := T.sub_starProjection_mem_orthogonal _
  have vMem : v ∈ T := T.starProjection_apply_mem _
  have orth : inner ℝ w v = 0 := (real_inner_comm _ _).trans ((T.mem_orthogonal w).mp wOrth v vMem)
  have effect : (S.starProjection-T.starProjection) x = w-v := by
    simp only [w,v,residual,ContinuousLinearMap.sub_apply,map_sub]
    abel
  have first :
      ‖w‖ ≤ C*‖S.starProjection x‖ :=
    (onS _ (S.starProjection_apply_mem x)).trans
      (mul_le_mul_of_nonneg_right (le_max_left A B) (norm_nonneg _))
  have second :
      ‖v‖ ≤ C*‖residual S x‖ :=
    (reverse_leak_on_orthogonal S T B nonnegB onT _ (S.sub_starProjection_mem_orthogonal x)).trans
      (mul_le_mul_of_nonneg_right (le_max_right A B) (norm_nonneg _))
  have square : ‖(S.starProjection-T.starProjection) x‖^2 ≤ (C*‖x‖)^2 := by
    calc
      _ = ‖w‖^2+‖v‖^2 := by rw [effect,norm_sub_sq_real,orth]; ring
      _ ≤ (C*‖S.starProjection x‖)^2 + (C*‖residual S x‖)^2 :=
        add_le_add
          ((sq_le_sq₀ (norm_nonneg _) (mul_nonneg nonnegC (norm_nonneg _))).2 first)
          ((sq_le_sq₀ (norm_nonneg _) (mul_nonneg nonnegC (norm_nonneg _))).2 second)
      _ = C^2*(‖S.starProjection x‖^2+‖residual S x‖^2) := by ring
      _ = _ := by rw [projection_squares,mul_pow]
  exact (sq_le_sq₀ (norm_nonneg _) (mul_nonneg nonnegC (norm_nonneg _))).mp square

theorem projection_gap_at_most_one (S T : Submodule ℝ E) [S.HasOrthogonalProjection] [T.HasOrthogonalProjection] :
    ‖S.starProjection-T.starProjection‖ ≤ 1 := by
  have h := projection_gap_max_bound S T 1 1 (by norm_num) (by norm_num)
    (fun x _ => by simpa only [one_mul] using orthogonal_residual_is_contractive T x)
    (fun x _ => by simpa only [one_mul] using orthogonal_residual_is_contractive S x)
  simpa only [max_self] using h

end KAM.WeightedAffineTransfer
