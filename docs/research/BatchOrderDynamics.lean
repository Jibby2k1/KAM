import Mathlib.Analysis.Normed.Module.Basic
import Mathlib.Algebra.Module.LinearMap.Basic
import Mathlib.Tactic.Abel
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
### A two-step batch-order swap

One gradient update has the same form in both orderings. Swapping two
successive batches changes the point where the second gradient is evaluated.
The exact difference is a finite difference along the two first-step
displacements. Local gradient variation suffices for a quadratic norm bound.
Affine gradients turn the same identity into an exact curvature term.

The state is a parameter vector. These proofs are for two plain gradient
steps starting at the same state with an equal learning rate. They do not
cover the optimizer state or the scheduling policy of an AdamW experiment.
-/
namespace KAM.BatchOrderDynamics

open scoped Real

variable {E : Type*} [AddCommGroup E] [Module ℝ E]

def gdStep (η : ℝ) (gradient : E → E) (x : E) : E :=
  x - η • gradient x

def orderDifference (η : ℝ) (a b : E → E) (x : E) : E :=
  gdStep η b (gdStep η a x) - gdStep η a (gdStep η b x)

theorem swap_finite_difference (η : ℝ) (a b : E → E) (x : E) :
    orderDifference η a b x =
      η • ((b x - b (gdStep η a x)) - (a x - a (gdStep η b x))) := by
  unfold orderDifference gdStep
  rw [smul_sub, smul_sub, smul_sub]
  abel

theorem constant_gradients_commute (η : ℝ) (a b x : E) :
    orderDifference η (fun _ => a) (fun _ => b) x = 0 := by
  rw [swap_finite_difference]
  simp

theorem affine_swap_exact (η : ℝ) (A B : E →ₗ[ℝ] E) (a b x : E) :
    orderDifference η (fun z => A z + a) (fun z => B z + b) x =
      (η * η) • (B (A x + a) - A (B x + b)) := by
  rw [swap_finite_difference]
  simp only [gdStep, LinearMap.map_sub, LinearMap.map_smul]
  have hb : B x + b - (B x - η • B (A x + a) + b) = η • B (A x + a) := by abel
  have ha : A x + a - (A x - η • A (B x + b) + a) = η • A (B x + b) := by abel
  rw [hb, ha, ← smul_sub, smul_smul]

theorem shared_curvature_swap_exact (η : ℝ) (H : E →ₗ[ℝ] E) (a b x : E) :
    orderDifference η (fun z => H z + a) (fun z => H z + b) x =
      (η * η) • H (a-b) := by
  rw [affine_swap_exact]
  simp only [LinearMap.map_add, LinearMap.map_sub]
  congr 1
  abel

private def exampleA (x : ℝ × ℝ) : ℝ × ℝ := (x.1 + 1, x.2)

private def exampleB (x : ℝ × ℝ) : ℝ × ℝ := (2*x.1, x.2 + 1)

/-- Nonzero, orthogonal first-step gradients can still give a nonzero order effect. -/
theorem orthogonal_first_gradients_noncommuting :
    let x : ℝ × ℝ := (0,0)
    let a := exampleA x
    let b := exampleB x
    a.1*b.1 + a.2*b.2 = 0 ∧ a ≠ 0 ∧ b ≠ 0 ∧
      orderDifference (1/10) exampleA exampleB x ≠ 0 := by
  change ((0+1:ℝ)* (2*0) + 0*(0+1)=0) ∧
    ((0+1:ℝ), (0:ℝ)) ≠ 0 ∧ ((2*0:ℝ), (0+1:ℝ)) ≠ 0 ∧ _
  refine ⟨by norm_num, ?_, ?_, ?_⟩
  · intro h
    have hx := congrArg Prod.fst h
    norm_num at hx
  · intro h
    have hy := congrArg Prod.snd h
    norm_num at hy
  · intro h
    have hx := congrArg Prod.fst h
    norm_num [orderDifference, gdStep, exampleA, exampleB] at hx

section MetricBound

variable {F : Type*} [NormedAddCommGroup F] [NormedSpace ℝ F]

/-- Only the two actually visited displacements enter this bound. -/
theorem two_step_swap_norm_bound (η : ℝ) (hη : 0 ≤ η) (a b : F → F) (x : F)
    (La Lb : ℝ)
    (ha : ‖a x - a (gdStep η b x)‖ ≤ La * (η * ‖b x‖))
    (hb : ‖b x - b (gdStep η a x)‖ ≤ Lb * (η * ‖a x‖)) :
    ‖orderDifference η a b x‖ ≤ η^2 * (Lb * ‖a x‖ + La * ‖b x‖) := by
  rw [swap_finite_difference, norm_smul, Real.norm_eq_abs, abs_of_nonneg hη]
  have h' := norm_sub_le (b x - b (gdStep η a x)) (a x - a (gdStep η b x))
  have bound := le_trans h' (add_le_add hb ha)
  calc
    η * ‖(b x - b (gdStep η a x)) - (a x - a (gdStep η b x))‖
      ≤ η * (Lb * (η * ‖a x‖) + La * (η * ‖b x‖)) :=
        mul_le_mul_of_nonneg_left bound hη
    _ = η^2 * (Lb * ‖a x‖ + La * ‖b x‖) := by ring

end MetricBound

end KAM.BatchOrderDynamics
