import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.LinearAlgebra.Matrix.Rank
import Mathlib.Tactic.Positivity

/-!
### Function preservation and derivative pathways at residual initialization

The lifted feature map may be nonlinear. The derivative theorems concern scalar
coordinate paths, with other parameters held fixed as specified.
-/

namespace KAM.AdapterInitialization

def residual {X Z Y : Type*} [AddCommMonoid Z] [Module ℝ Z] [AddCommMonoid Y] [Module ℝ Y]
    (base : X → Y) (hidden : X → Z) (outward : Z →ₗ[ℝ] Y) : X → Y :=
  fun x => base x + outward (hidden x)

/-- A zero output map preserves the original input-output function. -/
theorem residual_zero {X Z Y : Type*} [AddCommMonoid Z] [Module ℝ Z] [AddCommMonoid Y] [Module ℝ Y]
    (base : X → Y) (hidden : X → Z) : residual base hidden 0 = base := by
  funext x
  simp [residual]

/-- With zero output, arbitrary changes to the hidden features are invisible. -/
theorem zero_outward_ignores_features
    {X Z Y : Type*} [AddCommMonoid Z] [Module ℝ Z] [AddCommMonoid Y] [Module ℝ Y]
    (base : X → Y) (left right : X → Z) : residual base left 0 = residual base right 0 := by
  rw [residual_zero, residual_zero]

/-- The derivative along a base-parameter path is preserved at exact zero residual output. -/
theorem initial_base_derivative {f hidden : ℝ → ℝ} {d t : ℝ}
    (base : HasDerivAt f d t) : HasDerivAt (fun x => f x + 0 * hidden x) d t := by
  simpa using base

/-- An outward scalar can receive first-order signal when its hidden coordinate is nonzero. -/
theorem initial_outward_gradient (base hidden slope : ℝ) (loss : ℝ → ℝ)
    (sensitive : HasDerivAt loss slope base) :
    HasDerivAt (fun w => loss (base + w * hidden)) (slope * hidden) 0 := by
  let branch : ℝ → ℝ := fun w => base + w * hidden
  have gate : HasDerivAt branch hidden (0 : ℝ) := by
    simpa [branch] using ((hasDerivAt_id (0 : ℝ)).mul_const hidden).const_add base
  have lossAt : HasDerivAt loss slope (branch 0) := by simpa [branch] using sensitive
  exact lossAt.comp (0 : ℝ) gate

/-- A zero outward scalar blocks all derivatives into a hidden scalar path. -/
theorem initial_inward_gradient_zero (base : ℝ) (features : ℝ → ℝ) (t : ℝ) :
    HasDerivAt (fun x => base + 0 * features x) 0 t := by
  simpa using (hasDerivAt_const t base)

/-- If both factors are zero, every differentiable factor path has zero first derivative. -/
theorem double_zero_path_gradient {outward hidden : ℝ → ℝ} {a b t : ℝ}
    (ha : HasDerivAt outward a t) (hb : HasDerivAt hidden b t) (zeroA : outward t = 0) (zeroB : hidden t = 0) :
    HasDerivAt (fun x => outward x * hidden x) 0 t := by
  simpa [zeroA, zeroB] using ha.mul hb

/-- Arbitrarily nonlinear hidden features still give a correction matrix of bounded rank. -/
theorem correction_rank {Input Output : Type*} [Fintype Input] [Fintype Output] {width : ℕ}
    (features : Matrix Input (Fin width) ℝ) (outward : Matrix (Fin width) Output ℝ) :
    (features * outward).rank ≤ width :=
  (Matrix.rank_mul_le_left features outward).trans
    ((Matrix.rank_le_card_width features).trans (Fintype.card_fin width).le)

end KAM.AdapterInitialization
