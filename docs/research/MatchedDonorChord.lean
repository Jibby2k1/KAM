import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Tactic.Ring

/-!
A placebo direction in the plane of a native unit read and an orthogonal
unit direction can match the norm and displacement of a donor direction.
The squared half-product identity explains the stable construction of the
sine coefficient from the sum and difference norms.
-/
namespace KAM.MatchedDonorChord

open scoped RealInnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- The product of the sum and difference norms gives the sine magnitude
for unit vectors. The identity uses exact real arithmetic. -/
theorem chord_half_product_squared (native donor : E)
    (hn : ‖native‖ = 1) (hd : ‖donor‖ = 1) :
    (‖native + donor‖ * ‖native - donor‖ / 2)^2 = 1 - ⟪native, donor⟫ ^ 2 := by
  calc
    _ = (‖native + donor‖ ^ 2 * ‖native - donor‖ ^ 2) / 4 := by ring
    _ = _ := by rw [norm_add_sq_real, norm_sub_sq_real, hn, hd]; ring

/-- Rotating into an orthogonal unit direction preserves unit norm and
matches the donor's squared displacement from the native direction. -/
theorem ambient_norm_and_chord_match (native donor ambient : E)
    (hn : ‖native‖ = 1) (hd : ‖donor‖ = 1) (ha : ‖ambient‖ = 1)
    (ortho : ⟪native, ambient⟫ = 0) :
    let c := ⟪native, donor⟫
    let s := ‖native + donor‖ * ‖native - donor‖ / 2
    let placebo := c • native + s • ambient
    ‖placebo‖ ^ 2 = 1 ∧ ‖native - placebo‖ ^ 2 = ‖native - donor‖ ^ 2 := by
  let c := ⟪native, donor⟫
  let s := ‖native + donor‖ * ‖native - donor‖ / 2
  change ‖c • native + s • ambient‖ ^ 2 = 1 ∧
    ‖native - (c • native + s • ambient)‖ ^ 2 = ‖native - donor‖ ^ 2
  have hs : s ^ 2 = 1 - c ^ 2 := chord_half_product_squared native donor hn hd
  have hnorm : ‖c • native + s • ambient‖ ^ 2 = 1 := by
    rw [norm_add_sq_real, norm_smul, norm_smul, real_inner_smul_left,
      real_inner_smul_right, ortho, hn, ha, Real.norm_eq_abs, Real.norm_eq_abs]
    simp only [mul_one, mul_zero, add_zero, sq_abs]
    rw [hs]
    ring
  have hinner : ⟪native, c • native + s • ambient⟫ = c := by
    rw [inner_add_right, real_inner_smul_right, real_inner_smul_right, ortho,
      real_inner_self_eq_norm_sq, hn]
    ring
  refine ⟨hnorm, ?_⟩
  rw [norm_sub_sq_real, norm_sub_sq_real, hinner, hnorm, hd]
  simp [c]

end KAM.MatchedDonorChord
