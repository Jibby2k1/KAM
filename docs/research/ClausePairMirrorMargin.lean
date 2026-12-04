import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
## Mirror penalties in the generated two-clause SiLU scorer

Two joint clause relabelings yield the same stock margin. Their learned
raw margins can differ by an odd component. The strict endpoint can fail
even when the average of the two margins has the correct sign.
-/

open scoped BigOperators

namespace KAM.ClausePairMirrorMargin

noncomputable def silu (x : ℝ) : ℝ :=
  x / (1 + Real.exp (-x))

theorem silu_sub_neg (x : ℝ) : silu x - silu (-x) = x := by
  unfold silu
  rw [neg_neg, Real.exp_neg]
  have hx : 0 < Real.exp x := Real.exp_pos x
  have hxInv : 0 < (Real.exp x)⁻¹ := inv_pos.mpr hx
  field_simp [hx.ne', (add_pos zero_lt_one hx).ne', (add_pos zero_lt_one hxInv).ne']
  ring

noncomputable def evenPart (x : ℝ) : ℝ :=
  (silu x + silu (-x)) / 2

theorem evenPart_reflect (x : ℝ) : evenPart (-x) = evenPart x := by
  unfold evenPart
  rw [neg_neg, add_comm (silu (-x)) (silu x)]

theorem silu_eq_even_add_half (x : ℝ) : silu x = evenPart x + x / 2 := by
  unfold evenPart
  linarith only [silu_sub_neg x]

/-- Output weight includes the branch's per-coordinate RMS scaling. -/
noncomputable def score {J : Type*} [Fintype J] (w x y : J → ℝ) : ℝ :=
  ∑ j, w j * (silu (x j + y j) - silu (x j - y j))

noncomputable def evenScore {J : Type*} [Fintype J] (w x y : J → ℝ) : ℝ :=
  ∑ j, w j * (evenPart (x j + y j) - evenPart (x j - y j))

noncomputable def oddScore {J : Type*} [Fintype J] (w y : J → ℝ) : ℝ :=
  ∑ j, w j * y j

theorem score_eq_even_add_odd {J : Type*} [Fintype J] (w x y : J → ℝ) :
    score w x y = evenScore w x y + oddScore w y := by
  unfold score evenScore oddScore
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl ?_
  intro j _
  rw [silu_eq_even_add_half (x j + y j), silu_eq_even_add_half (x j - y j)]
  ring

theorem reflected_score_eq_even_sub_odd {J : Type*} [Fintype J] (w x y : J → ℝ) :
    score w (fun j => -x j) (fun j => -y j) = evenScore w x y - oddScore w y := by
  rw [score_eq_even_add_odd]
  unfold evenScore oddScore
  simp only [mul_neg, Finset.sum_neg_distrib, sub_eq_add_neg]
  congr 1
  refine Finset.sum_congr rfl ?_
  intro j _
  rw [show -x j + -y j = -(x j + y j) by ring,
    show -x j + -(-y j) = -(x j + -y j) by ring,
    evenPart_reflect, evenPart_reflect]

/-- At a strictly positive center, the exact rescue interval is
`0 < center ≤ |odd|`. Ties in either original mirror count as failure. -/
theorem strict_mirrors_iff (center odd : ℝ) :
    (0 < center + odd ∧ 0 < center - odd) ↔ |odd| < center := by
  rw [abs_lt]
  constructor
  · rintro ⟨h₁, h₂⟩
    exact ⟨by linarith only [h₁], by linarith only [h₂]⟩
  · rintro ⟨h₁, h₂⟩
    exact ⟨by linarith only [h₁], by linarith only [h₂]⟩

/-- Shared stock and label orientation stay fixed across the two relabelings. -/
theorem strict_generated_pair_iff {J : Type*} [Fintype J]
    (w x y : J → ℝ) (stock direction : ℝ) :
    (0 < direction * (stock + score w x y) ∧
      0 < direction * (stock + score w (fun j => -x j) (fun j => -y j))) ↔
        |direction * oddScore w y| < direction * (stock + evenScore w x y) := by
  rw [score_eq_even_add_odd, reflected_score_eq_even_sub_odd]
  rw [show direction * (stock + (evenScore w x y + oddScore w y)) =
    direction * (stock + evenScore w x y) + direction * oddScore w y by ring]
  rw [show direction * (stock + (evenScore w x y - oddScore w y)) =
    direction * (stock + evenScore w x y) - direction * oddScore w y by ring]
  exact strict_mirrors_iff _ _

#print axioms silu_sub_neg
#print axioms evenPart_reflect
#print axioms silu_eq_even_add_half
#print axioms score_eq_even_add_odd
#print axioms reflected_score_eq_even_sub_odd
#print axioms strict_mirrors_iff
#print axioms strict_generated_pair_iff

end KAM.ClausePairMirrorMargin
