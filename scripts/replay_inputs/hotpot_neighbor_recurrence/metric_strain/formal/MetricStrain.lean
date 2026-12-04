import Mathlib.Algebra.BigOperators.Field
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

namespace KAM.MetricStrain

open scoped BigOperators

variable {I : Type*} [Fintype I] [Nonempty I]

private theorem cardinality_ne_zero : (Fintype.card I : ℝ) ≠ 0 := by
  exact_mod_cast (Fintype.card_pos (α := I)).ne'

noncomputable def average (f : I → ℝ) : ℝ := (∑ j, f j) / (Fintype.card I : ℝ)

theorem average_const (c : ℝ) : average (fun _ : I => c) = c := by
  have hn := cardinality_ne_zero (I := I)
  simp only [average, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  field_simp [hn]

omit [Nonempty I] in
theorem average_add (f g : I → ℝ) : average (fun i => f i + g i) = average f + average g := by
  simp only [average, Finset.sum_add_distrib, add_div]

omit [Nonempty I] in
theorem average_sub (f g : I → ℝ) : average (fun i => f i - g i) = average f - average g := by
  simp only [average, Finset.sum_sub_distrib, sub_div]

omit [Nonempty I] in
theorem average_scale (f : I → ℝ) (a : ℝ) : average (fun i => a * f i) = a * average f := by
  unfold average
  rw [← Finset.mul_sum, mul_div_assoc]

noncomputable def squareDistance (gram : I → I → ℝ) (i j : I) : ℝ :=
  gram i i + gram j j - 2 * gram i j

noncomputable def doubleCenter (d : I → I → ℝ) (i j : I) : ℝ :=
  d i j - average (d i) - average (fun a => d a j) + average (fun a => average (d a))

/-- On centered coordinates, double-centering the squared distances gives
minus twice the Gram matrix. The needed centering is precisely row and
column averages equal to zero. -/
theorem doubleCenter_squareDistance (gram : I → I → ℝ)
    (row : ∀ i, average (gram i) = 0) (col : ∀ j, average (fun i => gram i j) = 0)
    (i j : I) : doubleCenter (squareDistance gram) i j = -2 * gram i j := by
  let m := average (fun a => gram a a)
  have rowD (x : I) : average (squareDistance gram x) = gram x x + m := by
    unfold squareDistance
    rw [average_sub, average_add, average_const, average_scale, row x, mul_zero, sub_zero]
  have colD (y : I) : average (fun x => squareDistance gram x y) = m + gram y y := by
    unfold squareDistance
    rw [average_sub, average_add, average_const, average_scale, col y, mul_zero, sub_zero]
  have allD : average (fun x => average (squareDistance gram x)) = m + m := by
    have r : (fun x => average (squareDistance gram x)) = fun x => gram x x + m := funext rowD
    rw [r, average_add, average_const]
  unfold doubleCenter
  rw [rowD, colD, allD]
  unfold squareDistance
  ring

omit [Nonempty I] in
theorem doubleCenter_scale (d : I → I → ℝ) (a : ℝ) (i j : I) :
    doubleCenter (fun x y => a * d x y) i j = a * doubleCenter d i j := by
  have simpl : (fun x => average (fun y => a * d x y)) = fun x => a * average (d x) := by
    funext x
    exact average_scale (d x) a
  unfold doubleCenter
  rw [average_scale, average_scale, simpl, average_scale]
  ring

/-- Equal squared pairwise distances up to scaling imply the same
scaling of centered Gram entries, without fitting any coordinate map. -/
theorem squared_distance_scale_implies_gram_scale (old new : I → I → ℝ) (a : ℝ)
    (oldRow : ∀ i, average (old i) = 0) (oldCol : ∀ j, average (fun i => old i j) = 0)
    (newRow : ∀ i, average (new i) = 0) (newCol : ∀ j, average (fun i => new i j) = 0)
    (distanceScale : ∀ i j, squareDistance new i j = a * squareDistance old i j) (i j : I) :
    new i j = a * old i j := by
  have f : squareDistance new = fun x y => a * squareDistance old x y := by
    funext x y
    exact distanceScale x y
  have h := doubleCenter_squareDistance new newRow newCol i j
  rw [f, doubleCenter_scale, doubleCenter_squareDistance old oldRow oldCol i j] at h
  linarith

noncomputable def scaleLoss {P : Type*} (pairs : Finset P) (before after : P → ℝ) (a : ℝ) : ℝ :=
  ∑ i ∈ pairs, (a * before i - after i)^2

noncomputable def squareNorm {P : Type*} (pairs : Finset P) (before : P → ℝ) : ℝ :=
  ∑ i ∈ pairs, (before i)^2

noncomputable def cross {P : Type*} (pairs : Finset P) (before after : P → ℝ) : ℝ :=
  ∑ i ∈ pairs, before i * after i

theorem scaleLoss_expand {P : Type*} (pairs : Finset P) (before after : P → ℝ) (a : ℝ) :
    scaleLoss pairs before after a =
      a^2 * squareNorm pairs before - 2 * a * cross pairs before after + squareNorm pairs after := by
  unfold scaleLoss squareNorm cross
  simp only [Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro i _
  ring

/-- The one scalar training fit has an exact nonnegative excess-loss
formula. The theorem uses the scale from its fitting pairs only. -/
theorem scaleLoss_excess {P : Type*} (pairs : Finset P) (before after : P → ℝ)
    (nonzero : squareNorm pairs before ≠ 0) (a : ℝ) :
    scaleLoss pairs before after a -
      scaleLoss pairs before after (cross pairs before after / squareNorm pairs before) =
    squareNorm pairs before * (a - cross pairs before after / squareNorm pairs before)^2 := by
  rw [scaleLoss_expand, scaleLoss_expand]
  field_simp [nonzero]
  ring

theorem fitted_scale_is_nonneg {P : Type*} (pairs : Finset P) (before after : P → ℝ)
    (hbefore : ∀ i ∈ pairs, 0 ≤ before i) (hafter : ∀ i ∈ pairs, 0 ≤ after i) :
    0 ≤ cross pairs before after / squareNorm pairs before := by
  apply div_nonneg
  · exact Finset.sum_nonneg (fun i hi => mul_nonneg (hbefore i hi) (hafter i hi))
  · exact Finset.sum_nonneg (fun i _ => sq_nonneg (before i))

end KAM.MetricStrain

#print axioms KAM.MetricStrain.doubleCenter_squareDistance
#print axioms KAM.MetricStrain.squared_distance_scale_implies_gram_scale
#print axioms KAM.MetricStrain.scaleLoss_excess
#print axioms KAM.MetricStrain.fitted_scale_is_nonneg
