import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
Realized credit at a finite softmax output.
The observed token y belongs to C. The membership event is the realized
class itself, so C may be the complement of the remembered tokens.
A coordinate tilt is an additive perturbation to one logit.
-/
namespace CreditGeometry
noncomputable section
open Finset

variable {I : Type*} [Fintype I] [DecidableEq I]
variable {p : I → ℝ} {C : Finset I} {y : I}

def mass (p : I → ℝ) (C : Finset I) : ℝ := ∑ i ∈ C, p i
def cond (p : I → ℝ) (C : Finset I) (i : I) := if i ∈ C then p i / mass p C else 0
def unitAt (y i : I) : ℝ := if i = y then 1 else 0
def event (p : I → ℝ) (C : Finset I) (i : I) := p i - cond p C i
def token (p : I → ℝ) (C : Finset I) (y i : I) := cond p C i - unitAt y i

omit [Fintype I] [DecidableEq I] in
theorem mass_positive (hp : ∀ i, 0 < p i) (hy : y ∈ C) : 0 < mass p C :=
  (hp y).trans_le (single_le_sum (fun i _ => (hp i).le) hy)

theorem conditional_sum (hm : 0 < mass p C) : ∑ i, cond p C i = 1 := by
  unfold cond
  rw [sum_ite_mem, univ_inter]
  simp only [div_eq_mul_inv, ← sum_mul]
  exact mul_inv_cancel₀ hm.ne'

theorem unit_sum (y : I) : ∑ i, unitAt y i = 1 := by simp [unitAt]

omit [Fintype I] in
theorem score_split (p : I → ℝ) (C : Finset I) (y i : I) :
    event p C i + token p C y i = p i - unitAt y i := by
  unfold event token
  ring

theorem centered (h1 : ∑ i, p i = 1) (hm : 0 < mass p C) (y : I) :
    (∑ i, event p C i) = 0 ∧ (∑ i, token p C y i) = 0 := by
  simp only [event, token, sum_sub_distrib, h1, conditional_sum hm, unit_sum, sub_self, and_self]

section Derivative
-- Local inverse of the exponential on the positive half-line.
private lemma positive_log {x : ℝ} (hx : 0 < x) : HasDerivAt Real.log x⁻¹ x := by
  have he : HasDerivAt Real.exp x (Real.log x) := by
    simpa only [Real.exp_log hx] using Real.hasDerivAt_exp (Real.log x)
  apply HasDerivAt.of_local_left_inverse (Real.continuousAt_log hx.ne') he hx.ne'
  exact (lt_mem_nhds hx).mono (fun _ h => Real.exp_log h)

def partition (p : I → ℝ) (C : Finset I) (j : I) (t : ℝ) :=
  ∑ i ∈ C, p i * Real.exp (t * unitAt j i)

omit [Fintype I] in
theorem class_partial (hm : 0 < mass p C) (j : I) :
    HasDerivAt (fun t => Real.log (partition p C j t)) (cond p C j) 0 := by
  have h : HasDerivAt (partition p C j) (∑ i ∈ C, p i * unitAt j i) 0 := by
    apply HasDerivAt.fun_sum (A := fun i t => p i * Real.exp (t * unitAt j i))
    intro i _
    simpa using (((hasDerivAt_id' (0 : ℝ)).mul_const (unitAt j i)).exp.const_mul (p i))
  have he : partition p C j 0 = mass p C := by simp [partition, mass]
  have hl := (positive_log (show 0 < partition p C j 0 by rwa [he])).comp 0 h
  have hs : ∑ i ∈ C, p i * unitAt j i = if j ∈ C then p j else 0 := by
    simp [unitAt, mul_ite]
  rw [he, hs] at hl
  by_cases hj : j ∈ C <;> simpa [Function.comp_def, cond, hj, div_eq_mul_inv, mul_comm] using hl

/-- The event loss is log of the full partition minus log of the observed class partition.
The conditional loss is log of the class partition minus log of the singleton partition. -/
theorem gradient_pair (hp : ∀ i, 0 < p i) (h1 : ∑ i, p i = 1) (hy : y ∈ C) (j : I) :
    HasDerivAt (fun t => Real.log (partition p univ j t) - Real.log (partition p C j t))
      (event p C j) 0 ∧
    HasDerivAt (fun t => Real.log (partition p C j t) - Real.log (partition p {y} j t))
      (token p C y j) 0 := by
  have hd := class_partial (mass_positive hp hy) j
  have ha := class_partial (mass_positive hp (mem_univ y)) j
  have hb := class_partial (mass_positive hp (mem_singleton_self y)) j
  have hu : cond p univ j = p j := by simp [cond, mass, h1]
  have hs : cond p {y} j = unitAt y j := by
    by_cases h : j = y
    · subst j
      simp [cond, mass, unitAt, (hp y).ne']
    · simp [cond, unitAt, h]
  rw [hu] at ha
  rw [hs] at hb
  exact ⟨ha.fun_sub hd, hd.fun_sub hb⟩
end Derivative

/-- The categorical Fisher cometric on centered logit covectors. -/
def pair (p u v : I → ℝ) : ℝ := ∑ i, u i * v i / p i

omit [DecidableEq I] in
private lemma pair_swap (p u v : I → ℝ) : pair p u v = pair p v u := by
  exact sum_congr rfl fun i _ => by rw [mul_comm]

omit [DecidableEq I] in
private lemma pair_left_sub (p u v w : I → ℝ) :
    pair p (fun i => u i - v i) w = pair p u w - pair p v w := by
  simp only [pair, sub_mul, sub_div, sum_sub_distrib]

private lemma event_pair (p : I → ℝ) (C : Finset I) (v : I → ℝ) :
    pair p (event p C) v = pair p p v - pair p (cond p C) v :=
  pair_left_sub _ _ _ _

private lemma token_pair (p : I → ℝ) (C : Finset I) (y : I) (v : I → ℝ) :
    pair p (token p C y) v = pair p (cond p C) v - pair p (unitAt y) v :=
  pair_left_sub _ _ _ _

omit [DecidableEq I] in
theorem native_pair (hp : ∀ i, 0 < p i) (v : I → ℝ) :
    pair p p v = ∑ i, v i := by
  apply sum_congr rfl
  intro i _
  rw [mul_comm, mul_div_cancel_right₀ _ (hp i).ne']

theorem unit_pair (p v : I → ℝ) (y : I) : pair p (unitAt y) v = v y / p y := by
  simp [pair, unitAt, ite_mul, ite_div]

theorem conditional_pair (hp : ∀ i, 0 < p i) (C : Finset I) (v : I → ℝ) :
    pair p (cond p C) v = (∑ i ∈ C, v i) / mass p C := by
  have hi (i : I) : cond p C i * v i / p i = if i ∈ C then v i / mass p C else 0 := by
    by_cases h : i ∈ C
    · rw [if_pos h, cond, if_pos h, div_eq_mul_inv (p i) (mass p C), mul_assoc, mul_comm (p i),
        mul_div_cancel_right₀ _ (hp i).ne', mul_comm, div_eq_mul_inv]
    · simp [cond, h]
  simp only [pair, hi, sum_ite_mem, univ_inter, div_eq_mul_inv, ← sum_mul]

theorem conditional_square (hp : ∀ i, 0 < p i) (hm : 0 < mass p C) :
    pair p (cond p C) (cond p C) = 1 / mass p C := by
  rw [conditional_pair hp, ← conditional_sum hm]
  have h : ∑ i, cond p C i = ∑ i ∈ C, cond p C i := by
    apply (sum_subset (subset_univ C) ?_).symm
    exact fun i _ hn => by simp [cond, hn]
  rw [h]

theorem orthogonal (hp : ∀ i, 0 < p i) (hy : y ∈ C) :
    pair p (event p C) (token p C y) = 0 := by
  have hm := mass_positive hp hy
  rw [event_pair, pair_swap p p, token_pair, pair_swap p (cond p C) p,
    native_pair hp, conditional_sum hm, unit_pair, div_self (hp y).ne',
    pair_swap p (cond p C) (token _ _ _), token_pair, conditional_square hp hm,
    unit_pair, cond, if_pos hy, div_right_comm, div_self (hp y).ne']
  ring

theorem event_square (hp : ∀ i, 0 < p i) (h1 : ∑ i, p i = 1) (hm : 0 < mass p C) :
    pair p (event p C) (event p C) = 1 / mass p C - 1 := by
  rw [event_pair, pair_swap p p, event_pair, native_pair hp, h1,
    pair_swap p (cond p C) p, native_pair hp, conditional_sum hm,
    pair_swap p (cond p C) (event _ _), event_pair,
    native_pair hp, conditional_sum hm, conditional_square hp hm]
  ring

theorem token_square (hp : ∀ i, 0 < p i) (hy : y ∈ C) :
    pair p (token p C y) (token p C y) = 1 / p y - 1 / mass p C := by
  have hc : pair p (unitAt y) (cond p C) = 1 / mass p C := by
    rw [unit_pair, cond, if_pos hy, div_right_comm, div_self (hp y).ne']
  rw [token_pair, pair_swap p (cond p C), token_pair,
    conditional_square hp (mass_positive hp hy), hc, pair_swap p (unitAt y),
    token_pair, pair_swap p (cond p C), hc, unit_pair, unitAt, if_pos rfl]
  ring

/-- Reweighting either loss does not create a cross term at this output. -/
theorem weighted_energy (hp : ∀ i, 0 < p i) (h1 : ∑ i, p i = 1)
    (hy : y ∈ C) (r s : ℝ) :
    let g := fun i => r * event p C i + s * token p C y i
    pair p g g =
      r^2 * (1 / mass p C - 1) + s^2 * (1 / p y - 1 / mass p C) := by
  let e := event p C
  let c := token p C y
  let g := fun i => r * e i + s * c i
  have h : pair p g g = r^2 * pair p e e + 2*r*s * pair p e c + s^2 * pair p c c := by
    simp only [pair, mul_sum, ← sum_add_distrib]
    exact sum_congr rfl fun i _ => by dsimp [g]; ring
  dsimp only [e, c] at h
  rw [event_square hp h1 (mass_positive hp hy), token_square hp hy, orthogonal hp hy] at h
  simpa only [mul_zero, add_zero] using h

section Distortion

/-- Pullback squared norm of a linear map applied to a unit-coordinate pair.
The two inputs must be orthonormal in the source geometry. -/
def gram (a b d x y : ℝ) := a*x^2 + 2*d*x*y + b*y^2

def Bounds (a b d L U : ℝ) : Prop :=
  ∀ x y : ℝ, L*(x^2+y^2) ≤ gram a b d x y ∧ gram a b d x y ≤ U*(x^2+y^2)

/-- Test two rays whose individual images have equal norms. -/
theorem opposite_rays {a b d L U : ℝ} (h : Bounds a b d L U)
    (ha : 0 < a) (hb : 0 < b) :
    let n := (1 / Real.sqrt a)^2 + (1 / Real.sqrt b)^2
    let c := |d / (Real.sqrt a * Real.sqrt b)|
    L*n ≤ 2*(1-c) ∧ 2*(1+c) ≤ U*n := by
  let x := 1 / Real.sqrt a
  let y := 1 / Real.sqrt b
  have hx : a*x^2 = 1 := by
    dsimp [x]
    rw [div_pow, Real.sq_sqrt ha.le, one_pow, mul_div_cancel₀ _ ha.ne']
  have hy : b*y^2 = 1 := by
    dsimp [y]
    rw [div_pow, Real.sq_sqrt hb.le, one_pow, mul_div_cancel₀ _ hb.ne']
  let z := d / (Real.sqrt a * Real.sqrt b)
  have hz : d*x*y = z := by simp only [x, y, z, div_eq_mul_inv, mul_inv]; ring
  have pos := h x y
  have neg := h x (-y)
  have gp : gram a b d x y = 2*(1+z) := by
    unfold gram
    rw [hx,hy, mul_assoc 2 d x, mul_assoc 2 (d*x) y, hz]
    ring
  have gn : gram a b d x (-y) = 2*(1-z) := by
    unfold gram
    rw [hx,neg_sq,hy,mul_neg, mul_assoc 2 d x, mul_assoc 2 (d*x) y, hz]
    ring
  rw [gp] at pos
  rw [gn,neg_sq] at neg
  change L*(x^2+y^2) ≤ 2*(1-|z|) ∧ 2*(1+|z|) ≤ U*(x^2+y^2)
  rcases le_total 0 z with hs|hs
  · rw [abs_of_nonneg hs]
    exact ⟨neg.1, pos.2⟩
  · rw [abs_of_nonpos hs, sub_neg_eq_add, ← sub_eq_add_neg]
    exact ⟨pos.1, neg.2⟩

/-- A positive lower bound excludes collapse. The measured angle gives a necessary
minimum condition ratio for the squared norm on the two-dimensional span. -/
theorem distortion_lower_bound {a b d L U : ℝ} (h : Bounds a b d L U)
    (ha : 0 < a) (hb : 0 < b) (hL : 0 < L) :
    let c := |d / (Real.sqrt a * Real.sqrt b)|
    c < 1 ∧ (1+c)/(1-c) ≤ U/L := by
  let n := (1 / Real.sqrt a)^2 + (1 / Real.sqrt b)^2
  let c := |d / (Real.sqrt a * Real.sqrt b)|
  have hn : 0 < n := add_pos_of_pos_of_nonneg
    (pow_pos (one_div_pos.mpr (Real.sqrt_pos.mpr ha)) 2) (sq_nonneg _)
  obtain ⟨hlo,hhi⟩ := opposite_rays h ha hb
  have hc : 0 < 1-c := by linarith [mul_pos hL hn]
  have hU : 0 ≤ U := by
    have hz := (h 1 0).2
    simp [gram] at hz
    exact ha.le.trans hz
  refine ⟨sub_pos.mp hc,(div_le_div_iff₀ hc hL).mpr ?_⟩
  linarith [mul_le_mul_of_nonneg_left hlo hU, mul_le_mul_of_nonneg_right hhi hL.le]

/-- Equal column norms attain the lower bound. -/
theorem sharp_witness {c : ℝ} (h0 : 0 ≤ c) (h1 : c < 1) :
    Bounds 1 1 c (1-c) (1+c) ∧
    (1 + |c / (Real.sqrt 1 * Real.sqrt 1)|) / (1 - |c / (Real.sqrt 1 * Real.sqrt 1)|) =
      (1+c)/(1-c) ∧ 0 < 1-c := by
  refine ⟨?_, by simp [abs_of_nonneg h0], sub_pos.mpr h1⟩
  intro x y
  unfold gram
  constructor
  · linarith [mul_nonneg h0 (sq_nonneg (x+y))]
  · linarith [mul_nonneg h0 (sq_nonneg (x-y))]
end Distortion

omit [DecidableEq I] in
/-- The reciprocal probability action solves the singular Fisher equation on
centered covectors. Its solution may be shifted by a constant. -/
theorem fisher_inverse (hp : ∀ i, 0 < p i) {u : I → ℝ} (hu : ∑ i, u i = 0) (j : I) :
    p j * (u j / p j - ∑ i, p i * (u i / p i)) = u j := by
  simp only [fun i => mul_div_cancel₀ (u i) (hp i).ne', hu, sub_zero]

omit [DecidableEq I] in
theorem gauge_independent (p : I → ℝ) {v : I → ℝ} (hv : ∑ i, v i = 0)
    (u : I → ℝ) (t : ℝ) :
    (∑ i, v i * (u i / p i + t)) = pair p v u := by
  simp only [mul_add, sum_add_distrib, ← sum_mul, hv, zero_mul, add_zero, pair, ← mul_div_assoc]

end
end CreditGeometry

#print axioms CreditGeometry.mass_positive
#print axioms CreditGeometry.conditional_sum
#print axioms CreditGeometry.unit_sum
#print axioms CreditGeometry.score_split
#print axioms CreditGeometry.centered
#print axioms CreditGeometry.class_partial
#print axioms CreditGeometry.gradient_pair
#print axioms CreditGeometry.native_pair
#print axioms CreditGeometry.unit_pair
#print axioms CreditGeometry.conditional_pair
#print axioms CreditGeometry.conditional_square
#print axioms CreditGeometry.orthogonal
#print axioms CreditGeometry.event_square
#print axioms CreditGeometry.token_square
#print axioms CreditGeometry.weighted_energy
#print axioms CreditGeometry.opposite_rays
#print axioms CreditGeometry.distortion_lower_bound
#print axioms CreditGeometry.sharp_witness
#print axioms CreditGeometry.fisher_inverse
#print axioms CreditGeometry.gauge_independent
