import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

open Finset Real
noncomputable section
namespace ErrorGeometry
variable {I D : Type*} [Fintype I] [Fintype D]

def inner (r : I → D → ℝ) (i j : I) := ∑ d, r i d * r j d
def gap (r : I → D → ℝ) (i j : I) := ∑ d, (r i d - r j d) ^ 2
def avg (w f : I → I → ℝ) := ∑ i, ∑ j, w i j * f i j
def pot (w f : I → I → ℝ) (t : ℝ) := ∑ i, ∑ j, w i j * exp (t * (- f i j))
def score (w f : I → I → ℝ) (t : ℝ) := -log (pot w f t)

omit [Fintype I] in
theorem expand_gap (r : I → D → ℝ) (i j : I) :
    gap r i j = inner r i i + inner r j j - 2 * inner r i j := by
  simp only [gap, inner, Finset.mul_sum, ← sum_add_distrib, ← sum_sub_distrib]
  apply sum_congr rfl
  intro d _
  ring

theorem weighted_gap (w : I → I → ℝ) (r : I → D → ℝ) :
    avg w (gap r) = (∑ i, (∑ j, w i j) * inner r i i) +
      (∑ j, (∑ i, w i j) * inner r j j) - 2 * avg w (inner r) := by
  have col : (∑ i, ∑ j, w i j * inner r j j) = ∑ j, (∑ i, w i j) * inner r j j := by
    rw [sum_comm]
    simp only [sum_mul]
  have fac (i j : I) : w i j * (2 * inner r i j) = 2 * (w i j * inner r i j) := by ring
  rw [← col]
  simp only [avg, expand_gap, mul_sub, mul_add, fac, sum_add_distrib, sum_sub_distrib,
    Finset.mul_sum, Finset.sum_mul]

theorem potential_deriv (w f : I → I → ℝ) :
    HasDerivAt (pot w f) (-avg w f) 0 := by
  have term (i j : I) : HasDerivAt (fun t : ℝ => w i j * exp (t * (-f i j)))
      (-(w i j * f i j)) 0 := by
    simpa using (((hasDerivAt_id' (0 : ℝ)).mul_const (-f i j)).exp.const_mul (w i j))
  simpa only [pot, avg, sum_neg_distrib] using HasDerivAt.fun_sum (u := univ)
    (fun i _ => HasDerivAt.fun_sum (u := univ) (fun j _ => term i j))

theorem entropy_deriv (w f : I → I → ℝ) (hw : ∑ i, ∑ j, w i j = 1) :
    HasDerivAt (score w f) (avg w f) 0 := by
  have h : pot w f 0 = 1 := by simp [pot, hw]
  have nz : pot w f 0 ≠ 0 := by rw [h]; exact one_ne_zero
  simpa only [score, h, div_one, neg_neg] using ((potential_deriv w f).log nz).neg

theorem matched_slope (u w : I → I → ℝ) (r : I → D → ℝ)
    (hu : ∑ i, ∑ j, u i j = 1) (hw : ∑ i, ∑ j, w i j = 1)
    (row : ∀ i, ∑ j, u i j = ∑ j, w i j)
    (col : ∀ j, ∑ i, u i j = ∑ i, w i j) :
    HasDerivAt (fun t => score u (gap r) t - score w (gap r) t)
      (-2 * (avg u (inner r) - avg w (inner r))) 0 := by
  refine ((entropy_deriv u (gap r) hu).sub (entropy_deriv w (gap r) hw)).congr_deriv ?_
  simp only [weighted_gap, row, col]
  ring

#print axioms expand_gap
#print axioms weighted_gap
#print axioms potential_deriv
#print axioms entropy_deriv
#print axioms matched_slope

def evenScore (k : ℝ) := -log ((4 + k) / 5)
def splitScore (k : ℝ) := -log ((4 + (1 + k ^ 4) / 2) / 5)

theorem broad_order : evenScore (7 / 8) < splitScore (7 / 8) := by
  unfold evenScore splitScore
  exact neg_lt_neg (Real.log_lt_log (by norm_num) (by norm_num))

theorem narrow_order : splitScore (1 / 4) < evenScore (1 / 4) := by
  unfold evenScore splitScore
  exact neg_lt_neg (Real.log_lt_log (by norm_num) (by norm_num))

#print axioms broad_order
#print axioms narrow_order
end ErrorGeometry
