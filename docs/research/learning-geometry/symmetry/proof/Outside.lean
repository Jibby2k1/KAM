import Precision
open Real Finset
noncomputable section
namespace Roles

-- One external query 0 and a bank of three rows 1, 2, 3.
-- All legal assignments for that query are included.
def outside (f : Term (Fin 4)) :=
  (f 0 1 2 3 + f 0 2 1 3 + f 0 3 1 2) / 3

def feature (θ : ℝ) (i : Fin 4) : ℝ := if i = 0 ∨ i = 3 then θ else 0
def kernel (θ : ℝ) (i j : Fin 4) := feature θ i * feature θ j

-- Uniform binary forecasts. The observed class is index 0 except at row 3.
def error (i : Fin 4) (d : Fin 2) : ℝ :=
  (if (if i = 3 then 1 else 0 : Fin 2) = d then 1 else 0) - 1/2

def table := gram error
def gain (θ : ℝ) := ((2 : ℝ)/3) * (sigmoid (θ*θ) - 1/2)

theorem query_outside (θ : ℝ) :
    outside (query (kernel θ) table) = -gain θ := by
  simp +decide [outside, query, table, gram, error, prob, odds, kernel, feature, Fin.sum_univ_two]
  rw [sigmoid_reverse]
  unfold gain
  ring

theorem reference_outside (θ : ℝ) :
    outside (reference (kernel θ) table) = gain θ := by
  simp +decide [outside, reference, table, gram, error, prob, odds, kernel, feature, Fin.sum_univ_two]
  rw [sigmoid_reverse]
  unfold gain
  ring

theorem gain_positive : 0 < gain 1 := by
  have h : 1 < exp 1 := Real.one_lt_exp_iff.mpr (by norm_num)
  have h1 : 0 < 1 + exp 1 := by linarith
  unfold gain sigmoid
  rw [one_mul]
  apply mul_pos (by norm_num)
  apply sub_pos.mpr
  rw [lt_div_iff₀ h1]
  linarith

theorem opposite_scores :
    outside (query (kernel 1) table) < 0 ∧ 0 < outside (reference (kernel 1) table) := by
  rw [query_outside, reference_outside]
  exact ⟨neg_neg_of_pos gain_positive, gain_positive⟩

theorem identical_agreement (p x y v w : ℝ)
    (h : exp x + exp y = exp v + exp w) :
    (p * (exp x + exp y) + (1-p) * (exp v + exp w)) =
    ((1/2) * (exp x + exp y) + (1-1/2) * (exp v + exp w)) := by
  rw [h]
  ring

theorem unchanged_ratio (p x y v w t : ℝ) (h : (x = v ∧ y = w) ∨ (x = w ∧ y = v)) :
    ratio p x y v w t = ratio (1/2) x y v w t := by
  unfold ratio
  rw [identical_agreement]
  rcases h with ⟨rfl,rfl⟩ | ⟨rfl,rfl⟩
  · rfl
  · rw [add_comm]

theorem entropy_outside (θ t : ℝ) : outside (saving (kernel θ) table t) = 0 := by
  have zero (q r a b : Fin 4) (h :
      (distSq table q a = distSq table q b ∧ distSq table r b = distSq table r a) ∨
      (distSq table q a = distSq table r a ∧ distSq table r b = distSq table q b)) :
      saving (kernel θ) table t q r a b = 0 := by
    dsimp [saving]
    rw [unchanged_ratio _ _ _ _ _ _ h, sub_self]
  have hab : saving (kernel θ) table t 0 1 2 3 = 0 := by
    apply zero
    right
    simp +decide [distSq, table, gram, error, Fin.sum_univ_two]
  have hbc : saving (kernel θ) table t 0 2 1 3 = 0 := by
    apply zero
    right
    simp +decide [distSq, table, gram, error, Fin.sum_univ_two]
  have hca : saving (kernel θ) table t 0 3 1 2 = 0 := by
    apply zero
    left
    simp +decide [distSq, table, gram, error, Fin.sum_univ_two]
  rw [outside, hab, hbc, hca]
  norm_num

def slope := ((2:ℝ)/3) * (2*exp 1 / (1+exp 1)^2)

theorem slope_positive : 0 < slope := by
  have h := exp_pos 1
  have hh : 0 < 1 + exp 1 := by linarith
  exact mul_pos (by norm_num) (div_pos (mul_pos (by norm_num) h) (pow_pos hh _))

theorem gain_derivative : HasDerivAt gain slope 1 := by
  have h := ((hasDerivAt_id' (1 : ℝ)).fun_mul (hasDerivAt_id' 1)).exp
  have hn : (1:ℝ) + exp (1*1) ≠ 0 := (add_pos zero_lt_one (exp_pos _)).ne'
  refine (((h.fun_div (h.const_add 1) hn).sub_const (1/2)).const_mul (2/3)).congr_deriv ?_
  unfold slope
  simp only [one_mul]
  ring

theorem opposite_derivatives :
    HasDerivAt (fun θ => outside (query (kernel θ) table)) (-slope) 1 ∧
    HasDerivAt (fun θ => outside (reference (kernel θ) table)) slope 1 := by
  simp_rw [query_outside, reference_outside]
  exact ⟨gain_derivative.neg, gain_derivative⟩

def edit (θ : ℝ) (d : Fin 2) :=
  outside (fun q r a b =>
    (prob (kernel θ) q r a b - 1/2) * (error a d - error b d))

theorem actual_edit (θ : ℝ) : edit θ 0 = -gain θ ∧ edit θ 1 = gain θ := by
  simp +decide [edit, outside, error, prob, odds, kernel, feature, gain]
  rw [sigmoid_reverse]
  constructor <;> ring

def logSaving (θ : ℝ) :=
  log (exp (edit θ 0) / (exp (edit θ 0) + exp (edit θ 1))) - log (1/2)

theorem worse_forecast : logSaving 1 < 0 := by
  rw [logSaving, (actual_edit 1).1, (actual_edit 1).2]
  apply sub_neg.mpr
  have h := exp_pos (-gain 1)
  have hd := add_pos h (exp_pos (gain 1))
  apply Real.log_lt_log (div_pos h hd)
  rw [div_lt_iff₀ hd]
  have hlt := Real.exp_lt_exp.mpr (show -gain 1 < gain 1 by linarith [gain_positive])
  linarith

#print axioms query_outside
#print axioms reference_outside
#print axioms gain_positive
#print axioms opposite_scores
#print axioms identical_agreement
#print axioms unchanged_ratio
#print axioms entropy_outside
#print axioms slope_positive
#print axioms gain_derivative
#print axioms opposite_derivatives
#print axioms actual_edit
#print axioms worse_forecast

end Roles
