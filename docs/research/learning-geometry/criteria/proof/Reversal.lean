import Potential

noncomputable section
namespace Witness
open Finset ErrorLaw

abbrev Row := Bool × Bool
def better (i : Row) : ℝ :=
  (if i.1 then 1 else -1) * (if i.2 then 1/10 else 3/10)
def worse (i : Row) : ℝ := if i.1 then 4/5 else -4/5
def forecast (r : Row → ℝ) (i : Row) := observation i.1 - r i
def correct (r : Row → ℝ) (i : Row) :=
  if i.1 then forecast r i else 1 - forecast r i

theorem calibrated_mean :
    mean (fun _ => 1/4) better = 0 ∧ mean (fun _ => 1/4) worse = 0 := by
  norm_num [mean, Fintype.sum_prod_type, Fintype.sum_bool, better, worse]

theorem probability_order (i : Row) :
    0 < correct worse i ∧ correct worse i < correct better i ∧ correct better i < 1 := by
  rcases i with ⟨a,b⟩
  cases a <;> cases b <;> norm_num [correct, forecast, observation, better, worse]

theorem nll_order (i : Row) :
    -Real.log (correct better i) < -Real.log (correct worse i) := by
  obtain ⟨h₁,h₂,_⟩ := probability_order i
  exact neg_lt_neg (Real.log_lt_log h₁ h₂)

def kernel (t x : ℝ) := Real.exp (-(t * x ^ 2))
def vi (t : ℝ) (r : Row → ℝ) := potential (fun _ _ => 1/16) (kernel t) r
def entropy (t : ℝ) (r : Row → ℝ) := -Real.log (vi t r)

theorem positive (t : ℝ) (r : Row → ℝ) : 0 < vi t r := by
  unfold vi potential
  apply sum_pos (fun i _ => ?_) univ_nonempty
  apply sum_pos (fun j _ => ?_) univ_nonempty
  exact mul_pos (by norm_num) (Real.exp_pos _)

theorem repeated_bound (t : ℝ) : 1/2 ≤ vi t worse := by
  have h : (∑ i : Row, ∑ j : Row, (1/16:ℝ) * (if i.1 = j.1 then 1 else 0)) = 1/2 := by
    norm_num [Fintype.sum_prod_type, Fintype.sum_bool]
  rw [← h, vi, potential]
  apply sum_le_sum
  intro i _
  apply sum_le_sum
  intro j _
  apply mul_le_mul_of_nonneg_left _ (by norm_num)
  split
  · rename_i eq
    simp [worse, eq, kernel]
  · exact (Real.exp_pos _).le

theorem separated (i j : Row) (h : i ≠ j) : 1/25 ≤ (better i - better j)^2 := by
  rcases i with ⟨a,b⟩
  rcases j with ⟨c,d⟩
  cases a <;> cases b <;> cases c <;> cases d <;> norm_num [better] at *

theorem distinct_bound {t : ℝ} (ht : 100 ≤ t) (i j : Row) (h : i ≠ j) :
    kernel t (better i - better j) ≤ 1/5 := by
  have hm : (100:ℝ)*(1/25) ≤ t * (better i - better j)^2 :=
    mul_le_mul ht (separated i j h) (by norm_num) (by linarith)
  have he : 5 ≤ Real.exp (t * (better i - better j)^2) := by
    linarith [Real.add_one_le_exp (t * (better i - better j)^2)]
  rw [kernel, Real.exp_neg, one_div]
  exact inv_anti₀ (by norm_num) he

theorem spread_bound {t : ℝ} (ht : 100 ≤ t) : vi t better ≤ 2/5 := by
  have h : (∑ i : Row, ∑ j : Row, (1/16:ℝ) * (if i = j then 1 else 1/5)) = 2/5 := by
    norm_num [Fintype.sum_prod_type, Fintype.sum_bool]
  rw [← h, vi, potential]
  apply sum_le_sum
  intro i _
  apply sum_le_sum
  intro j _
  apply mul_le_mul_of_nonneg_left _ (by norm_num)
  split
  · rename_i eq
    simp [eq, kernel]
  · rename_i ne
    exact distinct_bound ht i j ne

theorem reversal {t : ℝ} (ht : 100 ≤ t) :
    entropy t worse < entropy t better ∧
    (∀ i, -Real.log (correct better i) < -Real.log (correct worse i)) ∧
    mean (fun _ => 1/4) better = 0 ∧ mean (fun _ => 1/4) worse = 0 := by
  refine ⟨neg_lt_neg (Real.log_lt_log (positive t better) ?_), nll_order, calibrated_mean⟩
  linarith [spread_bound ht, repeated_bound t]

/-- Evaluate similarity to zero separately for each error. -/
theorem zero_anchor {t : ℝ} (ht : 0 < t) (i : Row) :
    kernel t (worse i) < kernel t (better i) := by
  have h : (better i)^2 < (worse i)^2 := by
    rcases i with ⟨a,b⟩
    cases a <;> cases b <;> norm_num [better, worse]
  exact Real.exp_lt_exp.mpr (neg_lt_neg (mul_lt_mul_of_pos_left h ht))

/-- The average of the zero-centered similarities on a hit and a miss. -/
def balanced_similarity (t p : ℝ) := (kernel t (1-p) + kernel t (0-p))/2

theorem anchor_can_fail {t : ℝ} (ht : 100 ≤ t) :
    balanced_similarity t (1/2) < balanced_similarity t (9/10) ∧
    balanced (1/2) < balanced (9/10) := by
  refine ⟨?_, balanced_minimum (by norm_num) (by norm_num) (by norm_num)⟩
  have hh : 2 < Real.exp (6*t/25) := by linarith [Real.add_one_le_exp (6*t/25)]
  have h := mul_lt_mul_of_pos_right hh (Real.exp_pos (-(t/4)))
  rw [← Real.exp_add, show 6*t/25 + -(t/4) = -(t/100) by ring] at h
  unfold balanced_similarity kernel
  rw [show -(t * (1 - 1 / 2) ^ 2) = -(t/4) by ring,
      show -(t * (0 - 1 / 2) ^ 2) = -(t/4) by ring,
      show -(t * (1 - 9 / 10) ^ 2) = -(t/100) by ring]
  linarith [Real.exp_pos (-(t * (0 - 9 / 10) ^ 2))]

end Witness
#print axioms Witness.calibrated_mean
#print axioms Witness.probability_order
#print axioms Witness.nll_order
#print axioms Witness.positive
#print axioms Witness.repeated_bound
#print axioms Witness.separated
#print axioms Witness.distinct_bound
#print axioms Witness.spread_bound
#print axioms Witness.reversal
#print axioms Witness.zero_anchor
#print axioms Witness.anchor_can_fail
