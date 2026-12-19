import Nested

noncomputable section
namespace Frozen

def halfWeight (_ : Bool) : ℝ := 1 / 2
def target (i : Bool) : ℝ := if i then 3 / 4 else 1 / 4
def shared (_ : Bool) (_ : Unit) : ℝ := 1
def separate (i j : Bool) : ℝ := if i = j then 1 else 0
def middle (_ : Unit) : ℝ := 0
def high (_ : Unit) : ℝ := Real.log 3
def fit (i : Bool) : ℝ := if i then Real.log 3 else -Real.log 3

theorem example_nested : includes shared separate := by
  intro a
  refine ⟨fun _ => a (), ?_⟩
  funext i
  cases i <;> simp [linear, shared, separate]

theorem middle_prediction (i : Bool) : prediction shared middle i = 1 / 2 := by
  norm_num [prediction, shared, middle, linear, prob]

theorem high_prediction (i : Bool) : prediction shared high i = 3 / 4 := by
  norm_num [prediction, shared, high, linear, prob, Real.exp_log]

theorem exact_prediction : prediction separate fit = target := by
  funext i
  cases i <;> norm_num [target, prediction, linear, separate, fit, prob, Real.exp_neg, Real.exp_log]

theorem middle_optimal : optimum halfWeight target shared middle := by
  apply stationary_minimum (by intro i; norm_num [halfWeight])
  intro f
  norm_num [score, middle_prediction, halfWeight, target, shared]

theorem fit_optimal : optimum halfWeight target separate fit := by
  apply stationary_minimum (by intro i; norm_num [halfWeight])
  intro f
  rw [exact_prediction]
  simp [score]

theorem shared_cost :
    loss halfWeight target shared middle = Real.log 2 := by
  norm_num [loss, energy, soft, linear, shared, middle, halfWeight, target]
  ring

theorem high_cost :
    loss halfWeight target shared high = 2 * Real.log 2 - Real.log 3 / 2 := by
  have h : Real.log 4 = 2 * Real.log 2 := by
    rw [show (4 : ℝ) = 2 ^ (2 : ℕ) by norm_num, Real.log_pow]
    norm_num
  norm_num [loss, energy, soft, linear, shared, high, halfWeight, target, Real.exp_log]
  linarith

theorem fit_cost :
    loss halfWeight target separate fit = 2 * Real.log 2 - 3 * Real.log 3 / 4 := by
  have h : Real.log 4 = 2 * Real.log 2 := by
    rw [show (4 : ℝ) = 2 ^ (2 : ℕ) by norm_num, Real.log_pow]
    norm_num
  have hd : Real.log (4 / 3) = Real.log 4 - Real.log 3 :=
    Real.log_div (by norm_num) (by norm_num)
  norm_num [loss, energy, soft, linear, separate, fit, halfWeight, target, Real.exp_neg,
    Real.exp_log]
  linarith

theorem worked_split :
    divergence halfWeight target (prediction separate fit) = 0 ∧
    divergence halfWeight (prediction separate fit) (prediction shared middle) =
      3 * Real.log 3 / 4 - Real.log 2 ∧
    divergence halfWeight (prediction shared middle) (prediction shared high) =
      Real.log 2 - Real.log 3 / 2 := by
  rw [← nested_gap example_nested fit_optimal middle,
    ← log_projection halfWeight target shared middle high (minimum_stationary middle_optimal),
    shared_cost, high_cost, fit_cost]
  refine ⟨?_, by ring, by ring⟩
  rw [← exact_prediction, ← excess, loss_ce]
  exact sub_self _

#print axioms example_nested
#print axioms middle_prediction
#print axioms high_prediction
#print axioms exact_prediction
#print axioms middle_optimal
#print axioms fit_optimal
#print axioms shared_cost
#print axioms high_cost
#print axioms fit_cost
#print axioms worked_split

end Frozen
