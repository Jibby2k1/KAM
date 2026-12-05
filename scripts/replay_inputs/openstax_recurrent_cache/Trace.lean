import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring

namespace CacheTrace

def step (rho state gain : ℝ) : ℝ := rho * state + (1 - rho) * gain

def run (rho : ℝ) : ℝ → List ℝ → ℝ
  | x, [] => x
  | x, g :: gs => run rho (step rho x g) gs

theorem same_observations_shrink_difference
    (rho x y : ℝ) (gains : List ℝ) :
    run rho x gains - run rho y gains = rho ^ gains.length * (x - y) := by
  induction gains generalizing x y with
  | nil => simp [run]
  | cons g gs ih =>
      simp only [run, List.length_cons]
      rw [ih, pow_succ]
      unfold step
      ring

theorem empty_prefix_has_no_future_effect (rho initial gain : ℝ) :
    run rho initial [] = initial ∧ run rho initial [gain] = step rho initial gain := by
  simp [run]

theorem sequential_prefix_extension
    (rho x : ℝ) (history rest : List ℝ) :
    run rho x (history ++ rest) = run rho (run rho x history) rest := by
  induction history generalizing x with
  | nil => simp [run]
  | cons g gs ih =>
      simp only [List.cons_append, run]
      exact ih _

end CacheTrace

#print axioms CacheTrace.same_observations_shrink_difference
#print axioms CacheTrace.empty_prefix_has_no_future_effect
#print axioms CacheTrace.sequential_prefix_extension
