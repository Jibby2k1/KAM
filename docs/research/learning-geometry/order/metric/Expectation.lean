import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

open Finset Real
noncomputable section
namespace DonorMetric
variable {I : Type*} [Fintype I]

def mass (s : I → ℝ) := ∑ i, exp (s i)
def soft (s : I → ℝ) (i : I) := exp (s i) / mass s
def mean (s f : I → ℝ) := ∑ i, soft s i * f i
def excess (s : I → ℝ) (y : I) (f : I → ℝ) := f y - mean s f
def along (s d : I → ℝ) (x : ℝ) (i : I) := s i + x * d i

omit [Fintype I] in
theorem along_zero (s d : I → ℝ) : along s d 0 = s := by
  funext i
  simp [along]

omit [Fintype I] in
theorem along_deriv (s d : I → ℝ) (x : ℝ) (i : I) :
    HasDerivAt (fun t => along s d t i) (d i) x := by
  simpa only [along, one_mul] using
    (((hasDerivAt_id' x).mul_const (d i)).const_add (s i))

theorem shift_invariant (s : I → ℝ) (c : ℝ) :
    soft (fun i => s i + c) = soft s := by
  funext i
  simp only [soft, mass, exp_add, ← sum_mul]
  exact mul_div_mul_right _ _ (exp_pos c).ne'

theorem base_identity {p : I → ℝ} (hp : ∀ i, 0 < p i) (hn : ∑ i, p i = 1) :
    soft (fun i => log (p i)) = p := by
  funext i
  simp only [soft, mass, exp_log (hp _), hn, div_one]

theorem dot_residual [DecidableEq I] (s : I → ℝ) (y : I) (f : I → ℝ) :
    excess s y f = ∑ i, ((if i = y then 1 else 0) - soft s i) * f i := by
  simp [excess, mean, sub_mul, ite_mul, sum_sub_distrib]

theorem excess_linear {J : Type*} [Fintype J] (s : I → ℝ) (y : I)
    (c : J → ℝ) (u : J → I → ℝ) :
    excess s y (fun i => ∑ j, c j * u j i) = ∑ j, c j * excess s y (u j) := by
  simp only [excess, mean, mul_sub, sum_sub_distrib, Finset.mul_sum]
  rw [sum_comm (s := (univ : Finset I)) (t := (univ : Finset J))]
  simp only [mul_left_comm (c _)]

variable [Nonempty I]

theorem mass_pos (s : I → ℝ) : 0 < mass s := sum_pos (fun _ _ => exp_pos _) univ_nonempty

theorem soft_sum (s : I → ℝ) : ∑ i, soft s i = 1 := by
  simp only [soft, div_eq_mul_inv, ← sum_mul]
  exact mul_inv_cancel₀ (mass_pos s).ne'

theorem centered_mean (s f : I → ℝ) :
    ∑ i, soft s i * (f i - mean s f) = 0 := by
  simp only [mul_sub, sum_sub_distrib, ← sum_mul, soft_sum, mean, one_mul, sub_self]

variable {s : ℝ → I → ℝ} {d : I → ℝ} {x : ℝ}

theorem mass_deriv (h : ∀ i, HasDerivAt (fun t => s t i) (d i) x) :
    HasDerivAt (fun t => mass (s t)) (mass (s x) * mean (s x) d) x := by
  refine (HasDerivAt.fun_sum (u := univ) (fun i _ => (h i).exp)).congr_deriv ?_
  rw [mean, mul_sum]
  apply sum_congr rfl
  intro i _
  have hn := (mass_pos (s x)).ne'
  unfold soft
  field_simp

theorem soft_deriv (h : ∀ i, HasDerivAt (fun t => s t i) (d i) x) (i : I) :
    HasDerivAt (fun t => soft (s t) i)
      (soft (s x) i * (d i - mean (s x) d)) x := by
  have hn := (mass_pos (s x)).ne'
  refine ((h i).exp.fun_div (mass_deriv h) hn).congr_deriv ?_
  unfold soft
  field_simp

theorem log_deriv (h : ∀ i, HasDerivAt (fun t => s t i) (d i) x) (y : I) :
    HasDerivAt (fun t => log (soft (s t) y)) (excess (s x) y d) x := by
  have hq : 0 < soft (s x) y := div_pos (exp_pos _) (mass_pos _)
  refine ((soft_deriv h y).log hq.ne').congr_deriv ?_
  exact mul_div_cancel_left₀ _ hq.ne'

theorem mean_deriv (h : ∀ i, HasDerivAt (fun t => s t i) (d i) x) (f : I → ℝ) :
    HasDerivAt (fun t => mean (s t) f)
      (∑ i, soft (s x) i * (f i - mean (s x) f) * d i) x := by
  have hh := HasDerivAt.fun_sum (u := univ)
    (fun i _ => (soft_deriv h i).mul_const (f i))
  refine hh.congr_deriv ?_
  have he (u v : I → ℝ) : (∑ i, soft (s x) i * (u i - mean (s x) u) * v i) =
      (∑ i, soft (s x) i * u i * v i) - mean (s x) u * mean (s x) v := by
    simp only [mul_sub, sub_mul, sum_sub_distrib]
    congr 1
    rw [show mean (s x) v = ∑ j, soft (s x) j * v j from rfl, mul_sum]
    apply sum_congr rfl
    intro i _
    ring
  rw [he, he, mul_comm (mean (s x) d)]
  congr 1
  apply sum_congr rfl
  intro i _
  ring

end DonorMetric
#print axioms DonorMetric.along_zero
#print axioms DonorMetric.along_deriv
#print axioms DonorMetric.shift_invariant
#print axioms DonorMetric.base_identity
#print axioms DonorMetric.dot_residual
#print axioms DonorMetric.excess_linear
#print axioms DonorMetric.mass_pos
#print axioms DonorMetric.soft_sum
#print axioms DonorMetric.centered_mean
#print axioms DonorMetric.mass_deriv
#print axioms DonorMetric.soft_deriv
#print axioms DonorMetric.log_deriv
#print axioms DonorMetric.mean_deriv
