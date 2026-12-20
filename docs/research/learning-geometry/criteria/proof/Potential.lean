import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

noncomputable section
namespace ErrorLaw
open Finset

variable {I : Type} [Fintype I]

/-- Arbitrary fixed pair weights can represent state similarities or matched groups. -/
def potential (w : I → I → ℝ) (k : ℝ → ℝ) (r : I → ℝ) :=
  ∑ i, ∑ j, w i j * k (r i - r j)

theorem translate (w : I → I → ℝ) (k : ℝ → ℝ) (r : I → ℝ) (a : ℝ) :
    potential w k (fun i => r i + a) = potential w k r := by
  simp only [potential, add_sub_add_right_eq_sub]

theorem shift_forecast (w : I → I → ℝ) (k : ℝ → ℝ) (y p : I → ℝ) (a : ℝ) :
    potential w k (fun i => y i - (p i + a)) =
    potential w k (fun i => y i - p i) := by
  simpa only [← sub_sub, ← sub_eq_add_neg] using
    translate w k (fun i => y i - p i) (-a)

def mean (w r : I → ℝ) := ∑ i, w i * r i

/-- Normalized weights. For probability weights the right hand side is a squared score. -/
theorem recover_square (w r : I → ℝ) (hw : ∑ i, w i = 1) :
    potential (fun i j => w i * w j) (fun x => x^2) r / 2 + (mean w r)^2 =
    ∑ i, w i * r i ^ 2 := by
  have term : ∀ i j, w i * w j * (r i - r j)^2 =
      (w i * r i ^ 2) * w j + w i * (w j * r j ^ 2) -
      2 * (w i * r i) * (w j * r j) := by intros; ring
  simp only [potential, term, sum_sub_distrib, sum_add_distrib, ← mul_sum,
    ← sum_mul, hw, mean]
  ring

/-- Two equally weighted Bernoulli rows, one hit and one miss. -/
def balanced (p : ℝ) := -(Real.log p + Real.log (1-p)) / 2

theorem balanced_minimum {p : ℝ} (hp : 0 < p) (hq : p < 1) (hne : p ≠ 1/2) :
    balanced (1/2) < balanced p := by
  have h : 0 < (p - 1/2)^2 := sq_pos_of_ne_zero (sub_ne_zero.mpr hne)
  have q : 0 < 1-p := sub_pos.mpr hq
  have hlt : p*(1-p) < (1/2:ℝ)*(1-1/2) := by nlinarith
  have hn := Real.log_lt_log (mul_pos hp q) hlt
  rw [Real.log_mul hp.ne' q.ne', Real.log_mul (by norm_num) (by norm_num)] at hn
  unfold balanced
  linarith

def observation (b : Bool) : ℝ := if b then 1 else 0

theorem equal_statistic_worse_loss (w : Bool → Bool → ℝ) (k : ℝ → ℝ)
    {p : ℝ} (hp : 0 < p) (hq : p < 1) (hne : p ≠ 1/2) :
    potential w k (fun b => observation b - p) =
      potential w k (fun b => observation b - 1/2) ∧
    balanced (1/2) < balanced p := by
  refine ⟨?_, balanced_minimum hp hq hne⟩
  have cancel : (1/2:ℝ)+(p-1/2) = p := by ring
  simpa only [cancel] using shift_forecast w k observation (fun _ => 1/2) (p-1/2)

end ErrorLaw
#print axioms ErrorLaw.translate
#print axioms ErrorLaw.shift_forecast
#print axioms ErrorLaw.recover_square
#print axioms ErrorLaw.balanced_minimum
#print axioms ErrorLaw.equal_statistic_worse_loss
