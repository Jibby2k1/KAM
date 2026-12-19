import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

noncomputable section
namespace Centering
open Finset Real
variable {I D E : Type}

/-- Any linear combination of pair differences removes a common translation. -/
def differences [Fintype E] (r : D → I → ℝ) (a b : E → D) (w : E → ℝ) (i : I) :=
  ∑ e, w e * (r (a e) i - r (b e) i)

theorem translation [Fintype E] (r : D → I → ℝ) (a b : E → D) (w : E → ℝ) (v : I → ℝ) :
    differences (fun d i => r d i + v i) a b w = differences r a b w := by
  funext i
  simp [differences]

theorem constant_bank [Fintype E] (r : I → ℝ) (a b : E → D) (w : E → ℝ) :
    differences (fun _ => r) a b w = fun _ => 0 := by
  funext i
  simp [differences]

abbrev Triple := Fin 3 → ℝ
def allowed (g : Triple) := ∀ i, |g i| ≤ 1

/-- The pairs are 01, 02, 12, in that order. -/
def centered (r : Fin 3 → I → ℝ) (g : Triple) (i : I) :=
  (g 0 * (r 0 i - r 1 i) + g 1 * (r 0 i - r 2 i) + g 2 * (r 1 i - r 2 i)) / 6

def mean (r : Fin 3 → I → ℝ) (i : I) := (r 0 i + r 1 i + r 2 i) / 3
def scaled (r : Fin 3 → I → ℝ) (i : I) := 2/3 * mean r i

theorem centered_shift (r : Fin 3 → I → ℝ) (g : Triple) (v : I → ℝ) :
    centered (fun d i => r d i + v i) g = centered r g := by
  funext i
  simp [centered]

theorem identical (v : I → ℝ) (g : Triple) :
    centered (fun _ => v) g = fun _ => 0 := by
  funext i
  simp [centered]

theorem mean_shift (r : Fin 3 → I → ℝ) (v : I → ℝ) (i : I) :
    mean (fun d j => r d j + v j) i = mean r i + v i := by
  unfold mean
  ring

def coeff (g : Triple) (d : Fin 3) :=
  if d = 0 then (g 0 + g 1)/6 else if d = 1 then (g 2 - g 0)/6 else -(g 1 + g 2)/6

def cost (w : Triple) := ∑ d, |w d|

theorem donor_form (r : Fin 3 → I → ℝ) (g : Triple) (i : I) :
    centered r g i = ∑ d, coeff g d * r d i := by
  simp +decide [centered, Fin.sum_univ_three, coeff]
  ring

theorem sum_zero (g : Triple) : ∑ d, coeff g d = 0 := by
  simp +decide [Fin.sum_univ_three, coeff]
  ring

theorem budget {g : Triple} (hg : allowed g) : cost (coeff g) ≤ 2/3 := by
  obtain ⟨a,b⟩ := abs_le.mp (hg 0)
  obtain ⟨c,d⟩ := abs_le.mp (hg 1)
  obtain ⟨e,f⟩ := abs_le.mp (hg 2)
  rw [cost, Fin.sum_univ_three]
  rcases le_total 0 (coeff g 0) with h|h <;>
    rcases le_total 0 (coeff g 1) with j|j <;>
    rcases le_total 0 (coeff g 2) with k|k <;>
    simp only [abs_of_nonneg, abs_of_nonpos, h, j, k] <;>
    simp +decide [coeff] <;> linarith

theorem all_allowed : allowed (fun _ => 1) := by intro i; simp

theorem sharp : cost (coeff (fun _ => 1)) = 2/3 := by
  simp +decide [cost, coeff, Fin.sum_univ_three]
  norm_num
  rw [abs_of_pos (by norm_num : (0:ℝ)<1/3)]
  ring

theorem scaled_form (r : Fin 3 → I → ℝ) (i : I) :
    scaled r i = ∑ d, (2/9) * r d i := by
  rw [scaled, mean, Fin.sum_univ_three]
  ring

theorem equal_budget : cost (fun _ => 2/9) = 2/3 := by
  norm_num [cost, Fin.sum_univ_three, abs_of_pos (show (0:ℝ) < 2/9 by norm_num)]

#print axioms translation
#print axioms constant_bank
#print axioms centered_shift
#print axioms identical
#print axioms mean_shift
#print axioms donor_form
#print axioms sum_zero
#print axioms budget
#print axioms all_allowed
#print axioms sharp
#print axioms scaled_form
#print axioms equal_budget

end Centering
