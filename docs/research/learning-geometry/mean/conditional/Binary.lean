import Information
noncomputable section
namespace Conditional
open Real Finset Bound

/-- With two classes, suppose the true conditional probability of class zero is q. -/
def binary (q : ℝ) (h : 0 ≤ q) (k : q ≤ 1) : Law (Fin 2) where
  q i := if i = 0 then q else 1 - q
  nonneg i := by split; exact h; exact sub_nonneg.mpr k
  mass := by simp [Fin.sum_univ_two]

def fair : Forecast (Fin 2) where
  p _ := 1/2
  pos _ := by norm_num
  mass := by norm_num [Fin.sum_univ_two]

/-- Three equal-forecast donors, one observed zero and two observed ones.
    The two unlike pairs point the same way. The third has zero difference. -/
def examplePairs (e : Fin 3) (i : Fin 2) : ℝ :=
  if e = 2 then 0 else if i = 0 then 1/6 else -1/6

theorem binary_hindsight (q : ℝ) (h : 0 ≤ q) (k : q ≤ 1) :
    hindsight (binary q h k) fair.p examplePairs = 1/3 := by
  simp +decide [hindsight, avg, binary, support, align, fair, examplePairs,
    Fin.sum_univ_two, Fin.sum_univ_three]
  norm_num [abs_of_pos (show (0:ℝ) < 1/6 by norm_num)]
  ring

theorem binary_predictable (q : ℝ) (h : 0 ≤ q) (k : q ≤ 1) :
    predictable (binary q h k) fair.p examplePairs = |2*q-1| / 3 := by
  simp +decide [predictable, projected, binary, fair, examplePairs,
    Fin.sum_univ_two, Fin.sum_univ_three]
  ring_nf
  rw [show (-1 / 6 + q * (1 / 3)) = (-1 + q * 2) / 6 by ring, abs_div]
  norm_num
  ring

theorem binary_calibrated :
    hindsight (binary (1/2) (by norm_num) (by norm_num)) fair.p examplePairs = 1/3 ∧
    predictable (binary (1/2) (by norm_num) (by norm_num)) fair.p examplePairs = 0 := by
  rw [binary_hindsight, binary_predictable]
  norm_num

#print axioms binary_hindsight
#print axioms binary_predictable
#print axioms binary_calibrated

end Conditional
