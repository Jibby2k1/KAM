import Centering
import Mathlib.Tactic.FieldSimp
noncomputable section
namespace Centering
open Real Finset

abbrev Vec := Fin 2 → ℝ

/-- Label 0 is observed. The original probability of label 0 is p. -/
def forecast (p : ℝ) (i : Fin 2) := if i = 0 then p else 1-p
def residual (p : ℝ) (i : Fin 2) := (if i = 0 then 1 else 0) - forecast p i
def margin (x : Vec) := x 0 - x 1
def probability (x : Vec) := exp (x 0) / (exp (x 0) + exp (x 1))
def gain (x : Vec) := log (probability x) - log (1/2)

theorem valid_forecast (p : ℝ) (hp : 0 < p ∧ p < 1) :
    (∀ i, 0 < forecast p i) ∧ ∑ i, forecast p i = 1 := by
  constructor
  · intro i
    unfold forecast
    split
    · exact hp.1
    · exact sub_pos.mpr hp.2
  · simp [Fin.sum_univ_two, forecast]

theorem probability_formula (x : Vec) :
    probability x = 1 / (1 + exp (-margin x)) := by
  have hx := exp_pos (x 0)
  have hy := exp_pos (x 1)
  have hh := add_pos hx hy
  have hn := add_pos zero_lt_one (div_pos hy hx)
  rw [probability, margin, neg_sub, exp_sub]
  field_simp

theorem strictly_better {x z : Vec} (h : margin x < margin z) :
    gain x < gain z := by
  unfold gain
  rw [probability_formula, probability_formula]
  apply sub_lt_sub_right
  have hx := add_pos zero_lt_one (exp_pos (-margin x))
  have hz := add_pos zero_lt_one (exp_pos (-margin z))
  exact log_lt_log (one_div_pos.mpr hx)
    (one_div_lt_one_div_of_lt hz (add_lt_add_left (exp_lt_exp.mpr (neg_lt_neg h)) _))

theorem unchanged : gain (fun _ => 0) = 0 := by
  norm_num [gain, probability]

def equalRows (_ : Fin 3) := residual (1/2)

theorem identical_improvement (g : Triple) :
    gain (centered equalRows g) = 0 ∧
    gain (centered equalRows g) < gain (scaled equalRows) ∧
    gain (scaled equalRows) < gain (mean equalRows) := by
  unfold equalRows
  rw [identical, unchanged]
  refine ⟨rfl, ?_, ?_⟩
  · rw [← unchanged]
    apply strictly_better
    norm_num [margin, scaled, mean, residual, forecast]
  · apply strictly_better
    norm_num [margin, scaled, mean, residual, forecast]

def chance (j : Fin 3) : ℝ := if j = 0 then 1/2 else if j = 1 then 3/5 else 7/10
def rows (j : Fin 3) := residual (chance j)

theorem valid_rows (j : Fin 3) :
    (∀ i, 0 < forecast (chance j) i) ∧ ∑ i, forecast (chance j) i = 1 := by
  apply valid_forecast
  unfold chance
  split
  · norm_num
  · split <;> norm_num

theorem distinct_rows : rows 0 ≠ rows 1 ∧ rows 1 ≠ rows 2 ∧ rows 0 ≠ rows 2 := by
  refine ⟨?_,?_,?_⟩ <;> intro h <;> have ht := congrFun h 0 <;>
    simp +decide [rows, chance, residual, forecast] at ht <;> norm_num at ht

theorem centered_margin (g : Triple) :
    margin (centered rows g) = (g 0 + 2 * g 1 + g 2) / 30 := by
  simp +decide [margin, centered, rows, chance, residual, forecast]
  ring

theorem margin_ceiling {g : Triple} (h : allowed g) :
    margin (centered rows g) ≤ 2/15 := by
  rw [centered_margin]
  linarith [(abs_le.mp (h 0)).2, (abs_le.mp (h 1)).2, (abs_le.mp (h 2)).2]

theorem best_centered : margin (centered rows (fun _ => 1)) = 2/15 := by
  rw [centered_margin]
  norm_num

theorem mean_margins : margin (scaled rows) = 8/15 ∧ margin (mean rows) = 4/5 := by
  simp +decide [margin, scaled, mean, rows, chance, residual, forecast]
  norm_num

theorem unequal_improvement {g : Triple} (h : allowed g) :
    0 < gain (scaled rows) ∧ gain (centered rows g) < gain (scaled rows) ∧
    gain (scaled rows) < gain (mean rows) := by
  refine ⟨?_,?_,?_⟩
  · rw [← unchanged]
    apply strictly_better
    rw [mean_margins.1]
    norm_num [margin]
  · apply strictly_better
    rw [mean_margins.1]
    exact lt_of_le_of_lt (margin_ceiling h) (by norm_num)
  · apply strictly_better
    rw [mean_margins.1, mean_margins.2]
    norm_num

#print axioms valid_forecast
#print axioms probability_formula
#print axioms strictly_better
#print axioms unchanged
#print axioms identical_improvement
#print axioms valid_rows
#print axioms distinct_rows
#print axioms centered_margin
#print axioms margin_ceiling
#print axioms best_centered
#print axioms mean_margins
#print axioms unequal_improvement

end Centering
