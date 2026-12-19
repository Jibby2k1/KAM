import Balance
noncomputable section
namespace Paired
open Real

/-- Expected binary negative log likelihood at true positive probability r. -/
def crossEntropy (r p : ℝ) := -r * log p - (1-r) * log (1-p)

theorem fair_floor {p : ℝ} (hp : 0 < p ∧ p < 1) (r : ℝ) :
    log 2 ≤ (crossEntropy r p + crossEntropy (1-r) p) / 2 := by
  have hq := sub_pos.mpr hp.2
  have h : p * (1-p) ≤ (1/2)*(1/2) := by nlinarith [sq_nonneg (p-1/2)]
  have hl := log_le_log (mul_pos hp.1 hq) h
  rw [log_mul hp.1.ne' hq.ne', log_mul (by norm_num : (1/2:ℝ) ≠ 0)
    (by norm_num : (1/2:ℝ) ≠ 0), one_div, log_inv] at hl
  unfold crossEntropy
  linarith

def truth (T u : ℝ) := 1/2 + (3/10) * T * u
def forecast (T t : ℝ) := truth T (2 * logistic t - 1)

theorem forecast_valid {T : ℝ} (h : T = 1 ∨ T = -1) (t : ℝ) :
    0 < forecast T t ∧ forecast T t < 1 := by
  obtain ⟨hp,hu⟩ := probability t
  unfold forecast truth
  rcases h with rfl|rfl <;> constructor <;> linarith

theorem truth_flip (T u : ℝ) : truth T (-u) = 1 - truth T u := by
  unfold truth
  ring

def outputLoss (T u t : ℝ) := crossEntropy (truth T u) (forecast T t)

theorem partner_loss (r p : ℝ) :
    crossEntropy (1-r) (1-p) = crossEntropy r p := by
  rw [crossEntropy, crossEntropy, sub_sub_cancel, sub_sub_cancel]
  ring

theorem output_floor {D : ℝ → ℝ → ℝ} (h : blind D) (b : ℝ)
    {T : ℝ} (ht : T = 1 ∨ T = -1) :
    log 2 ≤ balanced b D (outputLoss T) := by
  apply lower_bound h
  intro t
  rw [outputLoss, outputLoss, truth_flip]
  exact fair_floor (forecast_valid ht t) (truth T b)

theorem neutral_loss (T u : ℝ) : outputLoss T u 0 = log 2 := by
  have hp : forecast T 0 = 1/2 := by
    simp only [forecast, truth, logistic, neg_zero, exp_zero]
    ring
  rw [outputLoss, hp, crossEntropy, show (1:ℝ)-1/2 = 1/2 by norm_num, one_div, log_inv]
  ring

theorem output_attained (T b : ℝ) :
    balanced b (fun _ _ => 0) (outputLoss T) = log 2 := by
  simp only [balanced, neutral_loss]
  ring

def outputCredit (T u t : ℝ) :=
  truth T u * credit 1 (forecast T t - 1/2) +
  (1 - truth T u) * credit (-1) (forecast T t - 1/2)

theorem output_chance {D : ℝ → ℝ → ℝ} (h : blind D) (T b : ℝ) :
    balanced b D (outputCredit T) = 1/2 := by
  apply constant_average h
  intro t
  rw [outputCredit, outputCredit, truth_flip]
  have he := opposite 1 (forecast T t - 1/2)
  linarith

#print axioms fair_floor
#print axioms forecast_valid
#print axioms truth_flip
#print axioms partner_loss
#print axioms output_floor
#print axioms neutral_loss
#print axioms output_attained
#print axioms output_chance

end Paired
