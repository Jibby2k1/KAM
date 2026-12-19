import Gaussian
open Real Finset
noncomputable section
namespace DonorMetric

/-- Two donors with opposite one-hot residuals under uniform forecasts. -/
def err (j v : Fin 2) : ℝ := if j = v then 1 / 2 else -(1 / 2)
/-- The first donor coincides with the query, the second is one unit away. -/
def diff (j : Fin 2) (_ : Fin 1) : ℝ := if j = 0 then 0 else 1
def model (r : ℝ) (_ _ : Fin 1) := r

theorem two_scores (r : ℝ) :
    gaussian diff (model r) 0 = 0 ∧ gaussian diff (model r) 1 = -(r^2) / 2 := by
  norm_num [gaussian, project, model, diff, Fin.sum_univ_one]

theorem two_logits (s : Fin 2 → ℝ) :
    logits 0 err 1 s 0 = (soft s 0 - soft s 1) / 2 ∧
    logits 0 err 1 s 1 = -((soft s 0 - soft s 1) / 2) := by
  norm_num [logits, err, mix, mean, offset, Fin.sum_univ_two]
  constructor <;> ring

theorem two_gain {r : ℝ} (hr : r ≠ 0) :
    0 < gain 0 err 1 0 (gaussian diff (model r)) := by
  let s := gaussian diff (model r)
  have hw : soft s 1 < soft s 0 := by
    apply (div_lt_div_iff_of_pos_right (mass_pos s)).mpr
    rw [exp_lt_exp]
    unfold s
    rw [(two_scores r).1, (two_scores r).2]
    linarith [sq_pos_of_ne_zero hr]
  have hz : logits 0 err 1 s 1 < logits 0 err 1 s 0 := by
    rw [(two_logits s).1, (two_logits s).2]
    linarith
  have half : soft (0 : Fin 2 → ℝ) 0 = 1 / 2 := by
    norm_num [soft, mass, Fin.sum_univ_two]
  have hq : 1 / 2 < soft (logits 0 err 1 s) 0 := by
    unfold soft
    rw [div_lt_div_iff₀ (by norm_num : (0:ℝ) < 2) (mass_pos _), mass, Fin.sum_univ_two]
    linarith [Real.exp_lt_exp.mpr hz]
  rw [gain, half]
  exact sub_pos.mpr (Real.log_lt_log (by norm_num) hq)

theorem stationary_suboptimal :
    HasDerivAt (fun r => gain 0 err 1 0 (gaussian diff (model r))) 0 0 ∧
      ∀ r : ℝ, r ≠ 0 → gain 0 err 1 0 (gaussian diff (model 0)) <
        gain 0 err 1 0 (gaussian diff (model r)) := by
  constructor
  · have he (r : ℝ) : model r = perturb 0 (model 1) r := by
      funext k d
      simp [model, perturb]
    have hf : (fun r => gain 0 err 1 0 (gaussian diff (model r))) =
        (fun r => gain 0 err 1 0 (gaussian diff (perturb 0 (model 1) r))) := by
      funext r
      rw [he r]
    rw [hf]
    exact zero_stationary diff (model 1) 0 err 1 0
  · intro r hr
    rw [show model 0 = 0 from rfl, zero_baseline]
    exact two_gain hr

end DonorMetric
#print axioms DonorMetric.two_scores
#print axioms DonorMetric.two_logits
#print axioms DonorMetric.two_gain
#print axioms DonorMetric.stationary_suboptimal
