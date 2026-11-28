import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity

/-!
### Evidence selection under mirrored prompts

The two inputs share a passage pair and swap its label order. A signed margin is positive
when the presentation favors the annotated passage. Mirrored success is positivity of
the sum of the two signed margins.
-/

namespace KAM.EvidenceLoss

noncomputable def choiceLoss (margin : ℝ) : ℝ :=
  Real.log (1 + Real.exp (-margin))

theorem choiceLoss_nonneg (margin : ℝ) : 0 ≤ choiceLoss margin := by
  unfold choiceLoss
  apply Real.log_nonneg
  linarith [Real.exp_pos (-margin)]

private theorem positive_odds_product {a b : ℝ} (ha : 0 < a) (hb : 0 < b)
    (hab : 1 ≤ a * b) : 4 ≤ (1 + a) * (1 + b) := by
  have sum_bound : 2 ≤ a + b := by
    by_contra! h
    have hp : 0 < (2 - (a + b)) * (2 + (a + b)) :=
      mul_pos (by linarith) (by linarith)
    nlinarith [sq_nonneg (a - b)]
  nlinarith

/-- Each mirrored error or tie costs at least the balanced random-choice loss. -/
theorem mirrored_error_loss_floor (left right : ℝ) (failure : left + right ≤ 0) :
    Real.log 2 ≤ (choiceLoss left + choiceLoss right) / 2 := by
  have hprod : 1 ≤ Real.exp (-left) * Real.exp (-right) := by
    rw [← Real.exp_add, Real.one_le_exp_iff]
    linarith
  have h := positive_odds_product (Real.exp_pos _) (Real.exp_pos _) hprod
  have hlog := Real.log_le_log (by norm_num : 0 < (4 : ℝ)) h
  have hfour : Real.log 4 = Real.log 2 + Real.log 2 := by
    rw [show (4 : ℝ) = 2 * 2 by norm_num, Real.log_mul (by norm_num) (by norm_num)]
  rw [hfour, Real.log_mul (by positivity) (by positivity)] at hlog
  unfold choiceLoss
  linarith

/-- The pointwise loss floor is sharp when the two logits are tied in both views. -/
theorem loss_floor_sharp : (choiceLoss 0 + choiceLoss 0) / 2 = Real.log 2 := by
  simp [choiceLoss, show (1 + 1 : ℝ) = 2 by norm_num]

/-- Low paired training loss is a sufficient certificate for the mirrored decision on that pair. -/
theorem mirrored_success_of_low_loss (left right : ℝ)
    (low : (choiceLoss left + choiceLoss right) / 2 < Real.log 2) : 0 < left + right := by
  by_contra! failure
  exact (not_lt_of_ge (mirrored_error_loss_floor left right failure)) low

/-- Summing the pointwise bound controls the number of mirrored errors on any finite panel. -/
theorem finite_panel_error_bound {Case : Type*} (panel : Finset Case)
    (left right : Case → ℝ) :
    (∑ i ∈ panel, if left i + right i ≤ 0 then Real.log 2 else 0) ≤
      ∑ i ∈ panel, (choiceLoss (left i) + choiceLoss (right i)) / 2 := by
  apply Finset.sum_le_sum
  intro i _
  split_ifs with failure
  · exact mirrored_error_loss_floor (left i) (right i) failure
  · linarith [choiceLoss_nonneg (left i), choiceLoss_nonneg (right i)]

/-- A positive source margin certifies a target-format decision under bounded signed-score drift. -/
theorem transfer_under_margin_bound
    (sourceA sourceB targetA targetB epsA epsB : ℝ)
    (hA : |targetA - sourceA| ≤ epsA) (hB : |targetB - sourceB| ≤ epsB)
    (gap : epsA + epsB < sourceA + sourceB) : 0 < targetA + targetB := by
  have loA := (abs_le.mp hA).1
  have loB := (abs_le.mp hB).1
  linarith

/-- Opposite gold assignments are indistinguishable if both retained representations collide. -/
theorem retained_pair_collision {Input State : Type*} (retain : Input → State) (score : State → ℝ)
    {xA xB yA yB : Input} (sameA : retain xA = retain yA) (sameB : retain xB = retain yB) :
    ¬ (0 < score (retain xB) - score (retain xA) ∧
       0 < score (retain yA) - score (retain yB)) := by
  rw [← sameA, ← sameB]
  rintro ⟨left, right⟩
  linarith

/-- The gradient of the single-presentation logistic loss in a free scalar margin. -/
theorem choiceLoss_hasDerivAt (margin : ℝ) :
    HasDerivAt choiceLoss (-1 / (1 + Real.exp margin)) margin := by
  have hneg := (hasDerivAt_id margin).neg
  have hexp := (Real.hasDerivAt_exp (-margin)).comp margin hneg
  have hsum := hexp.const_add 1
  have hn : 1 + Real.exp (-margin) ≠ 0 := (by positivity : 0 < 1 + Real.exp (-margin)).ne'
  change HasDerivAt (fun x => Real.log (1 + Real.exp (-x))) _ margin
  convert (Real.hasDerivAt_log hn).comp margin hsum using 1
  have hx : Real.exp margin ≠ 0 := (Real.exp_pos margin).ne'
  simp only [Real.exp_neg]
  field_simp [hx]
  ring

/-- Exact constant-step descent on a directly parameterized scalar margin is unbounded above. -/
theorem scalar_margin_descent_unbounded (trajectory : ℕ → ℝ) (η : ℝ) (hη : 0 < η)
    (step : ∀ n, trajectory (n + 1) = trajectory n + η / (1 + Real.exp (trajectory n))) :
    ∀ bound : ℝ, ∃ n, bound < trajectory n := by
  intro bound
  by_contra! bounded
  let increment := η / (1 + Real.exp bound)
  have hi : 0 < increment := by dsimp [increment]; positivity
  have lower : ∀ n : ℕ, trajectory 0 + (n : ℝ) * increment ≤ trajectory n := by
    intro n
    induction n with
    | zero => simp
    | succ n ih =>
      have hn : increment ≤ η / (1 + Real.exp (trajectory n)) := by
        unfold increment
        have h := Real.exp_le_exp.mpr (bounded n)
        exact div_le_div_of_nonneg_left hη.le (by positivity) (by linarith)
      rw [Nat.cast_succ, step n]
      linarith
  obtain ⟨n, hn⟩ := exists_nat_gt ((bound - trajectory 0) / increment)
  have cross := (div_lt_iff₀ hi).mp hn
  linarith [lower n, bounded n]

end KAM.EvidenceLoss
