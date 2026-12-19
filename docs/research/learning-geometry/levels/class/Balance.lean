import Reader
noncomputable section
namespace Paired
open Real

/-- Hold B=b and nuisance fixed. Independently enumerate fair A and C.
    The target key is U=A*B and the shortcut is S=U*C. -/
def balanced (b : ℝ) (D F : ℝ → ℝ → ℝ) :=
  (F b (D 1 b) + F b (D 1 (-b)) +
   F (-b) (D (-1) (-b)) + F (-b) (D (-1) b)) / 4

theorem same_shortcut {D : ℝ → ℝ → ℝ} (h : blind D) (b : ℝ) (F : ℝ → ℝ → ℝ) :
    balanced b D F =
    ((F b (D 1 b) + F (-b) (D 1 b)) / 2 +
     (F b (D 1 (-b)) + F (-b) (D 1 (-b))) / 2) / 2 := by
  rw [balanced, ← h b, ← h (-b)]
  ring

theorem lower_bound {D F : ℝ → ℝ → ℝ} (h : blind D) (b : ℝ) {k : ℝ}
    (hp : ∀ t, k ≤ (F b t + F (-b) t) / 2) : k ≤ balanced b D F := by
  rw [same_shortcut h]
  linarith [hp (D 1 b), hp (D 1 (-b))]

theorem constant_average {D F : ℝ → ℝ → ℝ} (h : blind D) (b : ℝ) {k : ℝ}
    (hp : ∀ t, (F b t + F (-b) t) / 2 = k) : balanced b D F = k := by
  rw [same_shortcut h, hp, hp]
  ring

def credit (u t : ℝ) : ℝ := if 0 < u*t then 1 else if u*t < 0 then 0 else 1/2

theorem opposite (b t : ℝ) : credit b t + credit (-b) t = 1 := by
  unfold credit
  rw [neg_mul]
  split_ifs <;> linarith

theorem chance {D : ℝ → ℝ → ℝ} (h : blind D) (b : ℝ) :
    balanced b D credit = 1/2 :=
  constant_average h b (fun t => by rw [opposite])

theorem affine_ceiling {V H : Type} [AddCommGroup V] [Module ℝ V] [Fintype H]
    (m : Reader V H) (h u : ℝ → V) (b : ℝ) :
    balanced b (paired (score id m) h u) credit = 1/2 :=
  chance (linear_blind m h u) b

def logistic (t : ℝ) := 1 / (1 + exp (-t))

theorem probability (t : ℝ) : 0 < logistic t ∧ logistic t < 1 := by
  have h := exp_pos (-t)
  have s : 0 < 1 + exp (-t) := by linarith
  exact ⟨div_pos zero_lt_one s, (div_lt_one s).mpr (by linarith)⟩

def keyLoss (u t : ℝ) := log (1 + exp (-(u*t)))

theorem paired_key_floor (u t : ℝ) : log 2 ≤ (keyLoss u t + keyLoss (-u) t)/2 := by
  have hp := exp_pos (u*t)
  have hn := exp_pos (-(u*t))
  have prod : exp (-(u*t)) * exp (u*t) = 1 := by rw [← exp_add, neg_add_cancel, exp_zero]
  have h4 : 2*2 ≤ (1 + exp (-(u*t))) * (1 + exp (u*t)) := by
    linarith [add_one_le_exp (u*t), add_one_le_exp (-(u*t))]
  have hl := log_le_log (show (0:ℝ)<2*2 by norm_num) h4
  rw [log_mul (by norm_num : (2:ℝ) ≠ 0) (by norm_num : (2:ℝ) ≠ 0),
      log_mul (by linarith : 1 + exp (-(u*t)) ≠ 0) (by linarith : 1 + exp (u*t) ≠ 0)] at hl
  rw [keyLoss, keyLoss, neg_mul, neg_neg]
  linarith

theorem logistic_floor {D : ℝ → ℝ → ℝ} (h : blind D) (b : ℝ) :
    log 2 ≤ balanced b D keyLoss := lower_bound h b (paired_key_floor b)

theorem logistic_attained (b : ℝ) : balanced b (fun _ _ => 0) keyLoss = log 2 := by
  simp only [balanced, keyLoss, mul_zero, neg_zero, exp_zero, one_add_one_eq_two]
  ring

#print axioms same_shortcut
#print axioms lower_bound
#print axioms constant_average
#print axioms opposite
#print axioms chance
#print axioms affine_ceiling
#print axioms probability
#print axioms paired_key_floor
#print axioms logistic_floor
#print axioms logistic_attained

end Paired
