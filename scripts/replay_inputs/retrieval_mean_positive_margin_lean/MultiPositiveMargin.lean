import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Data.Finset.Card
import Mathlib.Data.Fintype.Card
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

namespace KAM.MultiPositiveMargin

section DirectLogits

variable {I : Type*} [DecidableEq I]

noncomputable def totalExp (pool : Finset I) (score : I → ℝ) : ℝ :=
  ∑ i ∈ pool, Real.exp (score i)

noncomputable def probability (pool : Finset I) (score : I → ℝ) (i : I) : ℝ :=
  Real.exp (score i) / totalExp pool score

noncomputable def meanPositiveLoss (pool gold : Finset I) (score : I → ℝ) : ℝ :=
  Real.log (totalExp pool score) - (∑ i ∈ gold, score i) / (gold.card : ℝ)

noncomputable def target (gold : Finset I) (i : I) : ℝ :=
  if i ∈ gold then (gold.card : ℝ)⁻¹ else 0

def isolatedShift (score : I → ℝ) (j : I) (u : ℝ) (i : I) : ℝ :=
  score i + if i = j then u else 0

omit [DecidableEq I] in
theorem total_exp_positive (pool : Finset I) (score : I → ℝ) (nonempty : pool.Nonempty) :
    0 < totalExp pool score :=
  Finset.sum_pos (fun i _ => Real.exp_pos (score i)) nonempty

/-- The coordinate derivative of the logsumexp minus the mean of individual gold logits. -/
theorem coordinate_derivative (pool gold : Finset I) (score : I → ℝ) (i : I) (hi : i ∈ pool) :
    HasDerivAt (fun x => meanPositiveLoss pool gold (isolatedShift score i x))
      (probability pool score i - target gold i) 0 := by
  have hshift (j : I) : HasDerivAt (fun x => isolatedShift score i x j)
      (if j = i then 1 else 0) 0 := by
    by_cases h : j = i
    · simpa [isolatedShift, h] using (hasDerivAt_id (0 : ℝ)).const_add (score j)
    · simpa [isolatedShift, h] using hasDerivAt_const (0 : ℝ) (score j)
  have hexp (j : I) : HasDerivAt (fun x => Real.exp (isolatedShift score i x j))
      (if j = i then Real.exp (score j) else 0) 0 := by
    have hh := (hshift j).exp
    by_cases h : j = i <;> simpa [isolatedShift, h] using hh
  have hm : HasDerivAt (fun x => totalExp pool (isolatedShift score i x))
      (Real.exp (score i)) 0 := by
    simpa [totalExp, hi] using (HasDerivAt.fun_sum (u := pool) (fun j _ => hexp j))
  have hg : HasDerivAt (fun x => (∑ j ∈ gold, isolatedShift score i x j) / (gold.card : ℝ))
      (target gold i) 0 := by
    have hh := (HasDerivAt.fun_sum (u := gold) (fun j _ => hshift j)).div_const (gold.card : ℝ)
    by_cases hg : i ∈ gold <;> simpa [target, hg, one_div] using hh
  have hz : totalExp pool (isolatedShift score i 0) ≠ 0 :=
    (total_exp_positive pool _ ⟨i, hi⟩).ne'
  simpa [meanPositiveLoss, probability, totalExp, isolatedShift] using (hm.log hz).sub hg

/-- One simultaneous gradient step on direct independent logit coordinates. -/
noncomputable def directStep (pool gold : Finset I) (score : I → ℝ) (η : ℝ) (i : I) : ℝ :=
  score i - η * (probability pool score i - target gold i)

theorem direct_step_margin_change (pool gold : Finset I) (score : I → ℝ) (η : ℝ) {a b : I}
    (ha : a ∈ gold) (hb : b ∉ gold) :
    (directStep pool gold score η a - directStep pool gold score η b) - (score a - score b) =
      η * ((gold.card : ℝ)⁻¹ + probability pool score b - probability pool score a) := by
  simp [directStep, target, ha, hb]
  ring

theorem tied_margin_strictly_separates (pool gold : Finset I) (score : I → ℝ) {η : ℝ} {a b : I}
    (ha : a ∈ gold) (hb : b ∉ gold) (hη : 0 < η) (htie : score a = score b) :
    directStep pool gold score η b < directStep pool gold score η a := by
  have hcard : 0 < (gold.card : ℝ) := by exact_mod_cast (Finset.card_pos.mpr ⟨a, ha⟩)
  have hp : probability pool score b = probability pool score a := by simp [probability, htie]
  have hchange := direct_step_margin_change pool gold score η ha hb
  rw [hp, add_sub_cancel_right, htie, sub_self, sub_zero] at hchange
  exact sub_pos.mp (hchange ▸ mul_pos hη (inv_pos.mpr hcard))

theorem positive_margin_shrinks_iff (pool gold : Finset I) (score : I → ℝ) {η : ℝ} {a b : I}
    (ha : a ∈ gold) (hb : b ∉ gold) (hη : 0 < η) :
    directStep pool gold score η a - directStep pool gold score η b < score a - score b ↔
      (gold.card : ℝ)⁻¹ < probability pool score a - probability pool score b := by
  rw [← sub_neg, direct_step_margin_change pool gold score η ha hb, ← mul_zero η, mul_lt_mul_iff_of_pos_left hη]
  constructor <;> intro h <;> linarith

/-- A single gold target cannot exhibit the shrinkage mechanism. -/
theorem singleton_gold_margin_increases (pool gold : Finset I) (score : I → ℝ) {η : ℝ} {a b : I}
    (hsub : gold ⊆ pool) (ha : a ∈ gold) (hb : b ∉ gold)
    (hg : gold.card = 1) (hη : 0 < η) :
    score a - score b < directStep pool gold score η a - directStep pool gold score η b := by
  have hp := total_exp_positive pool score ⟨a, hsub ha⟩
  have hp₁ : probability pool score a ≤ 1 := (div_le_iff₀ hp).2
    (by simpa [totalExp] using
      (Finset.single_le_sum (f := fun i => Real.exp (score i))
        (fun i _ => (Real.exp_pos (score i)).le) (hsub ha)))
  have hpb : 0 < probability pool score b := div_pos (Real.exp_pos _) hp
  apply sub_pos.mp
  rw [direct_step_margin_change pool gold score η ha hb, hg]
  apply mul_pos hη
  push_cast
  norm_num
  linarith

end DirectLogits

section TwoClassBound

private noncomputable def expGapRatio (x : ℝ) : ℝ := (Real.exp x - 1) / (Real.exp x + 1)

private theorem expGapRatio_derivative (x : ℝ) :
    HasDerivAt expGapRatio (2 * Real.exp x / (Real.exp x + 1)^2) x := by
  have hdenom : Real.exp x + 1 ≠ 0 := by positivity
  unfold expGapRatio
  convert (((Real.hasDerivAt_exp x).sub_const 1).div
    ((Real.hasDerivAt_exp x).add_const 1) hdenom) using 1
  ring

/-- The two-class probability difference has slope at most one half. -/
theorem two_class_probability_gap_le_half (x : ℝ) (hx : 0 ≤ x) :
    (Real.exp x - 1) / (Real.exp x + 1) ≤ x / 2 := by
  have hderiv z : deriv expGapRatio z ≤ (1/2 : ℝ) := by
    rw [(expGapRatio_derivative z).deriv]
    apply (div_le_iff₀ (by positivity : 0 < (Real.exp z + 1)^2)).2
    nlinarith [sq_nonneg (Real.exp z - 1)]
  have hd : Differentiable ℝ expGapRatio := fun x => (expGapRatio_derivative x).differentiableAt
  have h := image_sub_le_mul_sub_of_deriv_le hd hderiv hx
  simpa [expGapRatio, div_eq_mul_inv, mul_comm] using h

/-- Other candidates add denominator mass, which can only reduce a nonnegative two-class gap. -/
theorem probability_gap_le_half {I : Type*} [DecidableEq I] (pool : Finset I)
    (score : I → ℝ) {a b : I} (ha : a ∈ pool) (hb : b ∈ pool) (hab : a ≠ b)
    (hm : score b ≤ score a) :
    probability pool score a - probability pool score b ≤ (score a - score b) / 2 := by
  have hp : 0 < Real.exp (score a) + Real.exp (score b) := by positivity
  have hpair : ({a, b} : Finset I) ⊆ pool := by
    intro i hi
    rcases Finset.mem_insert.mp hi with rfl | h
    · exact ha
    · rw [Finset.mem_singleton.mp h]
      exact hb
  have htotal : Real.exp (score a) + Real.exp (score b) ≤ totalExp pool score := by
    have hh := Finset.sum_le_sum_of_subset_of_nonneg hpair (fun i _ _ => (Real.exp_pos (score i)).le)
    simpa [totalExp, hab] using hh
  have hn : 0 ≤ Real.exp (score a) - Real.exp (score b) := sub_nonneg.mpr (Real.exp_le_exp.mpr hm)
  have hf : (Real.exp (score a) - Real.exp (score b)) /
      (Real.exp (score a) + Real.exp (score b)) =
      (Real.exp (score a - score b) - 1) / (Real.exp (score a - score b) + 1) := by
    rw [Real.exp_sub]
    have hbpos : Real.exp (score b) ≠ 0 := (Real.exp_pos (score b)).ne'
    field_simp
  calc
    probability pool score a - probability pool score b =
        (Real.exp (score a) - Real.exp (score b)) / totalExp pool score := by
          simp [probability, sub_div]
    _ ≤ (Real.exp (score a) - Real.exp (score b)) /
        (Real.exp (score a) + Real.exp (score b)) :=
      div_le_div_of_nonneg_left hn hp htotal
    _ = _ := hf
    _ ≤ (score a - score b) / 2 := two_class_probability_gap_le_half _ (sub_nonneg.mpr hm)

/-- For a step at most two, a nonnegative gold/non-gold margin becomes strictly positive. -/
theorem direct_step_preserves_order_up_to_two {I : Type*} [DecidableEq I]
    (pool gold : Finset I) (score : I → ℝ) {a b : I} {η : ℝ} (hsub : gold ⊆ pool)
    (ha : a ∈ gold) (hb : b ∉ gold) (hbp : b ∈ pool) (hη : 0 < η) (hη2 : η ≤ 2)
    (hm : score b ≤ score a) : directStep pool gold score η b < directStep pool gold score η a := by
  have hab : a ≠ b := fun heq => hb (heq ▸ ha)
  have hgap := probability_gap_le_half pool score (hsub ha) hbp hab hm
  have hcard : 0 < (gold.card : ℝ) := by exact_mod_cast (Finset.card_pos.mpr ⟨a, ha⟩)
  have hslack : 0 ≤ (1 - η / 2) * (score a - score b) :=
    mul_nonneg (by linarith) (sub_nonneg.mpr hm)
  have hbound := mul_le_mul_of_nonneg_left hgap hη.le
  have hbonus := mul_pos hη (inv_pos.mpr hcard)
  have hstep := direct_step_margin_change pool gold score η ha hb
  nlinarith

end TwoClassBound

section ShrinkExample

noncomputable def shrinkScores (i : Fin 3) : ℝ := if i = 0 then Real.log 8 else 0

/-- A pool with two positive labels has an initially positive margin and change `-η/5`. -/
theorem two_gold_exact_shrink (η : ℝ) :
    0 < shrinkScores 0 - shrinkScores 2 ∧
    (directStep Finset.univ {0, 1} shrinkScores η 0 -
      directStep Finset.univ {0, 1} shrinkScores η 2) - (shrinkScores 0 - shrinkScores 2) =
      -η / 5 := by
  constructor
  · simp [shrinkScores]
    exact Real.log_pos (by norm_num)
  · have ha : (0 : Fin 3) ∈ ({0, 1} : Finset (Fin 3)) := by decide
    have hb : (2 : Fin 3) ∉ ({0, 1} : Finset (Fin 3)) := by decide
    have e₀ : Real.exp (shrinkScores 0) = 8 := by
      simp [shrinkScores, Real.exp_log (by norm_num : (0 : ℝ) < 8)]
    have e₁ : Real.exp (shrinkScores 1) = 1 := by
      have h : (1 : Fin 3) ≠ 0 := by decide
      simp [shrinkScores, h]
    have e₂ : Real.exp (shrinkScores 2) = 1 := by
      have h : (2 : Fin 3) ≠ 0 := by decide
      simp [shrinkScores, h]
    have univ_eq : (Finset.univ : Finset (Fin 3)) = {0, 1, 2} := by decide
    have hz : totalExp Finset.univ shrinkScores = 10 := by
      rw [totalExp, univ_eq, Finset.sum_insert (by decide), Finset.sum_insert (by decide),
        Finset.sum_singleton, e₀, e₁, e₂]
      norm_num
    have hc : ({0, 1} : Finset (Fin 3)).card = 2 := by decide
    rw [direct_step_margin_change _ _ _ _ ha hb, probability, probability, hz, e₀, e₂, hc]
    norm_num
    ring

end ShrinkExample

section SharedContrast

noncomputable def dot {D : Type*} [Fintype D] (a b : D → ℝ) : ℝ := ∑ i, a i * b i

noncomputable def logisticLoss (m : ℝ) : ℝ := Real.log (1 + Real.exp (-m))
noncomputable def logisticFactor (m : ℝ) : ℝ := (1 + Real.exp m)⁻¹

theorem logistic_margin_derivative (m : ℝ) : HasDerivAt logisticLoss (-logisticFactor m) m := by
  have hx : 1 + Real.exp (-m) ≠ 0 := by positivity
  have h₀ := ((hasDerivAt_id m).neg.exp.const_add (1 : ℝ)).log hx
  convert h₀ using 1
  simp [logisticFactor, Real.exp_neg]
  have he : Real.exp m ≠ 0 := (Real.exp_pos _).ne'
  field_simp
  ring

noncomputable def sharedStep {D : Type*} [Fintype D] (w train : D → ℝ) (η : ℝ) (i : D) : ℝ :=
  w i + (η * logisticFactor (dot w train)) * train i

theorem shared_margin_directional_derivative {D : Type*} [Fintype D] (w train dir : D → ℝ) :
    HasDerivAt (fun t => logisticLoss (dot (fun i => w i + t * dir i) train))
      (-logisticFactor (dot w train) * dot dir train) 0 := by
  have hdot (t : ℝ) : dot (fun i => w i + t * dir i) train = dot w train + t * dot dir train := by
    simp [dot, add_mul, Finset.sum_add_distrib, Finset.mul_sum, mul_assoc]
  have hfun : (fun t => logisticLoss (dot (fun i => w i + t * dir i) train)) =
      (fun t => logisticLoss (dot w train + t * dot dir train)) :=
    funext (fun t => congrArg logisticLoss (hdot t))
  rw [hfun]
  have hh := ((hasDerivAt_id (0 : ℝ)).mul_const (dot dir train)).const_add (dot w train)
  have hh' : HasDerivAt (fun t => dot w train + t * dot dir train) (dot dir train) 0 := by
    simpa using hh
  have hout : HasDerivAt logisticLoss (-logisticFactor (dot w train))
      ((fun t : ℝ => dot w train + t * dot dir train) 0) := by
    simpa using logistic_margin_derivative (dot w train)
  have hcomp : HasDerivAt (logisticLoss ∘ fun t : ℝ => dot w train + t * dot dir train)
      (-logisticFactor (dot w train) * dot dir train) 0 := hout.comp 0 hh'
  exact hcomp

/-- A held contrast moves with the signed inner product of its direction and the training direction. -/
theorem shared_step_held_margin_change {D : Type*} [Fintype D] (w train held : D → ℝ) (η : ℝ) :
    dot (sharedStep w train η) held - dot w held =
      η * logisticFactor (dot w train) * dot train held := by
  simp [sharedStep, dot, add_mul, mul_assoc, Finset.sum_add_distrib, Finset.mul_sum]

theorem shared_margin_increases_iff_alignment {D : Type*} [Fintype D]
    (w train held : D → ℝ) {η : ℝ} (hη : 0 < η) :
    dot w held < dot (sharedStep w train η) held ↔ 0 < dot train held := by
  have hp : 0 < logisticFactor (dot w train) := by unfold logisticFactor; positivity
  rw [← sub_pos, shared_step_held_margin_change, mul_pos_iff_of_pos_left (mul_pos hη hp)]

noncomputable def witnessStart (i : Fin 2) : ℝ := if i = 0 then 0 else 1/5
noncomputable def witnessTrain (i : Fin 2) : ℝ := if i = 0 then 1 else 0
noncomputable def witnessHeld (i : Fin 2) : ℝ := if i = 0 then -1 else 1

/-- At an exact training tie, its unit logistic step reverses a positive held margin. -/
theorem shared_unit_step_reverses_held :
    dot witnessStart witnessTrain = 0 ∧ dot witnessStart witnessHeld = 1/5 ∧
    dot (sharedStep witnessStart witnessTrain 1) witnessTrain = 1/2 ∧
    dot (sharedStep witnessStart witnessTrain 1) witnessHeld = -3/10 := by
  have sum_eq (f : Fin 2 → ℝ) : (∑ i, f i) = f 0 + f 1 := by
    have hu : (Finset.univ : Finset (Fin 2)) = {0, 1} := by decide
    rw [hu, Finset.sum_insert (by decide), Finset.sum_singleton]
  simp only [dot, sum_eq, sharedStep, witnessStart, witnessTrain, witnessHeld]
  norm_num [logisticFactor]

end SharedContrast

end KAM.MultiPositiveMargin
