import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Data.Finset.Lattice.Fold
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

/-- The exact multiplicative penalty for fitting two signed margins separately
    instead of fitting their mean is a nonnegative square in half odds. -/
theorem pooled_loss_odds_penalty (left right : ℝ) :
    (1 + Real.exp (-left)) * (1 + Real.exp (-right)) -
      (1 + Real.exp (-(left + right) / 2)) ^ 2 =
        (Real.exp (-left / 2) - Real.exp (-right / 2)) ^ 2 := by
  have first : Real.exp (-left) = Real.exp (-left / 2) * Real.exp (-left / 2) := by
    rw [← Real.exp_add]
    congr 1
    ring
  have second : Real.exp (-right) = Real.exp (-right / 2) * Real.exp (-right / 2) := by
    rw [← Real.exp_add]
    congr 1
    ring
  have paired : Real.exp (-(left + right) / 2) =
      Real.exp (-left / 2) * Real.exp (-right / 2) := by
    rw [← Real.exp_add]
    congr 1
    ring
  rw [first, second, paired]
  ring

/-- The pooled logistic loss is bounded by the mean of the two separate losses. -/
theorem pooled_choice_loss_le_mean (left right : ℝ) :
    choiceLoss ((left + right) / 2) ≤ (choiceLoss left + choiceLoss right) / 2 := by
  have product : (1 + Real.exp (-(left + right) / 2)) ^ 2 ≤
      (1 + Real.exp (-left)) * (1 + Real.exp (-right)) := by
    linarith [pooled_loss_odds_penalty left right,
      sq_nonneg (Real.exp (-left / 2) - Real.exp (-right / 2))]
  have log_le := Real.log_le_log (by positivity) product
  rw [pow_two, Real.log_mul (by positivity) (by positivity),
    Real.log_mul (by positivity) (by positivity)] at log_le
  unfold choiceLoss
  rw [show -((left + right) / 2) = -(left + right) / 2 by ring]
  linarith

/-- Moving the individual signed margins in opposite directions leaves the pooled loss fixed. -/
theorem pooled_choice_loss_offset_invariant (left right offset : ℝ) :
    choiceLoss ((left + offset + (right - offset)) / 2) =
      choiceLoss ((left + right) / 2) := by
  congr 1
  ring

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

/-- Any normalized answer rule seeing the same retained input for two distinct gold
answers has at most one expected success across the two presentations. -/
theorem retained_collision_expected_success {Input State Answer : Type*} [Fintype Answer]
    [DecidableEq Answer] (retain : Input → State) (probability : State → Answer → ℝ)
    {x y : Input} {a b : Answer} (collision : retain x = retain y) (different : a ≠ b)
    (nonnegative : ∀ state answer, 0 ≤ probability state answer)
    (normalized : ∀ state, ∑ answer, probability state answer = 1) :
    probability (retain x) a + probability (retain y) b ≤ 1 := by
  rw [← collision, ← normalized (retain x)]
  rw [← Finset.sum_pair different]
  exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) fun answer _ _ =>
    nonnegative (retain x) answer

/-- With independent answer draws on such a pair, the probability of two successes
is the product below. The bound assumes no additional varying input. -/
theorem retained_collision_independent_joint_bound {Input State Answer : Type*} [Fintype Answer]
    [DecidableEq Answer] (retain : Input → State) (probability : State → Answer → ℝ)
    {x y : Input} {a b : Answer} (collision : retain x = retain y) (different : a ≠ b)
    (nonnegative : ∀ state answer, 0 ≤ probability state answer)
    (normalized : ∀ state, ∑ answer, probability state answer = 1) :
    probability (retain x) a * probability (retain y) b ≤ 1 / 4 := by
  let u := probability (retain x) a
  let v := probability (retain y) b
  change u * v ≤ _
  have sumLe : u + v ≤ 1 :=
    retained_collision_expected_success retain probability collision different nonnegative normalized
  have sumNonneg : 0 ≤ u + v := add_nonneg (nonnegative _ _) (nonnegative _ _)
  have squareLe : (u + v) * (u + v) ≤ 1 * 1 :=
    mul_le_mul sumLe sumLe sumNonneg zero_le_one
  nlinarith [sq_nonneg (u - v)]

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

/-- In the exact scalar update, exponentiated margin grows by at least a fixed amount each step. -/
theorem scalar_exp_margin_lower (trajectory : ℕ → ℝ) (η : ℝ) (hη : 0 < η)
    (step : ∀ n, trajectory (n + 1) = trajectory n + η / (1 + Real.exp (trajectory n))) (n : ℕ) :
    Real.exp (trajectory 0) + (n : ℝ) * (η * Real.exp (trajectory 0) /
      (1 + Real.exp (trajectory 0))) ≤ Real.exp (trajectory n) := by
  let base := Real.exp (trajectory 0)
  let rate := η * base / (1 + base)
  have monotoneTrajectory : Monotone trajectory := monotone_nat_of_le_succ (fun k => by
    rw [step]
    exact le_add_of_nonneg_right (by positivity))
  change base + (n : ℝ) * rate ≤ Real.exp (trajectory n)
  induction n with
  | zero => simp [base]
  | succ k ih =>
    let current := Real.exp (trajectory k)
    have grew : base ≤ current := Real.exp_le_exp.mpr (monotoneTrajectory (Nat.zero_le _))
    have p₀ : 0 < base := Real.exp_pos _
    have p₁ : 0 < current := Real.exp_pos _
    have quotient : base / (1 + base) ≤ current / (1 + current) := by
      apply (div_le_div_iff₀ (by linarith [p₀]) (by linarith [p₁])).mpr
      nlinarith [grew]
    have rateLe : rate ≤ current * (η / (1 + current)) := by
      dsimp [rate]
      calc
        η * base / (1 + base) = η * (base / (1 + base)) := by ring
        _ ≤ η * (current / (1 + current)) := mul_le_mul_of_nonneg_left quotient hη.le
        _ = current * (η / (1 + current)) := by ring
    have lowerStep : current + rate ≤ Real.exp (trajectory (k + 1)) := by
      rw [step, Real.exp_add]
      change current + rate ≤ current * Real.exp (η / (1 + current))
      calc
        _ ≤ current * (η / (1 + current) + 1) := by linarith [mul_add current (η / (1 + current)) 1,
          rateLe]
        _ ≤ _ := mul_le_mul_of_nonneg_left (Real.add_one_le_exp _) p₁.le
    rw [Nat.cast_succ]
    change base + ((k : ℝ) + 1) * rate ≤ Real.exp (trajectory (k + 1))
    change base + (k : ℝ) * rate ≤ current at ih
    nlinarith

/-- The scalar logistic training loss is bounded above by the reciprocal of a linear function of steps. -/
theorem scalar_logistic_loss_rate (trajectory : ℕ → ℝ) (η : ℝ) (hη : 0 < η)
    (step : ∀ n, trajectory (n + 1) = trajectory n + η / (1 + Real.exp (trajectory n))) (n : ℕ) :
    choiceLoss (trajectory n) ≤
      (Real.exp (trajectory 0) + (n : ℝ) * (η * Real.exp (trajectory 0) /
        (1 + Real.exp (trajectory 0))))⁻¹ := by
  have h := Real.log_le_sub_one_of_pos (show 0 < 1 + Real.exp (-trajectory n) by positivity)
  calc
    choiceLoss (trajectory n) ≤ Real.exp (-trajectory n) := by
      unfold choiceLoss
      linarith
    _ ≤ _ := by
      rw [Real.exp_neg]
      exact (inv_le_inv₀ (Real.exp_pos _) (by positivity)).mpr
        (scalar_exp_margin_lower trajectory η hη step n)

/-- Subtract the rows of the readout and the two hidden states before
accumulating. This identity holds for the exact finite real expression. -/
theorem mirrored_readout_factored {D : Type*} (coords : Finset D)
    (weightA weightB hiddenA hiddenB : D → ℝ) :
    ((∑ d ∈ coords, weightB d * hiddenB d) - (∑ d ∈ coords, weightA d * hiddenB d)) -
      ((∑ d ∈ coords, weightB d * hiddenA d) - (∑ d ∈ coords, weightA d * hiddenA d)) =
      ∑ d ∈ coords, (weightB d - weightA d) * (hiddenB d - hiddenA d) := by
  have expanded : (∑ d ∈ coords, (weightB d - weightA d) * (hiddenB d - hiddenA d)) =
      ∑ d ∈ coords, ((weightB d * hiddenB d - weightA d * hiddenB d) -
                       (weightB d * hiddenA d - weightA d * hiddenA d)) := by
    apply Finset.sum_congr rfl
    intro d _
    ring
  rw [expanded]
  simp only [Finset.sum_sub_distrib]

noncomputable def strictScore (m : ℝ) : ℝ := if 0 < m then 1 else 0

noncomputable def fairTieScore (m : ℝ) : ℝ := if m = 0 then 1/2 else strictScore m

/-- Giving a fair random decision on exact ties adds one half of the tie count. -/
theorem fair_ties_difference {Case : Type*} (panel : Finset Case) (margin : Case → ℝ) :
    (∑ i ∈ panel, fairTieScore (margin i)) =
      (∑ i ∈ panel, strictScore (margin i)) + ((panel.filter fun i => margin i = 0).card : ℝ)/2 := by
  classical
  have split : ∀ i, fairTieScore (margin i) = strictScore (margin i) +
      if margin i = 0 then 1/2 else 0 := by
    intro i
    by_cases isTie : margin i = 0 <;> simp [isTie, fairTieScore, strictScore]
  simp only [split, Finset.sum_add_distrib]
  rw [← Finset.sum_filter]
  simp [div_eq_mul_inv]

/-- A binary rank comparison is invariant to a shared additive offset. -/
theorem paired_gap_shared_offset (present missing c : ℝ) :
    (present + c) - (missing + c) = present - missing := by ring

/-- Correct within-pair ranks do not imply that a common classification cutoff exists. -/
theorem perfect_pair_rank_can_fail_common_threshold :
    ∃ presentA missingA presentB missingB : ℝ, missingA < presentA ∧ missingB < presentB ∧
      ¬ ∃ cutoff : ℝ, missingA < cutoff ∧ missingB < cutoff ∧ cutoff < presentA ∧ cutoff < presentB := by
  refine ⟨1, 0, 3, 2, by norm_num, by norm_num, ?_⟩
  rintro ⟨cutoff, _, missing, present, _⟩
  linarith

/-- A nonempty group admits one strict cutoff precisely when the largest incomplete score
    is below the smallest complete score. -/
theorem common_strict_threshold_iff {Case : Type*} (panel : Finset Case) (nonempty : panel.Nonempty)
    (present missing : Case → ℝ) :
    (∃ t : ℝ, ∀ i ∈ panel, missing i < t ∧ t < present i) ↔
      panel.sup' nonempty missing < panel.inf' nonempty present := by
  constructor
  · rintro ⟨t, separated⟩
    have lower : panel.sup' nonempty missing < t :=
      (Finset.sup'_lt_iff nonempty).mpr (fun i hi => (separated i hi).1)
    have upper : t < panel.inf' nonempty present :=
      (Finset.lt_inf'_iff nonempty).mpr (fun i hi => (separated i hi).2)
    exact lower.trans upper
  · intro gap
    let mid := (panel.sup' nonempty missing + panel.inf' nonempty present) / 2
    refine ⟨mid, fun i hi => ⟨?_, ?_⟩⟩
    · have lower := Finset.le_sup' missing hi
      dsimp [mid]
      linarith
    · have upper := Finset.inf'_le present hi
      dsimp [mid]
      linarith

/-- Any cutoff that classifies both sides necessarily agrees with each pair's ranking. -/
theorem strict_threshold_implies_pair_rank {Case : Type*} (panel : Finset Case)
    (present missing : Case → ℝ) (threshold : ℝ)
    (separated : ∀ i ∈ panel, missing i < threshold ∧ threshold < present i) :
    ∀ i ∈ panel, missing i < present i := by
  intro i hi
  exact (separated i hi).1.trans (separated i hi).2

/-- A scalar directional derivative of the paired loss is the sum of the
per-input derivatives, with the same coefficient from the joint margin. -/
theorem paired_logistic_replay_derivative {Case : Type*}
    (panel : Finset Case) (score : Case → ℝ → ℝ) (slope : Case → ℝ) (x : ℝ)
    (diff : ∀ i ∈ panel, HasDerivAt (score i) (slope i) x) :
    HasDerivAt (fun t => choiceLoss (∑ i ∈ panel, score i t))
      ((-1 / (1 + Real.exp (∑ i ∈ panel, score i x))) * ∑ i ∈ panel, slope i) x := by
  have inside := HasDerivAt.fun_sum diff
  have composed := (choiceLoss_hasDerivAt (∑ i ∈ panel, score i x)).comp x inside
  simpa only [Function.comp_def] using composed

section SharedReadout

variable {Case : Type*}

noncomputable def sharedLoss (panel : Finset Case) (strength : Case → ℝ) (scale : ℝ) : ℝ :=
  ∑ i ∈ panel, choiceLoss (scale * strength i)

noncomputable def sharedPush (panel : Finset Case) (strength : Case → ℝ) (scale : ℝ) : ℝ :=
  ∑ i ∈ panel, strength i / (1 + Real.exp (scale * strength i))

/-- All examples can share a scalar linear readout of a fixed signed witness. -/
theorem shared_scale_loss_derivative
    (panel : Finset Case) (strength : Case → ℝ) (scale : ℝ) :
    HasDerivAt (sharedLoss panel strength) (-sharedPush panel strength scale) scale := by
  have perExample (i : Case) : HasDerivAt
      (fun a => choiceLoss (a * strength i))
      (-(strength i / (1 + Real.exp (scale * strength i)))) scale := by
    have affine : HasDerivAt (fun a : ℝ => a * strength i) (strength i) scale := by
      simpa using (hasDerivAt_id scale).mul_const (strength i)
    have h := (choiceLoss_hasDerivAt (scale * strength i)).comp scale affine
    simpa [Function.comp_def, div_eq_mul_inv, mul_comm] using h
  simpa only [sharedLoss, sharedPush, Finset.sum_neg_distrib] using
    (HasDerivAt.fun_sum (fun i (_ : i ∈ panel) => perExample i))

theorem shared_scale_push_positive
    {panel : Finset Case} (someCase : panel.Nonempty) (strength : Case → ℝ)
    (positive : ∀ i ∈ panel, 0 < strength i) (scale : ℝ) :
    0 < sharedPush panel strength scale := by
  obtain ⟨i, hi⟩ := someCase
  have term : 0 < strength i / (1 + Real.exp (scale * strength i)) :=
    div_pos (positive i hi) (by positivity)
  apply term.trans_le
  apply Finset.single_le_sum _ hi
  intro j hj
  exact div_nonneg (positive j hj).le (by positivity)

/-- Exact constant-step descent on the one shared readout crosses any finite
threshold when every frozen witness has positive signed strength. -/
theorem shared_scale_descent_unbounded
    {panel : Finset Case} (someCase : panel.Nonempty) (strength : Case → ℝ)
    (positive : ∀ i ∈ panel, 0 < strength i) (trajectory : ℕ → ℝ)
    (η : ℝ) (rate : 0 < η)
    (step : ∀ n, trajectory (n+1) = trajectory n + η * sharedPush panel strength (trajectory n)) :
    ∀ threshold : ℝ, ∃ n, threshold < trajectory n := by
  intro threshold
  by_contra! bounded
  obtain ⟨probe, hp⟩ := someCase
  let increment := η * (strength probe / (1 + Real.exp (threshold * strength probe)))
  have hpPos := positive probe hp
  have incPos : 0 < increment := by
    dsimp [increment]
    exact mul_pos rate (div_pos hpPos (by positivity))
  have minStep (n : ℕ) : increment ≤ η * sharedPush panel strength (trajectory n) := by
    apply mul_le_mul_of_nonneg_left _ rate.le
    calc
      _ ≤ strength probe / (1 + Real.exp (trajectory n * strength probe)) := by
        apply div_le_div_of_nonneg_left hpPos.le (by positivity)
        exact add_le_add_left (Real.exp_le_exp.mpr (mul_le_mul_of_nonneg_right (bounded n) hpPos.le)) _
      _ ≤ _ := by
        apply Finset.single_le_sum _ hp
        intro i hi
        exact div_nonneg (positive i hi).le (by positivity)
  have growth (n : ℕ) : trajectory 0 + (n : ℝ)*increment ≤ trajectory n := by
    induction n with
    | zero => simp
    | succ n ih =>
      rw [Nat.cast_succ, step n]
      linarith [minStep n]
  obtain ⟨n, hn⟩ := exists_nat_gt ((threshold - trajectory 0) / increment)
  have cross := (div_lt_iff₀ incPos).mp hn
  linarith [growth n, bounded n]

/-- After a finite step, all margins exceed any given target for every later
step. The features are frozen and only their common scalar is trained. -/
theorem shared_scale_eventual_margins
    {panel : Finset Case} (someCase : panel.Nonempty) (strength : Case → ℝ)
    (positive : ∀ i ∈ panel, 0 < strength i) (trajectory : ℕ → ℝ)
    (η : ℝ) (rate : 0 < η)
    (step : ∀ n, trajectory (n+1) = trajectory n + η * sharedPush panel strength (trajectory n))
    (target : ℝ) :
    ∃ start : ℕ, ∀ n ≥ start, ∀ i ∈ panel, target < trajectory n * strength i := by
  let cutoff := panel.sup' someCase (fun i => target / strength i)
  obtain ⟨start, beyond⟩ := shared_scale_descent_unbounded someCase strength positive trajectory η rate step cutoff
  have monotone : Monotone trajectory := by
    apply monotone_nat_of_le_succ
    intro n
    rw [step n]
    exact le_add_of_nonneg_right (mul_pos rate (shared_scale_push_positive someCase strength positive _)).le
  refine ⟨start, fun n hn i hi => ?_⟩
  have atCutoff : target / strength i ≤ cutoff := Finset.le_sup' (fun j => target / strength j) hi
  exact (div_lt_iff₀ (positive i hi)).mp (atCutoff.trans_lt (beyond.trans_le (monotone hn)))

end SharedReadout

end KAM.EvidenceLoss
