import PrefixPredictionRisk

namespace KAM.PrefixPredictionRisk

/-- The causal prefix takes two equiprobable values. The unseen event has a Bernoulli law. -/
noncomputable def twoClassLaw (probability : ℝ) (lo : 0 ≤ probability)
    (hi : probability ≤ 1) : FiniteLaw Bool Bool where
  mass := fun _ => 1 / 2
  eventWeight := fun _ event => if event then probability else 1 - probability
  mass_nonnegative := by intro _; norm_num
  mass_total := by norm_num [Fintype.sum_bool]
  event_nonnegative := by intro _ event; cases event <;> simp [lo, sub_nonneg.mpr hi]
  event_total := by intro _; simp

noncomputable def sign (b : Bool) : ℝ := if b then 1 else -1

noncomputable def equalLaw : FiniteLaw Bool Bool := twoClassLaw (1 / 2) (by norm_num) (by norm_num)

noncomputable def noisyPrefixTarget (observed hidden : Bool) : ℝ := sign observed + sign hidden

inductive Architecture where
  | bank
  | dot
  deriving DecidableEq

/-- The bank state changes when clamped, even though the selected output ignores it. -/
noncomputable def bankActivation (architecture : Architecture) (enabled observed : Bool) : ℝ :=
  if architecture = .bank ∧ enabled = true then 2 * sign observed else 0

noncomputable def readAdapted (architecture : Architecture) (enabled observed : Bool) : ℝ :=
  sign observed + 0 * bankActivation architecture enabled observed

noncomputable def readStatic (_architecture : Architecture) (_enabled : Bool) (_prefix : Bool) : ℝ :=
  0

/-- Future event changes leave predictions invariant whenever the observed prefix agrees. -/
theorem adaptive_prefix_causal (architecture : Architecture) (enabled : Bool)
    (first second : Bool × Bool) (samePrefix : first.1 = second.1) :
    readAdapted architecture enabled first.1 = readAdapted architecture enabled second.1 := by
  rw [samePrefix]

/-- The selected adapted output is the exact within-law prefix conditional mean. -/
theorem first_fixture_adaptive_is_oracle (architecture : Architecture) (enabled : Bool) :
    fineMean equalLaw noisyPrefixTarget = readAdapted architecture enabled := by
  funext observed
  cases observed <;> norm_num [fineMean, equalLaw, twoClassLaw, noisyPrefixTarget,
    readAdapted, sign, Fintype.sum_bool]

/-- The static baseline is the exact conditional mean for the constant observation. -/
theorem first_fixture_static_is_coarse_oracle (architecture : Architecture) (enabled : Bool) :
    coarseMean equalLaw noisyPrefixTarget (fun _ : Bool => ()) ∘ (fun _ : Bool => ()) =
      readStatic architecture enabled := by
  funext observed
  norm_num [coarseMean, coarseMass, fineMean, equalLaw, twoClassLaw, noisyPrefixTarget,
    readStatic, sign, Fintype.sum_bool]

/-- The static baseline already minimizes risk among all prefix-blind constants. -/
theorem first_fixture_static_is_optimal (architecture : Architecture) (enabled : Bool)
    (constant : ℝ) :
    risk equalLaw noisyPrefixTarget (readStatic architecture enabled) ≤
      risk equalLaw noisyPrefixTarget (fun _ => constant) := by
  rw [← first_fixture_static_is_coarse_oracle architecture enabled]
  exact coarse_conditional_mean_minimizes_risk equalLaw noisyPrefixTarget
    (fun _ => ()) (fun _ => constant)

/-- Both architecture-specific adaptations reduce risk by one on this common causal task. -/
theorem both_architectures_strictly_adapt (architecture : Architecture) (enabled : Bool) :
    risk equalLaw noisyPrefixTarget (readAdapted architecture enabled) = 1 ∧
      risk equalLaw noisyPrefixTarget (readStatic architecture enabled) = 2 := by
  constructor
  · norm_num [risk, equalLaw, twoClassLaw, noisyPrefixTarget, sign, readAdapted, Fintype.sum_bool]
  · norm_num [risk, equalLaw, twoClassLaw, noisyPrefixTarget, sign, readStatic, Fintype.sum_bool]

/-- Strict adaptation gains in both arms coexist with zero gain difference and zero clamp effect. -/
theorem zero_architecture_interaction_and_bank_effect :
    0 < risk equalLaw noisyPrefixTarget (readStatic .bank true) -
        risk equalLaw noisyPrefixTarget (readAdapted .bank true) ∧
    0 < risk equalLaw noisyPrefixTarget (readStatic .dot true) -
        risk equalLaw noisyPrefixTarget (readAdapted .dot true) ∧
    (risk equalLaw noisyPrefixTarget (readStatic .bank true) -
        risk equalLaw noisyPrefixTarget (readAdapted .bank true)) -
      (risk equalLaw noisyPrefixTarget (readStatic .dot true) -
        risk equalLaw noisyPrefixTarget (readAdapted .dot true)) = 0 ∧
    risk equalLaw noisyPrefixTarget (readAdapted .bank false) -
        risk equalLaw noisyPrefixTarget (readAdapted .bank true) = 0 ∧
    bankActivation .bank true true ≠ bankActivation .bank false true := by
  have bk := both_architectures_strictly_adapt .bank true
  have dt := both_architectures_strictly_adapt .dot true
  have clamped := both_architectures_strictly_adapt .bank false
  norm_num [bk.1, bk.2, dt.1, dt.2, clamped.1, bankActivation, sign]

/-- Changing the unseen teacher's mixture leaves the observed feature and target map fixed. -/
noncomputable def sourceLaw : FiniteLaw Bool Bool := twoClassLaw (3 / 4) (by norm_num) (by norm_num)
noncomputable def shiftedLaw : FiniteLaw Bool Bool := twoClassLaw (1 / 4) (by norm_num) (by norm_num)
noncomputable def teacherTarget (observed teacher : Bool) : ℝ := sign observed * sign teacher

noncomputable def transferred : Bool → ℝ := fun observed => sign observed / 2
noncomputable def conservative : Bool → ℝ := fun _ => 0
noncomputable def shiftedOracle : Bool → ℝ := fun observed => -sign observed / 2

/-- The two laws have opposite conditional means with exactly the same feature map. -/
theorem shifted_conditional_means :
    fineMean sourceLaw teacherTarget = transferred ∧
      fineMean shiftedLaw teacherTarget = shiftedOracle := by
  constructor <;> funext observed <;> cases observed <;>
    norm_num [fineMean, sourceLaw, shiftedLaw, twoClassLaw, teacherTarget,
      sign, transferred, shiftedOracle, Fintype.sum_bool]

/-- The two fixed predictors switch risk ordering when the latent mixture changes. -/
theorem fixed_predictor_transfer_reversal :
    risk sourceLaw teacherTarget transferred = 3 / 4 ∧
    risk sourceLaw teacherTarget conservative = 1 ∧
    risk shiftedLaw teacherTarget transferred = 7 / 4 ∧
    risk shiftedLaw teacherTarget conservative = 1 ∧
    risk shiftedLaw teacherTarget shiftedOracle = 3 / 4 ∧
    risk sourceLaw teacherTarget transferred < risk sourceLaw teacherTarget conservative ∧
    risk shiftedLaw teacherTarget conservative < risk shiftedLaw teacherTarget transferred := by
  norm_num [risk, sourceLaw, shiftedLaw, twoClassLaw, teacherTarget, sign,
    transferred, shiftedOracle, conservative, Fintype.sum_bool]

/-- Each law's own oracle is optimal over all predictors of the supplied prefix. -/
theorem both_own_law_oracles_are_optimal (candidate : Bool → ℝ) :
    risk sourceLaw teacherTarget transferred ≤ risk sourceLaw teacherTarget candidate ∧
    risk shiftedLaw teacherTarget shiftedOracle ≤ risk shiftedLaw teacherTarget candidate := by
  constructor
  · rw [← shifted_conditional_means.1]
    exact conditional_mean_minimizes_risk sourceLaw teacherTarget candidate
  · rw [← shifted_conditional_means.2]
    exact conditional_mean_minimizes_risk shiftedLaw teacherTarget candidate

end KAM.PrefixPredictionRisk
