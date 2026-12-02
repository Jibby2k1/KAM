import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

namespace KAM.PrefixPredictionRisk

/-- A finite law represented by fine-class masses and within-class event weights. -/
structure FiniteLaw (Fine Event : Type*) [Fintype Fine] [Fintype Event] where
  mass : Fine → ℝ
  eventWeight : Fine → Event → ℝ
  mass_nonnegative : ∀ f, 0 ≤ mass f
  mass_total : ∑ f, mass f = 1
  event_nonnegative : ∀ f e, 0 ≤ eventWeight f e
  event_total : ∀ f, ∑ e, eventWeight f e = 1

noncomputable def fineMean {F E : Type*} [Fintype F] [Fintype E]
    (law : FiniteLaw F E) (target : F → E → ℝ) (f : F) : ℝ :=
  ∑ e, law.eventWeight f e * target f e

noncomputable def risk {F E : Type*} [Fintype F] [Fintype E]
    (law : FiniteLaw F E) (target : F → E → ℝ) (prediction : F → ℝ) : ℝ :=
  ∑ f, law.mass f * (∑ e, law.eventWeight f e * (target f e - prediction f) ^ 2)

noncomputable def displacement {F E : Type*} [Fintype F] [Fintype E]
    (law : FiniteLaw F E) (left right : F → ℝ) : ℝ :=
  ∑ f, law.mass f * (left f - right f) ^ 2

/-- A finite weighted sum splits around any point with zero weighted residual. -/
theorem weighted_square_center_on {E : Type*} (events : Finset E) (weight value : E → ℝ)
    (center estimate : ℝ)
    (centered : ∑ e ∈ events, weight e * (value e - center) = 0) :
    (∑ e ∈ events, weight e * (value e - estimate) ^ 2) =
      (∑ e ∈ events, weight e * (value e - center) ^ 2) +
        (∑ e ∈ events, weight e) * (center - estimate) ^ 2 := by
  calc
    _ = ∑ e ∈ events, ((weight e * (value e - center) ^ 2 +
        2 * (center - estimate) * (weight e * (value e - center))) +
        weight e * (center - estimate) ^ 2) := by
      apply Finset.sum_congr rfl
      intro e _
      ring
    _ = _ := by
      rw [Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.mul_sum, centered,
        ← Finset.sum_mul, mul_zero, add_zero]

/-- Exact normalization and exact centered residuals give the scalar squared-loss split. -/
theorem weighted_square_center {E : Type*} [Fintype E] (weight value : E → ℝ)
    (normalized : ∑ e, weight e = 1) (center estimate : ℝ)
    (centered : ∑ e, weight e * (value e - center) = 0) :
    (∑ e, weight e * (value e - estimate) ^ 2) =
      (∑ e, weight e * (value e - center) ^ 2) + (center - estimate) ^ 2 := by
  simpa only [normalized, one_mul] using
    weighted_square_center_on Finset.univ weight value center estimate centered

/-- The weighted mean supplies exact centering in every fine class. -/
theorem fineMean_centered {F E : Type*} [Fintype F] [Fintype E]
    (law : FiniteLaw F E) (target : F → E → ℝ) (f : F) :
    ∑ e, law.eventWeight f e * (target f e - fineMean law target f) = 0 := by
  simp only [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, law.event_total f,
    one_mul, fineMean, sub_self]

/-- Any exact within-class center gives an additive decomposition of fine-measurable risk. -/
theorem risk_decomposition_of_centered {F E : Type*} [Fintype F] [Fintype E]
    (law : FiniteLaw F E) (target : F → E → ℝ) (center prediction : F → ℝ)
    (centered : ∀ f, ∑ e, law.eventWeight f e * (target f e - center f) = 0) :
    risk law target prediction = risk law target center + displacement law center prediction := by
  unfold risk displacement
  rw [← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro f _
  rw [weighted_square_center (law.eventWeight f) (target f) (law.event_total f)
    (center f) (prediction f) (centered f)]
  ring

/-- Excess risk of any fine-measurable prediction is exactly squared mean displacement. -/
theorem risk_difference_eq_displacement {F E : Type*} [Fintype F] [Fintype E]
    (law : FiniteLaw F E) (target : F → E → ℝ) (prediction : F → ℝ) :
    risk law target prediction - risk law target (fineMean law target) =
      displacement law (fineMean law target) prediction := by
  rw [risk_decomposition_of_centered law target (fineMean law target) prediction
    (fineMean_centered law target)]
  ring

/-- The mean displacement is always nonnegative under nonnegative class masses. -/
theorem displacement_nonnegative {F E : Type*} [Fintype F] [Fintype E]
    (law : FiniteLaw F E) (left right : F → ℝ) :
    0 ≤ displacement law left right := by
  exact Finset.sum_nonneg (fun f _ => mul_nonneg (law.mass_nonnegative f) (sq_nonneg _))

/-- Equality needs pointwise agreement exactly on positive-mass classes. -/
theorem displacement_eq_zero_iff {F E : Type*} [Fintype F] [Fintype E]
    (law : FiniteLaw F E) (left right : F → ℝ) :
    displacement law left right = 0 ↔ ∀ f, 0 < law.mass f → left f = right f := by
  unfold displacement
  rw [Finset.sum_eq_zero_iff_of_nonneg
    (fun f _ => mul_nonneg (law.mass_nonnegative f) (sq_nonneg (left f - right f)))]
  constructor
  · intro terms f positive
    have term := terms f (Finset.mem_univ f)
    rcases mul_eq_zero.mp term with impossible | square
    · exact (ne_of_gt positive impossible).elim
    · apply sub_eq_zero.mp
      exact mul_self_eq_zero.mp (by simpa only [pow_two] using square)
  · intro agreement f _
    rcases eq_or_lt_of_le (law.mass_nonnegative f) with zero | positive
    · simp [← zero]
    · simp [agreement f positive]

/-- The fine conditional mean minimizes risk under its own evaluation law. -/
theorem conditional_mean_minimizes_risk {F E : Type*} [Fintype F] [Fintype E]
    (law : FiniteLaw F E) (target : F → E → ℝ) (prediction : F → ℝ) :
    risk law target (fineMean law target) ≤ risk law target prediction := by
  apply sub_nonneg.mp
  rw [risk_difference_eq_displacement]
  exact displacement_nonnegative law _ _

/-- A coarse baseline is a predictor composed with a deterministic coarsening. -/
theorem coarse_risk_difference {F E C : Type*} [Fintype F] [Fintype E]
    (law : FiniteLaw F E) (target : F → E → ℝ)
    (coarsen : F → C) (baseline : C → ℝ) :
    risk law target (baseline ∘ coarsen) - risk law target (fineMean law target) =
      ∑ f, law.mass f * (fineMean law target f - baseline (coarsen f)) ^ 2 := by
  exact risk_difference_eq_displacement law target (baseline ∘ coarsen)

/-- Coarsening incurs nonnegative excess risk, with equivalence on its positive-mass fibers. -/
theorem coarse_risk_improvement_and_equality {F E C : Type*} [Fintype F] [Fintype E]
    (law : FiniteLaw F E) (target : F → E → ℝ)
    (coarsen : F → C) (baseline : C → ℝ) :
    risk law target (fineMean law target) ≤ risk law target (baseline ∘ coarsen) ∧
      (risk law target (baseline ∘ coarsen) = risk law target (fineMean law target) ↔
        ∀ f, 0 < law.mass f → fineMean law target f = baseline (coarsen f)) := by
  refine ⟨conditional_mean_minimizes_risk law target _, ?_⟩
  rw [← sub_eq_zero, risk_difference_eq_displacement]
  exact displacement_eq_zero_iff law _ _

noncomputable def coarseMass {F E C : Type*} [Fintype F] [Fintype E] [DecidableEq C]
    (law : FiniteLaw F E) (coarsen : F → C) (c : C) : ℝ :=
  ∑ f ∈ Finset.univ.filter (fun f => coarsen f = c), law.mass f

noncomputable def coarseMean {F E C : Type*} [Fintype F] [Fintype E] [DecidableEq C]
    (law : FiniteLaw F E) (target : F → E → ℝ) (coarsen : F → C) (c : C) : ℝ :=
  (∑ f ∈ Finset.univ.filter (fun f => coarsen f = c),
    law.mass f * fineMean law target f) / coarseMass law coarsen c

/-- The coarse mean centers the fine means in each fiber, including zero-mass fibers. -/
theorem coarseMean_centers_fiber {F E C : Type*} [Fintype F] [Fintype E] [DecidableEq C]
    (law : FiniteLaw F E) (target : F → E → ℝ) (coarsen : F → C) (c : C) :
    ∑ f ∈ Finset.univ.filter (fun f => coarsen f = c),
      law.mass f * (fineMean law target f - coarseMean law target coarsen c) = 0 := by
  simp only [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul]
  have result (mass moment : ℝ) (whenZero : mass = 0 → moment = 0) :
      moment - mass * (moment / mass) = 0 := by
    by_cases h : mass = 0
    · simp [h, whenZero h]
    · rw [mul_comm mass, div_mul_cancel₀ moment h, sub_self]
  unfold coarseMean coarseMass
  apply result
  intro zero
  have allZero := (Finset.sum_eq_zero_iff_of_nonneg
    (fun f _ => law.mass_nonnegative f)).mp zero
  exact Finset.sum_eq_zero (fun f hf => by simp [allZero f hf])

/-- The coarse optimum further splits the displacement into between-fine and between-coarse terms. -/
theorem coarse_displacement_split {F E C : Type*} [Fintype F] [Fintype E]
    [Fintype C] [DecidableEq C]
    (law : FiniteLaw F E) (target : F → E → ℝ) (coarsen : F → C) (baseline : C → ℝ) :
    displacement law (fineMean law target) (baseline ∘ coarsen) =
      displacement law (fineMean law target) (coarseMean law target coarsen ∘ coarsen) +
        ∑ c, coarseMass law coarsen c * (coarseMean law target coarsen c - baseline c) ^ 2 := by
  have grouped (p : C → ℝ) :
      displacement law (fineMean law target) (p ∘ coarsen) =
        ∑ c, ∑ f ∈ Finset.univ.filter (fun f => coarsen f = c),
          law.mass f * (fineMean law target f - p c) ^ 2 := by
    unfold displacement
    rw [← Finset.sum_fiberwise Finset.univ coarsen
      (fun f => law.mass f * (fineMean law target f - (p ∘ coarsen) f) ^ 2)]
    apply Finset.sum_congr rfl
    intro c _
    apply Finset.sum_congr rfl
    intro f hf
    simp [Function.comp_apply, (Finset.mem_filter.mp hf).2]
  rw [grouped baseline, grouped (coarseMean law target coarsen), ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro c _
  exact weighted_square_center_on _ law.mass (fineMean law target)
    (coarseMean law target coarsen c) (baseline c) (coarseMean_centers_fiber law target coarsen c)

/-- The coarse conditional mean is optimal among predictors measurable in the coarse view. -/
theorem coarse_conditional_mean_minimizes_risk {F E C : Type*} [Fintype F] [Fintype E]
    [Fintype C] [DecidableEq C]
    (law : FiniteLaw F E) (target : F → E → ℝ) (coarsen : F → C) (baseline : C → ℝ) :
    risk law target (coarseMean law target coarsen ∘ coarsen) ≤
      risk law target (baseline ∘ coarsen) := by
  have nonnegative : 0 ≤
      ∑ c, coarseMass law coarsen c * (coarseMean law target coarsen c - baseline c) ^ 2 := by
    apply Finset.sum_nonneg
    intro c _
    exact mul_nonneg (Finset.sum_nonneg (fun f _ => law.mass_nonnegative f)) (sq_nonneg _)
  rw [risk_decomposition_of_centered law target (fineMean law target) (baseline ∘ coarsen)
      (fineMean_centered law target),
    risk_decomposition_of_centered law target (fineMean law target)
      (coarseMean law target coarsen ∘ coarsen) (fineMean_centered law target),
    coarse_displacement_split law target coarsen baseline]
  linarith

/-- An independent normalized finite noise law with zero mean. -/
structure MeanZeroNoise (N : Type*) [Fintype N] where
  weight : N → ℝ
  value : N → ℝ
  nonnegative : ∀ n, 0 ≤ weight n
  total : ∑ n, weight n = 1
  centered : ∑ n, weight n * value n = 0

noncomputable def noiseVariance {N : Type*} [Fintype N] (noise : MeanZeroNoise N) : ℝ :=
  ∑ n, noise.weight n * (noise.value n) ^ 2

noncomputable def noisyRisk {F E N : Type*} [Fintype F] [Fintype E] [Fintype N]
    (law : FiniteLaw F E) (noise : MeanZeroNoise N) (signal : F → E → ℝ)
    (prediction : F → ℝ) : ℝ :=
  ∑ f, law.mass f * (∑ e, law.eventWeight f e * (∑ n, noise.weight n *
    (signal f e + noise.value n - prediction f) ^ 2))

/-- The additive noise term is nonnegative. -/
theorem noise_variance_nonnegative {N : Type*} [Fintype N] (noise : MeanZeroNoise N) :
    0 ≤ noiseVariance noise :=
  Finset.sum_nonneg (fun n _ => mul_nonneg (noise.nonnegative n) (sq_nonneg _))

/-- Independent mean-zero additive noise increases every predictor risk by the same variance. -/
theorem independent_noise_adds_variance {F E N : Type*}
    [Fintype F] [Fintype E] [Fintype N]
    (law : FiniteLaw F E) (noise : MeanZeroNoise N) (signal : F → E → ℝ)
    (prediction : F → ℝ) :
    noisyRisk law noise signal prediction = risk law signal prediction + noiseVariance noise := by
  have scalar (offset : ℝ) :
      (∑ n, noise.weight n * (offset + noise.value n) ^ 2) =
        offset ^ 2 + noiseVariance noise := by
    have centered : ∑ n, noise.weight n * (offset + noise.value n - offset) = 0 := by
      simpa only [add_sub_cancel_left] using noise.centered
    have result := weighted_square_center noise.weight (fun n => offset + noise.value n)
      noise.total offset 0 centered
    simpa only [sub_zero, add_sub_cancel_left, noiseVariance, add_comm] using result
  have within (f : F) (e : E) :
      (∑ n, noise.weight n * (signal f e + noise.value n - prediction f) ^ 2) =
        (signal f e - prediction f) ^ 2 + noiseVariance noise := by
    calc
      _ = ∑ n, noise.weight n * ((signal f e - prediction f) + noise.value n) ^ 2 := by
        apply Finset.sum_congr rfl
        intro n _
        ring
      _ = _ := scalar (signal f e - prediction f)
  have integrate (f : F) :
      (∑ e, law.eventWeight f e * ((signal f e - prediction f) ^ 2 + noiseVariance noise)) =
        (∑ e, law.eventWeight f e * (signal f e - prediction f) ^ 2) + noiseVariance noise := by
    simp only [mul_add, Finset.sum_add_distrib, ← Finset.sum_mul, law.event_total f, one_mul]
  unfold noisyRisk risk
  simp_rw [within, integrate]
  simp only [mul_add, Finset.sum_add_distrib, ← Finset.sum_mul, law.mass_total, one_mul]

/-- Irreducible independent noise leaves excess risks unchanged. -/
theorem independent_noise_preserves_risk_differences {F E N : Type*}
    [Fintype F] [Fintype E] [Fintype N]
    (law : FiniteLaw F E) (noise : MeanZeroNoise N) (signal : F → E → ℝ)
    (first second : F → ℝ) :
    noisyRisk law noise signal first - noisyRisk law noise signal second =
      risk law signal first - risk law signal second := by
  rw [independent_noise_adds_variance, independent_noise_adds_variance]
  ring

end KAM.PrefixPredictionRisk
