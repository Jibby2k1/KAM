import Mathlib.Data.Real.Sqrt
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-! Exact-real scalar AdamW transport for each positive diagonal coordinate. -/

namespace KAM.AdamWDiagonalGauge

noncomputable section

def firstMoment (β m g : ℝ) : ℝ := β * m + (1 - β) * g

def secondMoment (β v g : ℝ) : ℝ := β * v + (1 - β) * g ^ 2

def updateWeight (w m v η ε decay : ℝ) : ℝ :=
  (1 - η * decay) * w - η * m / (Real.sqrt v + ε)

theorem first_moment_transport (β m g a : ℝ) (ha : a ≠ 0) :
    firstMoment β (m / a) (g / a) = firstMoment β m g / a := by
  unfold firstMoment
  field_simp

theorem second_moment_transport (β v g a : ℝ) (ha : a ≠ 0) :
    secondMoment β (v / a ^ 2) (g / a) = secondMoment β v g / a ^ 2 := by
  unfold secondMoment
  field_simp

theorem bias_correction_transport (moment scale correction : ℝ) :
    (moment / scale) / correction = (moment / correction) / scale := by
  simp only [div_eq_mul_inv]
  ring

theorem sqrt_second_transport (v : ℝ) {a : ℝ} (ha : 0 < a) :
    Real.sqrt (v / a ^ 2) = Real.sqrt v / a := by
  rw [Real.sqrt_div' v (sq_nonneg a), Real.sqrt_sq ha.le]

theorem shared_clipping_transport (clip g a : ℝ) :
    clip * (g / a) = (clip * g) / a := by
  simp only [div_eq_mul_inv, mul_assoc]

theorem reciprocal_feature_product (x y : ℝ) {a : ℝ} (ha : a ≠ 0) :
    (a * x) * (y / a) = x * y := by
  field_simp

theorem reciprocal_gradient_transport (x y upstream : ℝ) {a : ℝ} (ha : a ≠ 0) :
    upstream * (y / a) = (upstream * y) / a ∧
      upstream * (a * x) = (upstream * x) / (1 / a) := by
  constructor
  · exact shared_clipping_transport upstream y a
  · field_simp

theorem mapped_step_preserves_weight (w m v η ε decay : ℝ) {a : ℝ} (ha : 0 < a)
    (denom : Real.sqrt v + ε ≠ 0) :
    updateWeight (a * w) (m / a) (v / a ^ 2) (a * η) (ε / a) (decay / a) =
      a * updateWeight w m v η ε decay := by
  unfold updateWeight
  rw [sqrt_second_transport v ha, ← add_div]
  field_simp [ha.ne', denom]

theorem native_same_hyperparameters_formula (w m v η ε decay : ℝ) {a : ℝ} (ha : 0 < a)
    (denom : Real.sqrt v + a * ε ≠ 0) :
    updateWeight (a * w) (m / a) (v / a ^ 2) η ε decay / a =
      (1 - η * decay) * w - (η * m) / (a * (Real.sqrt v + a * ε)) := by
  unfold updateWeight
  rw [sqrt_second_transport v ha]
  have bridge : Real.sqrt v / a + ε = (Real.sqrt v + a * ε) / a := by
    field_simp [ha.ne']
  rw [bridge]
  field_simp [ha.ne', denom]

/-- Even an exactly equivalent parameterization takes a different native step.
The strict case with zero stabilizer keeps the denominator and scale explicit. -/
theorem native_zero_epsilon_mismatch (w m η decay : ℝ) {v a : ℝ}
    (ha : 0 < a) (hne : a ≠ 1) (hv : 0 < v) (hm : m ≠ 0) (hη : η ≠ 0) :
    updateWeight (a * w) (m / a) (v / a ^ 2) η 0 decay / a ≠
      updateWeight w m v η 0 decay := by
  have hs : Real.sqrt v ≠ 0 := (Real.sqrt_pos.2 hv).ne'
  intro witness
  rw [native_same_hyperparameters_formula _ _ _ _ _ _ ha (by simpa using hs)] at witness
  unfold updateWeight at witness
  simp only [mul_zero, add_zero] at witness
  have fractions : (η * m) / (a * Real.sqrt v) = η * m / Real.sqrt v := by
    linarith
  have scaled : (η * m) * Real.sqrt v = (η * m) * (a * Real.sqrt v) :=
    (div_eq_div_iff (mul_ne_zero ha.ne' hs) hs).mp fractions
  have cancelled := mul_left_cancel₀ (mul_ne_zero hη hm) scaled
  have equal : 1 * Real.sqrt v = a * Real.sqrt v := by simpa using cancelled
  exact hne (mul_right_cancel₀ hs equal).symm

theorem native_positive_epsilon_mismatch (w m v η decay : ℝ) {ε a : ℝ}
    (ha : 0 < a) (hne : a ≠ 1) (hε : 0 < ε) (hm : m ≠ 0) (hη : η ≠ 0) :
    updateWeight (a * w) (m / a) (v / a ^ 2) η ε decay / a ≠
      updateWeight w m v η ε decay := by
  have baseline : 0 < Real.sqrt v + ε :=
    add_pos_of_nonneg_of_pos (Real.sqrt_nonneg _) hε
  have positive : 0 < Real.sqrt v + a * ε :=
    add_pos_of_nonneg_of_pos (Real.sqrt_nonneg _) (mul_pos ha hε)
  intro witness
  rw [native_same_hyperparameters_formula _ _ _ _ _ _ ha positive.ne'] at witness
  unfold updateWeight at witness
  have fractions : (η * m) / (a * (Real.sqrt v + a * ε)) = η * m / (Real.sqrt v + ε) := by
    linarith
  have cross : (η * m) * (Real.sqrt v + ε) = (η * m) * (a * (Real.sqrt v + a * ε)) :=
    (div_eq_div_iff (mul_pos ha positive).ne' baseline.ne').mp fractions
  have collapsed := mul_left_cancel₀ (mul_ne_zero hη hm) cross
  have factored : (a - 1) * (Real.sqrt v + (a + 1) * ε) = 0 := calc
    _ = a * (Real.sqrt v + a * ε) - (Real.sqrt v + ε) := by ring
    _ = 0 := sub_eq_zero.mpr collapsed.symm
  have remaining : 0 < Real.sqrt v + (a + 1) * ε :=
    add_pos_of_nonneg_of_pos (Real.sqrt_nonneg _) (mul_pos (by linarith) hε)
  exact (mul_ne_zero (sub_ne_zero.mpr hne) remaining.ne') factored

structure State where
  weight : ℝ
  first : ℝ
  second : ℝ

def scaleState (a : ℝ) (state : State) : State :=
  ⟨a * state.weight, state.first / a, state.second / a ^ 2⟩

def step (β₁ β₂ c₁ c₂ η ε decay : ℝ) (state : State) (gradient : ℝ) : State :=
  let m := firstMoment β₁ state.first gradient
  let v := secondMoment β₂ state.second gradient
  ⟨updateWeight state.weight (m / c₁) (v / c₂) η ε decay, m, v⟩

theorem mapped_full_step (β₁ β₂ c₁ c₂ η ε decay : ℝ) (state : State) (gradient : ℝ)
    {a : ℝ} (ha : 0 < a) (hε : 0 < ε) :
    step β₁ β₂ c₁ c₂ (a * η) (ε / a) (decay / a) (scaleState a state) (gradient / a) =
      scaleState a (step β₁ β₂ c₁ c₂ η ε decay state gradient) := by
  unfold step scaleState
  simp only [first_moment_transport _ _ _ _ ha.ne', second_moment_transport _ _ _ _ ha.ne']
  rw [bias_correction_transport (firstMoment β₁ state.first gradient) a c₁,
    bias_correction_transport (secondMoment β₂ state.second gradient) (a ^ 2) c₂]
  have nonzero :
      Real.sqrt (secondMoment β₂ state.second gradient / c₂) + ε ≠ 0 :=
    (add_pos_of_nonneg_of_pos (Real.sqrt_nonneg _) hε).ne'
  rw [mapped_step_preserves_weight _ _ _ _ _ _ ha nonzero]

theorem mapped_constant_hyperparameter_trajectory (β₁ β₂ c₁ c₂ η ε decay : ℝ)
    (gradients : List ℝ) (initial : State) {a : ℝ} (ha : 0 < a) (hε : 0 < ε) :
    (gradients.map (fun g => g / a)).foldl
        (step β₁ β₂ c₁ c₂ (a * η) (ε / a) (decay / a)) (scaleState a initial) =
      scaleState a (gradients.foldl (step β₁ β₂ c₁ c₂ η ε decay) initial) := by
  induction gradients generalizing initial with
  | nil => rfl
  | cons g rest ih =>
      simp only [List.map_cons, List.foldl_cons]
      rw [mapped_full_step _ _ _ _ _ _ _ _ _ ha hε]
      exact ih _

structure Observation where
  rate : ℝ
  correction₁ : ℝ
  correction₂ : ℝ
  gradient : ℝ

def stepObserved (β₁ β₂ ε decay : ℝ) (state : State) (observation : Observation) :
    State :=
  step β₁ β₂ observation.correction₁ observation.correction₂ observation.rate ε decay state observation.gradient

def transportObservation (a : ℝ) (observation : Observation) : Observation :=
  { observation with rate := a * observation.rate, gradient := observation.gradient / a }

/-- The learning rate and both bias corrections can vary at every update. -/
theorem mapped_trajectory_with_rate_and_bias_schedule (β₁ β₂ ε decay : ℝ)
    (observations : List Observation) (initial : State) {a : ℝ}
    (ha : 0 < a) (hε : 0 < ε) :
    (observations.map (transportObservation a)).foldl
        (stepObserved β₁ β₂ (ε / a) (decay / a)) (scaleState a initial) =
      scaleState a (observations.foldl (stepObserved β₁ β₂ ε decay) initial) := by
  induction observations generalizing initial with
  | nil => rfl
  | cons obs rest ih =>
      simp only [List.map_cons, List.foldl_cons]
      change (List.map (transportObservation a) rest).foldl _
        (step β₁ β₂ obs.correction₁ obs.correction₂ (a * obs.rate) (ε / a) (decay / a)
          (scaleState a initial) (obs.gradient / a)) = _
      rw [mapped_full_step _ _ _ _ _ _ _ _ _ ha hε]
      exact ih _

theorem bilinear_native_counterexample :
    (4 : ℝ) * (1 / 4) = 1 * 1 ∧
    updateWeight (4 : ℝ) (1 / 4) (1 / 16) (1 / 8) 0 0 *
      updateWeight (1 / 4) 4 16 (1 / 8) 0 0 = 31 / 64 ∧
    updateWeight (1 : ℝ) 1 1 (1 / 8) 0 0 *
      updateWeight 1 1 1 (1 / 8) 0 0 = 49 / 64 := by
  have hs : Real.sqrt (1 / 16 : ℝ) = 1 / 4 := by
    rw [show (1 / 16 : ℝ) = (1 / 4) ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
  have hfour : Real.sqrt (16 : ℝ) = 4 := by
    rw [show (16 : ℝ) = 4 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
  norm_num [updateWeight, hs, hfour]

end

end KAM.AdamWDiagonalGauge
