import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Exact-real address selection with one rotary block and a supplied integer address. -/

namespace KAM.RotaryTypedAddress

open Real
open scoped BigOperators

noncomputable def score (frequency : ℝ) (target key : ℤ) : ℝ :=
  cos (frequency * ((key : ℝ) - (target : ℝ)))

theorem score_as_rotary_dot (frequency : ℝ) (target key : ℤ) :
    score frequency target key =
      cos (frequency * key) * cos (frequency * target) +
      sin (frequency * key) * sin (frequency * target) := by
  unfold score
  rw [mul_sub, cos_sub]

theorem target_score (frequency : ℝ) (target : ℤ) :
    score frequency target target = 1 := by
  simp [score]

theorem common_integer_shift (frequency : ℝ) (target key shift : ℤ) :
    score frequency (target + shift) (key + shift) = score frequency target key := by
  unfold score
  push_cast
  congr 2
  ring

theorem off_target_le_neighbor (frequency : ℝ) (target key : ℤ)
    (frequencyPositive : 0 < frequency) (distinct : key ≠ target)
    (phaseRange : frequency * |(key : ℝ) - (target : ℝ)| ≤ π) :
    score frequency target key ≤ cos frequency := by
  have step : 1 ≤ |key - target| :=
    Int.one_le_abs (sub_ne_zero.mpr distinct)
  have realStep : (1 : ℝ) ≤ |(key : ℝ) - (target : ℝ)| := by
    exact_mod_cast step
  have order : frequency ≤ frequency * |(key : ℝ) - (target : ℝ)| := by
    simpa using (mul_le_mul_of_nonneg_left realStep frequencyPositive.le)
  calc
    score frequency target key = cos |frequency * ((key : ℝ) - (target : ℝ))| := by
      unfold score
      exact (cos_abs _).symm
    _ = cos (frequency * |(key : ℝ) - (target : ℝ)|) := by
      rw [abs_mul, abs_of_nonneg frequencyPositive.le]
    _ ≤ cos frequency := cos_le_cos_of_nonneg_of_le_pi frequencyPositive.le phaseRange order

theorem unique_target_with_margin (frequency : ℝ) (target key : ℤ)
    (frequencyPositive : 0 < frequency) (distinct : key ≠ target)
    (phaseRange : frequency * |(key : ℝ) - (target : ℝ)| ≤ π) :
    0 < 1 - cos frequency ∧ 1 - cos frequency ≤
      score frequency target target - score frequency target key := by
  have step : 1 ≤ |key - target| :=
    Int.one_le_abs (sub_ne_zero.mpr distinct)
  have realStep : (1 : ℝ) ≤ |(key : ℝ) - (target : ℝ)| := by
    exact_mod_cast step
  have order : frequency ≤ frequency * |(key : ℝ) - (target : ℝ)| := by
    simpa using (mul_le_mul_of_nonneg_left realStep frequencyPositive.le)
  have cap := order.trans phaseRange
  have hcos : cos frequency < 1 := by
    simpa using (cos_lt_cos_of_nonneg_of_le_pi (show 0 ≤ (0 : ℝ) from le_rfl) cap frequencyPositive)
  constructor
  · linarith
  · rw [target_score]
    linarith [off_target_le_neighbor frequency target key frequencyPositive distinct phaseRange]

theorem adjacent_attains_margin (frequency : ℝ) (target : ℤ) :
    score frequency target target - score frequency target (target + 1) = 1 - cos frequency := by
  rw [target_score, score]
  push_cast
  have one : ((target : ℝ) + 1) - (target : ℝ) = 1 := by ring
  rw [one, mul_one]

theorem delay_offset_decodes (query : ℤ) (high low : ℤ) (frequency : ℝ) :
    let delay := 4 + 8 * high + low
    score frequency (query - delay) (query - delay) = 1 := by
  intro
  exact target_score frequency _

theorem full_turn_collision (target : ℤ) :
    score (2 * π) target (target + 1) = score (2 * π) target target := by
  rw [target_score, score]
  push_cast
  have one : ((target : ℝ) + 1) - (target : ℝ) = 1 := by ring
  rw [one, mul_one, cos_two_pi]

/-- Softmax target probability when every other score is supplied separately. -/
noncomputable def targetWeight {Fin : Type} (frequency beta : ℝ) (target : ℤ)
    (other : Finset Fin) (key : Fin → ℤ) : ℝ :=
  (1 + ∑ i ∈ other, exp (beta * (score frequency target (key i) - 1)))⁻¹

theorem target_weight_at_least {Fin : Type}
    (frequency beta : ℝ) (target : ℤ) (other : Finset Fin) (key : Fin → ℤ)
    (frequencyPositive : 0 < frequency) (betaNonnegative : 0 ≤ beta)
    (distinct : ∀ i ∈ other, key i ≠ target)
    (phaseRange : ∀ i ∈ other, frequency * |(key i : ℝ) - (target : ℝ)| ≤ π) :
    (1 + (other.card : ℝ) * exp (-beta * (1 - cos frequency)))⁻¹ ≤
      targetWeight frequency beta target other key := by
  have hsum : (∑ i ∈ other, exp (beta * (score frequency target (key i) - 1))) ≤
      ∑ _ ∈ other, exp (-beta * (1 - cos frequency)) := by
    apply Finset.sum_le_sum
    intro i hi
    apply exp_le_exp.mpr
    have hscore := off_target_le_neighbor frequency target (key i)
      frequencyPositive (distinct i hi) (phaseRange i hi)
    calc
      beta * (score frequency target (key i) - 1) ≤ beta * (cos frequency - 1) :=
        mul_le_mul_of_nonneg_left (sub_le_sub_right hscore 1) betaNonnegative
      _ = -beta * (1 - cos frequency) := by ring
  rw [Finset.sum_const, nsmul_eq_mul] at hsum
  have hpos : 0 < 1 + ∑ i ∈ other, exp (beta * (score frequency target (key i) - 1)) :=
    add_pos_of_pos_of_nonneg one_pos (Finset.sum_nonneg (fun _ _ => (exp_pos _).le))
  unfold targetWeight
  simpa only [one_div] using one_div_le_one_div_of_le hpos (add_le_add_left hsum 1)

theorem target_weight_at_most_if_adjacent {Fin : Type}
    (frequency beta : ℝ) (target : ℤ) (other : Finset Fin) (key : Fin → ℤ)
    {neighbor : Fin} (member : neighbor ∈ other) (nextKey : key neighbor = target + 1) :
    targetWeight frequency beta target other key ≤
      (1 + exp (-beta * (1 - cos frequency)))⁻¹ := by
  have near :
      exp (beta * (score frequency target (key neighbor) - 1)) =
        exp (-beta * (1 - cos frequency)) := by
    rw [nextKey]
    congr 1
    have hm := adjacent_attains_margin frequency target
    rw [target_score] at hm
    have equal : score frequency target (target + 1) = cos frequency := by linarith
    rw [equal]
    ring
  have hsum := Finset.single_le_sum
    (f := fun i => exp (beta * (score frequency target (key i) - 1)))
    (fun _ _ => (exp_pos _).le) member
  dsimp only at hsum
  rw [near] at hsum
  have hpos : 0 < 1 + exp (-beta * (1 - cos frequency)) := by positivity
  unfold targetWeight
  simpa only [one_div] using one_div_le_one_div_of_le hpos (add_le_add_left hsum 1)

end KAM.RotaryTypedAddress
