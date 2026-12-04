import ThreeLevelLogTilt
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.LinearAlgebra.AffineSpace.Independent
import Mathlib.Analysis.Normed.Module.Basic
import Mathlib.Data.Real.Sqrt
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.Module

/-! Transfer a three-level log-score obstruction to an exact fixed-bank
    write only under the appropriate value-geometry hypotheses. -/

open scoped BigOperators

namespace KAM.ThreeLevelReadoutBoundary

open KAM.ThreeLevelLogTilt

abbrev Row := Fin 3 → ℝ

def normalized (p : Row) : Prop := ∑ i, p i = 1

noncomputable def write {V : Type*} [AddCommGroup V] [Module ℝ V] (v : Fin 3 → V) (p : Row) : V :=
  ∑ i, p i • v i

/-- Specialize Mathlib's existing affine-combination injectivity result
    to the normalized write. No positivity assumption is needed here. -/
theorem injective_write_of_affineIndependent {V : Type*} [AddCommGroup V] [Module ℝ V]
    (v : Fin 3 → V) (independent : AffineIndependent ℝ v)
    {p q : Row} (hp : normalized p) (hq : normalized q) (same : write v p = write v q) : p = q := by
  apply (affineIndependent_iff_eq_of_fintype_affineCombination_eq ℝ v).mp independent p q hp hq
  rw [Finset.affineCombination_eq_linear_combination _ _ _ hp,
      Finset.affineCombination_eq_linear_combination _ _ _ hq]
  exact same

noncomputable def partition (s : Row) : ℝ := ∑ i, Real.exp (s i)
noncomputable def softmax (s : Row) (i : Fin 3) : ℝ := Real.exp (s i) / partition s

private theorem partition_pos (s : Row) : 0 < partition s :=
  Finset.sum_pos (fun i _ => Real.exp_pos (s i)) ⟨0, Finset.mem_univ 0⟩

private theorem softmax_pos (s : Row) (i : Fin 3) : 0 < softmax s i :=
  div_pos (Real.exp_pos _) (partition_pos s)

private theorem softmax_normalized (s : Row) : normalized (softmax s) := by
  simp only [normalized, softmax, div_eq_mul_inv, ← Finset.sum_mul]
  exact mul_inv_cancel₀ (partition_pos s).ne'

private theorem log_softmax (s : Row) (i : Fin 3) :
    Real.log (softmax s i) = s i - Real.log (partition s) := by
  rw [softmax, Real.log_div (Real.exp_pos _).ne' (partition_pos s).ne', Real.log_exp]

noncomputable def targetScores (stock g : Row) (β μ : ℝ) (i : Fin 3) :=
  stock i + logTilt β μ (g i)

noncomputable def affineScores (stock g : Row) (a b : ℝ) (i : Fin 3) :=
  stock i + (a * g i + b)

private theorem target_ratio_residual (stock g : Row) (β μ a b : ℝ) (i : Fin 3) :
    Real.log (softmax (affineScores stock g a b) i / softmax (targetScores stock g β μ) i) =
      -(logTilt β μ (g i) - (a * g i +
        (b + Real.log (partition (targetScores stock g β μ)) -
          Real.log (partition (affineScores stock g a b))))) := by
  rw [Real.log_div (softmax_pos _ i).ne' (softmax_pos _ i).ne', log_softmax, log_softmax]
  unfold affineScores targetScores
  ring

/-- A softmax normalization changes only the common intercept, so the
    affine approximation radius appears in at least one log probability ratio. -/
theorem log_probability_ratio_witness (stock g : Row) (β μ a b : ℝ)
    (ordered01 : g 0 < g 1) (ordered12 : g 1 < g 2) :
    ∃ i : Fin 3, chordGap (logTilt β μ) (g 0) (g 1) (g 2) / 2 ≤
      |Real.log (softmax (affineScores stock g a b) i / softmax (targetScores stock g β μ) i)| := by
  let W : Finset (Fin 3) := Finset.univ
  have hW : W.Nonempty := ⟨0, Finset.mem_univ 0⟩
  let error (i : Fin 3) : ℝ :=
    |Real.log (softmax (affineScores stock g a b) i / softmax (targetScores stock g β μ) i)|
  let radius := W.sup' hW error
  obtain ⟨i, _, at_i⟩ := Finset.exists_mem_eq_sup' hW error
  let intercept := b + Real.log (partition (targetScores stock g β μ)) -
    Real.log (partition (affineScores stock g a b))
  have per_point (j : Fin 3) : |logTilt β μ (g j) - (a * g j + intercept)| ≤ radius := by
    have bound := Finset.le_sup' error (show j ∈ W from Finset.mem_univ j)
    simpa only [radius, error, target_ratio_residual, abs_neg, intercept] using bound
  refine ⟨i, ?_⟩
  change _ ≤ error i
  rw [← at_i]
  exact affine_error_lower _ ordered01 ordered12 a intercept (per_point 0) (per_point 1) (per_point 2)

theorem affine_score_cannot_match_injective_write {V : Type*} [AddCommGroup V] [Module ℝ V]
    (v : Fin 3 → V) (independent : AffineIndependent ℝ v)
    (stock g : Row) (β μ a b : ℝ) (nonzero : β ≠ 0)
    (ordered01 : g 0 < g 1) (ordered12 : g 1 < g 2)
    (first : 0 < massFactor β μ (g 0)) (last : 0 < massFactor β μ (g 2)) :
    write v (softmax (affineScores stock g a b)) ≠ write v (softmax (targetScores stock g β μ)) := by
  intro same
  have probabilities := injective_write_of_affineIndependent v independent
    (softmax_normalized _) (softmax_normalized _) same
  obtain ⟨i, witness⟩ := log_probability_ratio_witness stock g β μ a b ordered01 ordered12
  have floor := log_tilt_strict_chord nonzero ordered01 ordered12 first last
  rw [congrFun probabilities i, div_self (softmax_pos _ i).ne', Real.log_one, abs_zero] at witness
  linarith


noncomputable def coordinateTV (p q : Row) : ℝ := (∑ i, |q i - p i|) / 2
noncomputable def coefficientDistance (p q : Row) : ℝ :=
  Real.sqrt ((q 0 - p 0)^2 + (q 1 - p 1)^2)

private theorem deltas_sum_zero {p q : Row} (hp : normalized p) (hq : normalized q) :
    ∑ i, (q i - p i) = 0 := by
  rw [Finset.sum_sub_distrib, hq, hp, sub_self]

private theorem point_abs_le_half_abs_sum {x y z : ℝ} (zero : x + y + z = 0) :
    |x| ≤ (|x| + |y| + |z|) / 2 := by
  have hs : x = -(y + z) := by linarith
  have htri : |x| ≤ |y| + |z| := by
    rw [hs, abs_neg]
    exact abs_add_le y z
  linarith only [htri]

theorem coordinate_difference_le_TV {p q : Row} (hp : normalized p) (hq : normalized q) (i : Fin 3) :
    |q i - p i| ≤ coordinateTV p q := by
  have zero := deltas_sum_zero hp hq
  rw [Fin.sum_univ_three] at zero
  rw [coordinateTV, Fin.sum_univ_three]
  fin_cases i
  · exact point_abs_le_half_abs_sum zero
  · change |q 1 - p 1| ≤ _
    have bound := point_abs_le_half_abs_sum (x := q 1 - p 1) (y := q 0 - p 0) (z := q 2 - p 2)
        (by linarith only [zero])
    linarith only [bound]
  · change |q 2 - p 2| ≤ _
    have bound := point_abs_le_half_abs_sum (x := q 2 - p 2) (y := q 0 - p 0) (z := q 1 - p 1)
        (by linarith only [zero])
    linarith only [bound]

theorem TV_le_two_coordinate_radius {p q : Row} (hp : normalized p) (hq : normalized q) :
    coordinateTV p q ≤ Real.sqrt 2 * coefficientDistance p q := by
  let x := q 0 - p 0
  let y := q 1 - p 1
  have zero := deltas_sum_zero hp hq
  rw [Fin.sum_univ_three] at zero
  have last : q 2 - p 2 = -(x + y) := by dsimp [x, y]; linarith only [zero]
  have firstTwo : coordinateTV p q ≤ |x| + |y| := by
    rw [coordinateTV, Fin.sum_univ_three, last, abs_neg]
    change (|x| + |y| + |x + y|) / 2 ≤ |x| + |y|
    linarith only [abs_add_le x y]
  have norm2_nonneg : 0 ≤ x^2 + y^2 := add_nonneg (sq_nonneg _) (sq_nonneg _)
  have bound : |x| + |y| ≤ Real.sqrt 2 * Real.sqrt (x^2 + y^2) := by
    apply (sq_le_sq₀ (add_nonneg (abs_nonneg _) (abs_nonneg _))
      (mul_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _))).mp
    rw [mul_pow, Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2), Real.sq_sqrt norm2_nonneg]
    nlinarith only [sq_nonneg (|x| - |y|), sq_abs x, sq_abs y]
  exact firstTwo.trans bound

theorem normalized_write_difference {V : Type*} [AddCommGroup V] [Module ℝ V] (v : Fin 3 → V)
    {p q : Row} (hp : normalized p) (hq : normalized q) :
    write v q - write v p = (q 0 - p 0) • (v 0 - v 2) + (q 1 - p 1) • (v 1 - v 2) := by
  have zero := deltas_sum_zero hp hq
  calc
    _ = ∑ i, (q i - p i) • v i := by
      simp only [write, sub_smul, Finset.sum_sub_distrib]
    _ = ∑ i, (q i - p i) • (v i - v 2) := by
      simp only [smul_sub, Finset.sum_sub_distrib, ← Finset.sum_smul, zero, zero_smul, sub_zero]
    _ = _ := by
      rw [Fin.sum_univ_three, sub_self, smul_zero, add_zero]

/-- A single log probability ratio controls a TV witness, with no lower
    mass requirement except at the corresponding target coordinate. -/
theorem mass_difference_of_log_ratio {p q r : ℝ} (hp : 0 < p) (hq : 0 < q)
    (abs_log : r ≤ |Real.log (q / p)|) :
    p * (1 - Real.exp (-r)) ≤ |q - p| := by
  by_cases h : 0 ≤ Real.log (q / p)
  · rw [abs_of_nonneg h] at abs_log
    have ratio : Real.exp r ≤ q / p := by
      rw [← Real.exp_log (div_pos hq hp)]
      exact Real.exp_le_exp.mpr abs_log
    have scaled := (le_div_iff₀ hp).mp ratio
    have exp_diff : 1 - Real.exp (-r) ≤ Real.exp r - 1 := by
      linarith only [Real.add_one_le_exp r, Real.add_one_le_exp (-r)]
    have moved := mul_le_mul_of_nonneg_left exp_diff hp.le
    nlinarith only [scaled, moved, le_abs_self (q - p)]
  · rw [abs_of_nonpos (le_of_not_ge h)] at abs_log
    have ratio : q / p ≤ Real.exp (-r) :=
      (Real.log_le_iff_le_exp (div_pos hq hp)).mp (by linarith only [abs_log])
    have scaled := (div_le_iff₀ hp).mp ratio
    have captured : p - q ≤ |q - p| := by
      rw [abs_sub_comm]
      exact le_abs_self _
    nlinarith only [scaled, captured]

/-- A lower singular bound for the two anchored payload columns translates
    the restricted score gap into a conditional write separation bound. -/
theorem conditional_write_gap {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]
    (v : Fin 3 → V) (stock g : Row) (β μ a b : ℝ)
    (nonzero : β ≠ 0) (ordered01 : g 0 < g 1) (ordered12 : g 1 < g 2)
    (first : 0 < massFactor β μ (g 0)) (last : 0 < massFactor β μ (g 2))
    {m sigma : ℝ} (sigmaNonnegative : 0 ≤ sigma)
    (targetFloor : ∀ i, m ≤ softmax (targetScores stock g β μ) i)
    (payloadLower : ∀ x y : ℝ, sigma * Real.sqrt (x^2 + y^2) ≤
      ‖x • (v 0 - v 2) + y • (v 1 - v 2)‖) :
    let radius := chordGap (logTilt β μ) (g 0) (g 1) (g 2) / 2
    sigma * m * (1 - Real.exp (-radius)) / Real.sqrt 2 ≤
      ‖write v (softmax (affineScores stock g a b)) - write v (softmax (targetScores stock g β μ))‖ := by
  dsimp only
  let radius := chordGap (logTilt β μ) (g 0) (g 1) (g 2) / 2
  let p := softmax (targetScores stock g β μ)
  let q := softmax (affineScores stock g a b)
  have radiusPositive : 0 < radius :=
    div_pos (log_tilt_strict_chord nonzero ordered01 ordered12 first last) (by norm_num)
  have expBelow : Real.exp (-radius) ≤ 1 := Real.exp_le_one_iff.mpr (neg_nonpos.mpr radiusPositive.le)
  obtain ⟨i, witness⟩ := log_probability_ratio_witness stock g β μ a b ordered01 ordered12
  have mass := mass_difference_of_log_ratio (softmax_pos _ i) (softmax_pos _ i) witness
  have hp : normalized p := softmax_normalized _
  have hq : normalized q := softmax_normalized _
  have stepOne : m * (1 - Real.exp (-radius)) ≤ coordinateTV p q := calc
    _ ≤ p i * (1 - Real.exp (-radius)) :=
      mul_le_mul_of_nonneg_right (targetFloor i) (sub_nonneg.mpr expBelow)
    _ ≤ |q i - p i| := mass
    _ ≤ _ := coordinate_difference_le_TV hp hq i
  have stepTwo : m * (1 - Real.exp (-radius)) / Real.sqrt 2 ≤ coefficientDistance p q :=
    (div_le_iff₀ (Real.sqrt_pos.2 (by norm_num : (0 : ℝ) < 2))).mpr (by
      exact stepOne.trans ((TV_le_two_coordinate_radius hp hq).trans_eq
        (mul_comm (Real.sqrt 2) (coefficientDistance p q))))
  have payload := payloadLower (q 0 - p 0) (q 1 - p 1)
  change _ ≤ ‖write v q - write v p‖
  rw [normalized_write_difference v hp hq]
  calc
    _ = sigma * (m * (1 - Real.exp (-radius)) / Real.sqrt 2) := by ring
    _ ≤ sigma * coefficientDistance p q := mul_le_mul_of_nonneg_left stepTwo sigmaNonnegative
    _ ≤ _ := payload

def collinearValues (i : Fin 3) : ℝ := if i = 0 then 0 else if i = 1 then 1 else 3
noncomputable def collinearP (i : Fin 3) : ℝ := if i = 0 then 3 / 32 else if i = 1 then 7 / 16 else 15 / 32
noncomputable def collinearQ (i : Fin 3) : ℝ := if i = 0 then 5 / 32 else if i = 1 then 11 / 32 else 1 / 2

/-- The exact centered-tilt example's probabilities are not identified by
    its scalar write when its value equals the original feature. -/
theorem collinear_example :
    normalized collinearP ∧ normalized collinearQ ∧ (∀ i, 0 < collinearP i ∧ 0 < collinearQ i) ∧
      collinearP ≠ collinearQ ∧
      write collinearValues collinearP = 59 / 32 ∧ write collinearValues collinearQ = 59 / 32 := by
  have h20 : (2 : Fin 3) ≠ 0 := by decide
  have h21 : (2 : Fin 3) ≠ 1 := by decide
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · norm_num [normalized, collinearP, Fin.sum_univ_three, h20, h21]
  · norm_num [normalized, collinearQ, Fin.sum_univ_three, h20, h21]
  · intro i
    fin_cases i <;> norm_num [collinearP, collinearQ]
  · intro same
    have different := congrFun same 0
    norm_num [collinearP, collinearQ] at different
  · norm_num [write, Fin.sum_univ_three, collinearP, collinearValues, h20, h21, smul_eq_mul]
  · norm_num [write, Fin.sum_univ_three, collinearQ, collinearValues, h20, h21, smul_eq_mul]

end KAM.ThreeLevelReadoutBoundary

#print axioms KAM.ThreeLevelReadoutBoundary.injective_write_of_affineIndependent
#print axioms KAM.ThreeLevelReadoutBoundary.log_probability_ratio_witness
#print axioms KAM.ThreeLevelReadoutBoundary.affine_score_cannot_match_injective_write
#print axioms KAM.ThreeLevelReadoutBoundary.coordinate_difference_le_TV
#print axioms KAM.ThreeLevelReadoutBoundary.TV_le_two_coordinate_radius
#print axioms KAM.ThreeLevelReadoutBoundary.normalized_write_difference
#print axioms KAM.ThreeLevelReadoutBoundary.mass_difference_of_log_ratio
#print axioms KAM.ThreeLevelReadoutBoundary.conditional_write_gap
#print axioms KAM.ThreeLevelReadoutBoundary.collinear_example
