import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum

/-! Sharp first-order teacher-progress bounds for positive diagonal
    scaling of the current gradient, in a fixed parameter chart. -/

open scoped BigOperators

namespace KAM.TeacherDiagonalGradient

variable {I : Type*}

noncomputable def positiveMass (s : Finset I) (c : I → ℝ) : ℝ :=
  ∑ i ∈ s, max (c i) 0

noncomputable def negativeMass (s : Finset I) (c : I → ℝ) : ℝ :=
  ∑ i ∈ s, max (-c i) 0

def admissible (s : Finset I) (d : I → ℝ) (m M : ℝ) : Prop :=
  ∀ i ∈ s, m ≤ d i ∧ d i ≤ M

noncomputable def score (s : Finset I) (c d : I → ℝ) : ℝ :=
  ∑ i ∈ s, d i * c i

noncomputable def lower (s : Finset I) (c : I → ℝ) (m M : ℝ) : ℝ :=
  m * positiveMass s c - M * negativeMass s c

noncomputable def upper (s : Finset I) (c : I → ℝ) (m M : ℝ) : ℝ :=
  M * positiveMass s c - m * negativeMass s c

noncomputable def minimizingScale (c : I → ℝ) (m M : ℝ) (i : I) : ℝ :=
  if 0 ≤ c i then m else M

noncomputable def maximizingScale (c : I → ℝ) (m M : ℝ) (i : I) : ℝ :=
  if 0 ≤ c i then M else m

private theorem coordinate_bounds {c d m M : ℝ} (hm : m ≤ d) (hM : d ≤ M) :
    m * max c 0 - M * max (-c) 0 ≤ d * c ∧
      d * c ≤ M * max c 0 - m * max (-c) 0 := by
  by_cases h : 0 ≤ c
  · rw [max_eq_left h, max_eq_right (neg_nonpos.mpr h)]
    simpa using And.intro (mul_le_mul_of_nonneg_right hm h) (mul_le_mul_of_nonneg_right hM h)
  · have hn : c ≤ 0 := (lt_of_not_ge h).le
    rw [max_eq_right hn, max_eq_left (neg_nonneg.mpr hn)]
    simpa [mul_neg] using And.intro (mul_le_mul_of_nonpos_right hM hn) (mul_le_mul_of_nonpos_right hm hn)

theorem scores_in_sharp_bounds {s : Finset I} {c d : I → ℝ} {m M : ℝ}
    (hd : admissible s d m M) : lower s c m M ≤ score s c d ∧ score s c d ≤ upper s c m M := by
  simp only [lower, upper, positiveMass, negativeMass, score, Finset.mul_sum, ← Finset.sum_sub_distrib]
  exact ⟨Finset.sum_le_sum (fun i hi => (coordinate_bounds (hd i hi).1 (hd i hi).2).1),
    Finset.sum_le_sum (fun i hi => (coordinate_bounds (hd i hi).1 (hd i hi).2).2)⟩

theorem minimum_attained (s : Finset I) (c : I → ℝ) {m M : ℝ} (hmM : m ≤ M) :
    admissible s (minimizingScale c m M) m M ∧ score s c (minimizingScale c m M) = lower s c m M := by
  constructor
  · intro i _
    unfold minimizingScale
    split_ifs <;> exact ⟨by first | rfl | assumption, by first | rfl | assumption⟩
  · simp only [score, lower, positiveMass, negativeMass, Finset.mul_sum, ← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl
    intro i _
    by_cases h : 0 ≤ c i
    · simp [minimizingScale, h]
    · have hn : c i ≤ 0 := (lt_of_not_ge h).le
      simp [minimizingScale, h, max_eq_right hn, max_eq_left (neg_nonneg.mpr hn)]

theorem maximum_attained (s : Finset I) (c : I → ℝ) {m M : ℝ} (hmM : m ≤ M) :
    admissible s (maximizingScale c m M) m M ∧ score s c (maximizingScale c m M) = upper s c m M := by
  constructor
  · intro i _
    unfold maximizingScale
    split_ifs <;> exact ⟨by first | rfl | assumption, by first | rfl | assumption⟩
  · simp only [score, upper, positiveMass, negativeMass, Finset.mul_sum, ← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl
    intro i _
    by_cases h : 0 ≤ c i
    · simp [maximizingScale, h]
    · have hn : c i ≤ 0 := (lt_of_not_ge h).le
      simp [maximizingScale, h, max_eq_right hn, max_eq_left (neg_nonneg.mpr hn)]

theorem uniformly_positive_iff (s : Finset I) (c : I → ℝ) {m M : ℝ} (hmM : m ≤ M) :
    (∀ d, admissible s d m M → 0 < score s c d) ↔ 0 < lower s c m M := by
  constructor
  · intro h
    obtain ⟨valid, attained⟩ := minimum_attained s c hmM
    rw [← attained]
    exact h _ valid
  · intro h d hd
    exact lt_of_lt_of_le h (scores_in_sharp_bounds hd).1

theorem uniformly_negative_iff (s : Finset I) (c : I → ℝ) {m M : ℝ} (hmM : m ≤ M) :
    (∀ d, admissible s d m M → score s c d < 0) ↔ upper s c m M < 0 := by
  constructor
  · intro h
    obtain ⟨valid, attained⟩ := maximum_attained s c hmM
    rw [← attained]
    exact h _ valid
  · intro h d hd
    exact lt_of_le_of_lt (scores_in_sharp_bounds hd).2 h

theorem strict_sign_reversal_attainable_iff (s : Finset I) (c : I → ℝ) {m M : ℝ}
    (hmM : m ≤ M) :
    (∃ d₁ d₂, admissible s d₁ m M ∧ admissible s d₂ m M ∧
      0 < score s c d₁ ∧ score s c d₂ < 0) ↔ lower s c m M < 0 ∧ 0 < upper s c m M := by
  constructor
  · rintro ⟨d₁, d₂, hd₁, hd₂, hp, hn⟩
    exact ⟨lt_of_le_of_lt (scores_in_sharp_bounds hd₂).1 hn,
      lt_of_lt_of_le hp (scores_in_sharp_bounds hd₁).2⟩
  · rintro ⟨hn, hp⟩
    obtain ⟨minValid, minAttains⟩ := minimum_attained s c hmM
    obtain ⟨maxValid, maxAttains⟩ := maximum_attained s c hmM
    exact ⟨_, _, maxValid, minValid, maxAttains ▸ hp, minAttains ▸ hn⟩

/-- An error of either sign with uniformly bounded absolute projection
    simply subtracts its radius from the sharp robustness margin. -/
theorem uniformly_positive_with_error_iff (s : Finset I) (c : I → ℝ) {m M error : ℝ}
    (hmM : m ≤ M) (he : 0 ≤ error) :
    (∀ d, admissible s d m M → ∀ e : ℝ, |e| ≤ error → 0 < score s c d + e) ↔
      error < lower s c m M := by
  constructor
  · intro h
    obtain ⟨valid, attained⟩ := minimum_attained s c hmM
    have hmin := h _ valid (-error) (by simp [abs_of_nonneg he])
    rw [attained] at hmin
    linarith
  · intro h d hd e herror
    have hlo := (scores_in_sharp_bounds (c := c) hd).1
    have helo := (abs_le.mp herror).1
    linarith

/-- Teacher work of the step -d_i * g_i, with the teacher direction
    pulled through the fixed differential. -/
def teacherCoefficients (pullback gradient : I → ℝ) (i : I) : ℝ :=
  -pullback i * gradient i

noncomputable def trainingChange (s : Finset I) (gradient d : I → ℝ) : ℝ :=
  -(∑ i ∈ s, d i * gradient i ^ 2)

theorem strict_training_descent {s : Finset I} {gradient d : I → ℝ} {m M : ℝ}
    (hm : 0 < m) (hd : admissible s d m M) (hnz : ∃ i ∈ s, gradient i ≠ 0) :
    trainingChange s gradient d < 0 := by
  obtain ⟨i, hi, hgi⟩ := hnz
  have positive : 0 < ∑ j ∈ s, d j * gradient j ^ 2 :=
    Finset.sum_pos' (fun j hj => mul_nonneg (le_trans hm.le (hd j hj).1) (sq_nonneg _))
      ⟨i, hi, mul_pos (lt_of_lt_of_le hm (hd i hi).1) (sq_pos_of_ne_zero hgi)⟩
  exact neg_neg_of_pos positive

/-- A positive scale change reverses teacher work without reversing training descent. -/
theorem two_coordinate_sign_flip :
    let s : Finset (Fin 2) := Finset.univ
    let g : Fin 2 → ℝ := fun _ => 1
    let p : Fin 2 → ℝ := fun i => if i = 0 then -2 else 1
    let d₀ : Fin 2 → ℝ := fun _ => 1
    let d₁ : Fin 2 → ℝ := fun i => if i = 0 then 1 else 3
    admissible s d₀ 1 3 ∧ admissible s d₁ 1 3 ∧
    score s (teacherCoefficients p g) d₀ = 1 ∧ score s (teacherCoefficients p g) d₁ = -1 ∧
    trainingChange s g d₀ = -2 ∧ trainingChange s g d₁ = -4 := by
  dsimp
  simp [admissible, score, teacherCoefficients, trainingChange, Fin.sum_univ_two, Fin.forall_fin_two]
  norm_num

end KAM.TeacherDiagonalGradient

#print axioms KAM.TeacherDiagonalGradient.scores_in_sharp_bounds
#print axioms KAM.TeacherDiagonalGradient.minimum_attained
#print axioms KAM.TeacherDiagonalGradient.maximum_attained
#print axioms KAM.TeacherDiagonalGradient.uniformly_positive_iff
#print axioms KAM.TeacherDiagonalGradient.uniformly_negative_iff
#print axioms KAM.TeacherDiagonalGradient.strict_sign_reversal_attainable_iff
#print axioms KAM.TeacherDiagonalGradient.uniformly_positive_with_error_iff
#print axioms KAM.TeacherDiagonalGradient.strict_training_descent
#print axioms KAM.TeacherDiagonalGradient.two_coordinate_sign_flip
