import Table

noncomputable section
namespace Gain

def step (m B : ℝ) := 4 * m / B
def lower (M B t : ℝ) := t * M - t ^ 2 * B / 8
def value (M B : ℝ) := 2 * M ^ 2 / B

theorem vertex (M B t : ℝ) (hb : 0 < B) :
    value M B - lower M B t = B * (t - step M B) ^ 2 / 8 := by
  unfold lower value step
  field_simp
  ring

theorem best_lower (M B t : ℝ) (hb : 0 < B) : lower M B t ≤ value M B := by
  rw [← sub_nonneg, vertex _ _ _ hb]
  exact div_nonneg (mul_nonneg hb.le (sq_nonneg _)) (by norm_num)

theorem lower_equality (M B t : ℝ) (hb : 0 < B) :
    lower M B t = value M B ↔ t = step M B := by
  rw [eq_comm, ← sub_eq_zero, vertex _ _ _ hb]
  simp [hb.ne', sub_eq_zero]

theorem noisy_identity (m M B : ℝ) (hb : 0 < B) :
    lower M B (step m B) = 2 * (M ^ 2 - (m - M) ^ 2) / B := by
  unfold lower step
  field_simp
  ring

theorem noisy_positive_iff (m M B : ℝ) (hb : 0 < B) :
    0 < lower M B (step m B) ↔ |m - M| < |M| := by
  rw [noisy_identity _ _ _ hb, div_pos_iff_of_pos_right hb,
    mul_pos_iff_of_pos_left (by norm_num : (0 : ℝ) < 2), sub_pos, sq_lt_sq]

theorem scale_invariance (M B a : ℝ) (ha : a ≠ 0) (hb : 0 < B) :
    value (a * M) (a ^ 2 * B) = value M B ∧
    step (a * M) (a ^ 2 * B) * a = step M B := by
  unfold value step
  constructor <;> field_simp

variable {I : Type} [Fintype I]

theorem estimated_step (w q z h : I → ℝ) (hw : ∀ i, 0 ≤ w i)
    (hb : 0 < power w h) (m : ℝ) :
    2 * (moment w q z h ^ 2 - (m - moment w q z h) ^ 2) / power w h ≤
      saving w q z h (step m (power w h)) := by
  rw [← noisy_identity m _ _ hb]
  exact (saving_bounds w q z h _ hw).1

theorem oracle_step (w q z h : I → ℝ) (hw : ∀ i, 0 ≤ w i)
    (hb : 0 < power w h) :
    value (moment w q z h) (power w h) ≤
      saving w q z h (step (moment w q z h) (power w h)) := by
  rw [← (lower_equality (moment w q z h) _ _ hb).mpr rfl]
  exact (saving_bounds w q z h _ hw).1

theorem some_improvement_iff (w q z h : I → ℝ) (hw : ∀ i, 0 ≤ w i) :
    (∃ t, 0 < saving w q z h t) ↔ moment w q z h ≠ 0 := by
  constructor
  · rintro ⟨t, ht⟩ hz
    have he := (saving_bounds w q z h t hw).2
    rw [hz, mul_zero] at he
    exact ht.not_ge he
  · intro hn
    have hb : 0 < power w h := by
      rcases (power_nonnegative w h hw).eq_or_lt with he | he
      · exact (hn (null_direction w q z h hw he.symm 0).1).elim
      exact he
    exact ⟨_, lt_of_lt_of_le
      (div_pos (mul_pos (by norm_num) (sq_pos_of_ne_zero hn)) hb)
      (oracle_step w q z h hw hb)⟩

theorem noisy_improves (w q z h : I → ℝ) (hw : ∀ i, 0 ≤ w i)
    (hb : 0 < power w h) (m : ℝ) (he : |m - moment w q z h| < |moment w q z h|) :
    0 < saving w q z h (step m (power w h)) := by
  exact lt_of_lt_of_le ((noisy_positive_iff m _ _ hb).mpr he)
    (saving_bounds w q z h _ hw).1

theorem radius_improves (w q z h : I → ℝ) (hw : ∀ i, 0 ≤ w i)
    (hb : 0 < power w h) (m ε : ℝ)
    (he : |m - moment w q z h| ≤ ε) (hmargin : 2 * ε < |m|) :
    0 < saving w q z h (step m (power w h)) := by
  apply noisy_improves w q z h hw hb m
  have ht := abs_add_le (m - moment w q z h) (moment w q z h)
  rw [sub_add_cancel] at ht
  linarith

#print axioms vertex
#print axioms best_lower
#print axioms lower_equality
#print axioms noisy_identity
#print axioms noisy_positive_iff
#print axioms scale_invariance
#print axioms estimated_step
#print axioms oracle_step
#print axioms some_improvement_iff
#print axioms noisy_improves
#print axioms radius_improves

end Gain
