import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
One observed token has native probability p, tilted component probability h
and edited copy probability c. A and B are the separately fitted copy shares.
The signed gain uses natural log scores. Positive favors the matching of
A with h and B with c over the two crossed assignments together.
-/
namespace MixtureInteraction
noncomputable section

def mix (p a d : ℝ) := (1 - a) * p + a * d
def score (p a d : ℝ) := Real.log (mix p a d)
def valid (a : ℝ) : Prop := 0 ≤ a ∧ a < 1
def interaction (p h c A B : ℝ) :=
  (score p B c - score p A c) - (score p B h - score p A h)

variable {p h c A B : ℝ}

theorem mix_pos (hp : 0 < p) (hd : 0 ≤ h) (ha : valid A) :
    0 < mix p A h :=
  add_pos_of_pos_of_nonneg (mul_pos (sub_pos.mpr ha.2) hp) (mul_nonneg ha.1 hd)

theorem determinant (p h c A B : ℝ) :
    mix p B c * mix p A h - mix p B h * mix p A c = p * ((B - A) * (c - h)) := by
  unfold mix
  ring

theorem same_interaction (p h c A B : ℝ) :
    interaction p h c A B =
      (score p B c - score p B h) - (score p A c - score p A h) := by
  unfold interaction
  ring

theorem symmetric_allocation (p h c A B : ℝ) :
    ((score p B h - score p A h) + (score p B c - score p A c)) / 2 +
    ((score p A c - score p A h) + (score p B c - score p B h)) / 2 =
    score p B c - score p A h := by ring

theorem pair_log_difference (hp : 0 < p) (hh : 0 ≤ h) (hc : 0 ≤ c)
    (ha : valid A) (hb : valid B) :
    interaction p h c A B =
      Real.log (mix p B c * mix p A h) - Real.log (mix p B h * mix p A c) := by
  rw [Real.log_mul (mix_pos hp hc hb).ne' (mix_pos hp hh ha).ne',
      Real.log_mul (mix_pos hp hh hb).ne' (mix_pos hp hc ha).ne']
  unfold interaction score
  ring

theorem log_cross_ratio (hp : 0 < p) (hh : 0 ≤ h) (hc : 0 ≤ c)
    (ha : valid A) (hb : valid B) :
    interaction p h c A B =
      Real.log ((mix p B c * mix p A h) / (mix p B h * mix p A c)) := by
  rw [pair_log_difference hp hh hc ha hb,
      Real.log_div (mul_pos (mix_pos hp hc hb) (mix_pos hp hh ha)).ne'
        (mul_pos (mix_pos hp hh hb) (mix_pos hp hc ha)).ne']

theorem exact_interaction (hp : 0 < p) (hh : 0 ≤ h) (hc : 0 ≤ c)
    (ha : valid A) (hb : valid B) :
    interaction p h c A B =
      Real.log (1 + p * ((B - A) * (c - h)) / (mix p B h * mix p A c)) := by
  rw [log_cross_ratio hp hh hc ha hb, ← determinant p h c A B]
  congr 1
  have ht := (mix_pos hp hh hb).ne'
  have hu := (mix_pos hp hc ha).ne'
  field_simp
  ring

theorem positive_iff (hp : 0 < p) (hh : 0 ≤ h) (hc : 0 ≤ c)
    (ha : valid A) (hb : valid B) :
    0 < interaction p h c A B ↔ 0 < (B - A) * (c - h) := by
  rw [pair_log_difference hp hh hc ha hb, sub_pos,
      Real.log_lt_log_iff (mul_pos (mix_pos hp hh hb) (mix_pos hp hc ha))
        (mul_pos (mix_pos hp hc hb) (mix_pos hp hh ha)),
      ← sub_pos, determinant, mul_pos_iff_of_pos_left hp]

theorem negative_iff (hp : 0 < p) (hh : 0 ≤ h) (hc : 0 ≤ c)
    (ha : valid A) (hb : valid B) :
    interaction p h c A B < 0 ↔ (B - A) * (c - h) < 0 := by
  have swap : interaction p h c A B = - interaction p c h A B := by
    unfold interaction
    ring
  rw [swap, neg_neg_iff_pos, positive_iff hp hc hh ha hb,
      show h - c = -(c - h) by ring, mul_neg, neg_pos]

theorem zero_iff (hp : 0 < p) (hh : 0 ≤ h) (hc : 0 ≤ c)
    (ha : valid A) (hb : valid B) :
    interaction p h c A B = 0 ↔ B = A ∨ c = h := by
  have signed : interaction p h c A B = 0 ↔ (B - A) * (c - h) = 0 := by
    rw [le_antisymm_iff, ← not_lt, ← not_lt (a := interaction p h c A B),
        positive_iff hp hh hc ha hb, negative_iff hp hh hc ha hb]
    exact ⟨fun t => le_antisymm (not_lt.mp t.1) (not_lt.mp t.2),
      fun e => by rw [e]; simp⟩
  rw [signed, mul_eq_zero, sub_eq_zero, sub_eq_zero]

theorem miss_interaction (p A B : ℝ) : interaction p 0 0 A B = 0 := by
  unfold interaction
  ring

theorem miss_gain (hp : 0 < p) (ha : valid A) (hb : valid B) :
    score p B 0 - score p A 0 = Real.log (1 - B) - Real.log (1 - A) := by
  simp only [score, mix, mul_zero, add_zero,
    Real.log_mul (sub_pos.mpr ha.2).ne' hp.ne', Real.log_mul (sub_pos.mpr hb.2).ne' hp.ne']
  ring

theorem both_signs :
    interaction (1/4) (1/5) (4/5) (2/5) (1/10) < 0 ∧
    0 < interaction (1/4) (4/5) (1/5) (2/5) (1/10) := by
  have ha : valid (2/5) := by norm_num [valid]
  have hb : valid (1/10) := by norm_num [valid]
  constructor
  · apply (negative_iff (by norm_num) (by norm_num) (by norm_num) ha hb).mpr
    norm_num
  · apply (positive_iff (by norm_num) (by norm_num) (by norm_num) ha hb).mpr
    norm_num

/-- Aggregate scores on a common objective. The regularizer can differ
between gate A and gate B, but it must be the same for either component. -/
theorem common_fit_nonnegative (Ah Ac Bh Bc regA regB : ℝ)
    (left : Bh - regB ≤ Ah - regA) (right : Ac - regA ≤ Bc - regB) :
    0 ≤ (Bc - Ac) - (Bh - Ah) := by linarith

#print axioms mix_pos
#print axioms determinant
#print axioms same_interaction
#print axioms symmetric_allocation
#print axioms pair_log_difference
#print axioms log_cross_ratio
#print axioms exact_interaction
#print axioms positive_iff
#print axioms negative_iff
#print axioms zero_iff
#print axioms miss_interaction
#print axioms miss_gain
#print axioms both_signs
#print axioms common_fit_nonnegative
end
end MixtureInteraction
