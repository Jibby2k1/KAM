import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

/-!
One target. n is the fixed neural probability. p and q are the original
and alternate smoothed count probabilities. a and b are neural shares.
Loss interaction is joint loss minus the two singly changed losses plus
original loss. Savings have the opposite sign. Effects are descriptive
for fixed predictions, with no division of a training effect into causes.
The four-cell determinant is related to MixtureInteraction.lean. Here the
varying component is the count predictor and we work in negative log loss.
-/
namespace Cross
noncomputable section
def mix (n p a : ℝ) := (1-a)*p+a*n
def L (n p a : ℝ) := - Real.log (mix n p a)
def share (a : ℝ) := 0 ≤ a ∧ a ≤ 1

variable (n p q a b : ℝ)
def interaction := L n q b - L n p b - (L n q a - L n p a)
def smoothPart := ((L n q a - L n p a) + (L n q b - L n p b))/2
def sharePart := ((L n p b - L n p a) + (L n q b - L n q a))/2

theorem determinant :
    mix n p a * mix n q b - mix n p b * mix n q a = n * ((a-b)*(q-p)) := by
  unfold mix
  ring

theorem additive : smoothPart n p q a b + sharePart n p q a b = L n q b - L n p a := by
  unfold smoothPart sharePart
  ring

theorem split :
    smoothPart n p q a b = L n q a - L n p a + interaction n p q a b/2 ∧
    sharePart n p q a b = L n p b - L n p a + interaction n p q a b/2 := by
  unfold smoothPart sharePart interaction
  constructor <;> ring

variable {n p q a b : ℝ}
theorem positive (hn : 0 < n) (hp : 0 < p) (ha : share a) : 0 < mix n p a := by
  rcases ha.1.eq_or_lt with h|h
  · subst a
    simpa [mix] using hp
  exact add_pos_of_nonneg_of_pos (mul_nonneg (sub_nonneg.mpr ha.2) hp.le) (mul_pos h hn)

variable (hn : 0 < n) (hp : 0 < p) (hq : 0 < q) (ha : share a) (hb : share b)
include hn hp hq ha hb

theorem log_products : interaction n p q a b =
    Real.log (mix n p b * mix n q a) - Real.log (mix n p a * mix n q b) := by
  rw [Real.log_mul (positive hn hp hb).ne' (positive hn hq ha).ne',
    Real.log_mul (positive hn hp ha).ne' (positive hn hq hb).ne']
  unfold interaction L
  ring

theorem sign : interaction n p q a b < 0 ↔ 0 < (a-b)*(q-p) := by
  rw [log_products hn hp hq ha hb,sub_neg,
    Real.log_lt_log_iff (mul_pos (positive hn hp hb) (positive hn hq ha))
      (mul_pos (positive hn hp ha) (positive hn hq hb)),
    ← sub_pos,determinant,mul_pos_iff_of_pos_left hn]

theorem reinforcement (higher : p < q) (lower : b < a) :
    interaction n p q a b < 0 ∧
    L n p a - L n q a < L n p b - L n q b ∧
    L n q b - L n q a < L n p b - L n p a := by
  have h := (sign hn hp hq ha hb).mpr (mul_pos (sub_pos.mpr lower) (sub_pos.mpr higher))
  refine ⟨h,?_⟩
  unfold interaction at h
  constructor <;> linarith

theorem opposite (lowerProb : q < p) (lowerShare : b < a) :
    0 < interaction n p q a b := by
  have h := (sign hn hq hp ha hb).mpr
    (mul_pos (sub_pos.mpr lowerShare) (sub_pos.mpr lowerProb))
  unfold interaction at *
  linarith

end
end Cross
#print axioms Cross.determinant
#print axioms Cross.additive
#print axioms Cross.split
#print axioms Cross.positive
#print axioms Cross.log_products
#print axioms Cross.sign
#print axioms Cross.reinforcement
#print axioms Cross.opposite
