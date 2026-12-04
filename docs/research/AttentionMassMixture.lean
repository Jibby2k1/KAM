import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic.Ring

/-!
## Convex mixtures of fixed attention source controls

Mixing binary masks of equal cardinality gives a fractional attenuation
between zero and one with the same total sender budget. With queries, keys,
and the normalizer fixed, the attention mass measured by these indicators
is linear in the mixture. A finite dual witness can certify a lower bound
on profile mismatch for every convex mixture of the available controls.

These claims concern fixed attention weights and the local mass read.
They do not identify a discrete source set or imply an edited model effect.
-/

namespace KAM.AttentionMassMixture

open scoped BigOperators

noncomputable section

variable {K J : Type*} [Fintype K] [Fintype J]

def blend (alpha : K → ℝ) (profiles : K → J → ℝ) (j : J) : ℝ :=
  ∑ k, alpha k * profiles k j

def profileDot (left right : J → ℝ) : ℝ :=
  ∑ j, left j * right j

/-- A fixed linear measurement of the averaged profile equals the same
average of the individual measurements. -/
theorem profile_dot_blend (alpha : K → ℝ) (profiles : K → J → ℝ) (p : J → ℝ) :
    profileDot p (blend alpha profiles) = ∑ k, alpha k * profileDot p (profiles k) := by
  unfold profileDot blend
  simp_rw [Finset.mul_sum]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro k _
  apply Finset.sum_congr rfl
  intro j _
  ring

section Binary

variable [DecidableEq J]

def senderBit (senders : Finset J) (j : J) : ℝ :=
  if j ∈ senders then 1 else 0

def attenuation (alpha : K → ℝ) (senders : K → Finset J) : J → ℝ :=
  blend alpha fun k => senderBit (senders k)

omit [Fintype J] in
/-- Each fractional sender indicator is a valid local attenuation. -/
theorem attenuation_bounds (alpha : K → ℝ) (senders : K → Finset J)
    (nonnegative : ∀ k, 0 ≤ alpha k) (unit : ∑ k, alpha k = 1) (j : J) :
    0 ≤ attenuation alpha senders j ∧ attenuation alpha senders j ≤ 1 := by
  unfold attenuation blend
  constructor
  · apply Finset.sum_nonneg
    intro k _
    apply mul_nonneg (nonnegative k)
    change 0 ≤ (if j ∈ senders k then (1 : ℝ) else 0)
    split <;> simp
  · rw [← unit]
    apply Finset.sum_le_sum
    intro k _
    calc
      alpha k * senderBit (senders k) j ≤ alpha k * 1 := by
        apply mul_le_mul_of_nonneg_left _ (nonnegative k)
        unfold senderBit
        split <;> simp
      _ = alpha k := mul_one _

private theorem dot_sender_bit (p : J → ℝ) (senders : Finset J) :
    profileDot p (senderBit senders) = ∑ j ∈ senders, p j := by
  unfold profileDot senderBit
  simp only [mul_ite, mul_one, mul_zero, ← Finset.sum_filter]
  have filtered : Finset.univ.filter (· ∈ senders) = senders := by
    ext j
    simp
  rw [filtered]

/-- Convex mixing preserves the exact token budget of equally sized source
sets. The total is an attenuation weight and need not be a discrete count
of positions with nonzero weights. -/
theorem equal_sender_budget (alpha : K → ℝ) (senders : K → Finset J) (budget : ℕ)
    (unit : ∑ k, alpha k = 1) (size : ∀ k, (senders k).card = budget) :
    (∑ j, attenuation alpha senders j) = (budget : ℝ) := by
  have counted (k : K) : profileDot (fun _ => 1) (senderBit (senders k)) = (budget : ℝ) := by
    rw [dot_sender_bit]
    simp [size k]
  calc
    (∑ j, attenuation alpha senders j) = profileDot (fun _ => 1) (attenuation alpha senders) := by
      simp [profileDot]
    _ = ∑ k, alpha k * (budget : ℝ) := by
      unfold attenuation
      rw [profile_dot_blend]
      simp_rw [counted]
    _ = (budget : ℝ) := by rw [← Finset.sum_mul, unit, one_mul]

/-- For fixed attention probabilities, the mass of a fractional mask is
the same convex mixture of each source set's mass. -/
theorem fixed_attention_mass_linear (alpha : K → ℝ) (senders : K → Finset J) (p : J → ℝ) :
    (∑ j, p j * attenuation alpha senders j) =
      ∑ k, alpha k * (∑ j ∈ senders k, p j) := by
  change profileDot p (blend alpha (fun k => senderBit (senders k))) = _
  rw [profile_dot_blend]
  simp_rw [dot_sender_bit]

end Binary

omit [Fintype J] in
/-- Centering around a common target commutes with a weight-one mixture. -/
theorem blend_centered (alpha : K → ℝ) (profiles : K → J → ℝ) (target : J → ℝ)
    (unit : ∑ k, alpha k = 1) :
    blend alpha (fun k j => profiles k j - target j) =
      fun j => blend alpha profiles j - target j := by
  funext j
  unfold blend
  simp_rw [mul_sub]
  rw [Finset.sum_sub_distrib, ← Finset.sum_mul, unit, one_mul]

/-- An L-infinity-bounded signed witness that separates every candidate
from the target by at least `d` certifies the same lower bound on L1
mismatch for every convex mixture. No optimization or dual attainment
premise is required. -/
theorem convex_mixture_l1_lower_bound (alpha : K → ℝ) (profiles : K → J → ℝ)
    (target witness : J → ℝ) (d : ℝ)
    (nonnegative : ∀ k, 0 ≤ alpha k) (unit : ∑ k, alpha k = 1)
    (bounded : ∀ j, |witness j| ≤ 1)
    (separates : ∀ k, d ≤ ∑ j, witness j * (profiles k j - target j)) :
    d ≤ ∑ j, |blend alpha profiles j - target j| := by
  have pointwise (j : J) (x : ℝ) : witness j * x ≤ |x| := by
    calc
      witness j * x ≤ |witness j * x| := le_abs_self _
      _ = |witness j| * |x| := abs_mul _ _
      _ ≤ 1 * |x| := mul_le_mul_of_nonneg_right (bounded j) (abs_nonneg _)
      _ = |x| := one_mul _
  calc
    d = ∑ k, alpha k * d := by rw [← Finset.sum_mul, unit, one_mul]
    _ ≤ ∑ k, alpha k * profileDot witness (fun j => profiles k j - target j) := by
      apply Finset.sum_le_sum
      intro k _
      exact mul_le_mul_of_nonneg_left (separates k) (nonnegative k)
    _ = profileDot witness (fun j => blend alpha profiles j - target j) := by
      rw [← profile_dot_blend, blend_centered alpha profiles target unit]
    _ ≤ ∑ j, |blend alpha profiles j - target j| := by
      unfold profileDot
      apply Finset.sum_le_sum
      intro j _
      exact pointwise j _

#print axioms profile_dot_blend
#print axioms attenuation_bounds
#print axioms equal_sender_budget
#print axioms fixed_attention_mass_linear
#print axioms blend_centered
#print axioms convex_mixture_l1_lower_bound

end

end KAM.AttentionMassMixture
