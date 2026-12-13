import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

noncomputable section
namespace Posterior
open Finset

/- Each stream records the probabilities assigned to successive realized
   outcomes. Before prediction n, only indices strictly below n enter trust. -/
def lik (a : ℕ → ℝ) (n : ℕ) := ∏ i ∈ range n, a i

def trust (a c : ℕ → ℝ) (n : ℕ) := lik c n / (lik a n + lik c n)

def mix (a c : ℕ → ℝ) (n : ℕ) :=
  (1 - trust a c n) * a n + trust a c n * c n

def loss (a : ℕ → ℝ) (n : ℕ) := ∑ i ∈ range n, -Real.log (a i)

theorem start (a c : ℕ → ℝ) : trust a c 0 = 1 / 2 := by
  norm_num [trust, lik]

theorem past (a c b d : ℕ → ℝ) (n : ℕ)
    (ha : ∀ i < n, a i = b i) (hc : ∀ i < n, c i = d i) :
    trust a c n = trust b d n := by
  have ea : lik a n = lik b n := prod_congr rfl (fun i hi => ha i (mem_range.mp hi))
  have ec : lik c n = lik d n := prod_congr rfl (fun i hi => hc i (mem_range.mp hi))
  rw [trust, trust, ea, ec]

variable {a c : ℕ → ℝ}

theorem positive (ha : ∀ i, 0 < a i) (n : ℕ) : 0 < lik a n :=
  prod_pos (fun i _ => ha i)

theorem append (a : ℕ → ℝ) (n : ℕ) : lik a (n+1) = lik a n * a n :=
  prod_range_succ a n

theorem ratio (ha : ∀ i, 0 < a i) (hc : ∀ i, 0 < c i) (n : ℕ) :
    mix a c n = (lik a (n+1) + lik c (n+1)) / (lik a n + lik c n) := by
  have h := (add_pos (positive ha n) (positive hc n)).ne'
  rw [mix, trust, append, append]
  field_simp
  ring

theorem mix_pos (ha : ∀ i, 0 < a i) (hc : ∀ i, 0 < c i) (n : ℕ) :
    0 < mix a c n := by
  rw [ratio ha hc]
  exact div_pos (add_pos (positive ha _) (positive hc _)) (add_pos (positive ha _) (positive hc _))

theorem update (ha : ∀ i, 0 < a i) (hc : ∀ i, 0 < c i) (n : ℕ) :
    trust a c (n+1) = trust a c n * c n / mix a c n := by
  have h := (add_pos (positive ha n) (positive hc n)).ne'
  rw [ratio ha hc, trust, trust, append, append]
  field_simp

theorem cumulative (ha : ∀ i, 0 < a i) (hc : ∀ i, 0 < c i) (n : ℕ) :
    lik (mix a c) n = (lik a n + lik c n) / 2 := by
  induction n with
  | zero => norm_num [lik]
  | succ n ih =>
    have h := (add_pos (positive ha n) (positive hc n)).ne'
    rw [append, ih, ratio ha hc]
    field_simp

theorem half (ha : ∀ i, 0 < a i) (hc : ∀ i, 0 < c i) (n : ℕ) :
    max (lik a n) (lik c n) / 2 ≤ lik (mix a c) n := by
  rw [cumulative ha hc]
  exact div_le_div_of_nonneg_right (max_le (le_add_of_nonneg_right (positive hc n).le)
    (le_add_of_nonneg_left (positive ha n).le)) (by norm_num)

theorem log_product (ha : ∀ i, 0 < a i) (n : ℕ) : loss a n = -Real.log (lik a n) := by
  induction n with
  | zero => simp [lik, loss]
  | succ n ih =>
    rw [append, Real.log_mul (positive ha n).ne' (ha n).ne', neg_add, ← ih]
    simp [loss, sum_range_succ, add_comm]

theorem one_bit (ha : ∀ i, 0 < a i) (hc : ∀ i, 0 < c i) (n : ℕ) :
    loss (mix a c) n ≤ min (loss a n) (loss c n) + Real.log 2 := by
  rw [log_product (mix_pos ha hc), log_product ha, log_product hc, cumulative ha hc,
      Real.log_div (add_pos (positive ha _) (positive hc _)).ne' (by norm_num), neg_sub,
      sub_eq_neg_add, add_le_add_iff_right]
  exact le_min (neg_le_neg (Real.log_le_log (positive ha _) (le_add_of_nonneg_right (positive hc _).le)))
    (neg_le_neg (Real.log_le_log (positive hc _) (le_add_of_nonneg_left (positive ha _).le)))


/- A shared strictly positive within-group likelihood cancels from trust. -/
theorem common_factor (a c w : ℕ → ℝ) (hw : ∀ i, 0 < w i) (n : ℕ) :
    trust (fun i => w i * a i) (fun i => w i * c i) n = trust a c n := by
  have h := (positive hw n).ne'
  simp only [trust, lik, prod_mul_distrib, ← mul_add]
  exact mul_div_mul_left _ _ h

theorem reset (a c : ℕ → ℕ → ℝ) (ha : ∀ j i, 0 < a j i)
    (hc : ∀ j i, 0 < c j i) (length : ℕ → ℕ) (d : ℕ) :
    ∑ j ∈ range d, loss (mix (a j) (c j)) (length j) ≤
      (∑ j ∈ range d, min (loss (a j) (length j)) (loss (c j) (length j))) +
      (d : ℝ) * Real.log 2 := by
  have h := sum_le_sum (s := range d) (fun j _ => one_bit (ha j) (hc j) (length j))
  simpa only [sum_add_distrib, sum_const, card_range, nsmul_eq_mul] using h

end Posterior
end

#print axioms Posterior.start
#print axioms Posterior.past
#print axioms Posterior.positive
#print axioms Posterior.append
#print axioms Posterior.ratio
#print axioms Posterior.mix_pos
#print axioms Posterior.update
#print axioms Posterior.cumulative
#print axioms Posterior.half
#print axioms Posterior.log_product
#print axioms Posterior.one_bit
#print axioms Posterior.common_factor
#print axioms Posterior.reset
