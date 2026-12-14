import Mathlib.Data.Real.Sqrt
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace FisherEdit
noncomputable section
variable {ι : Type} [Fintype ι]

def mean (p x : ι → ℝ) : ℝ := ∑ i, p i * x i
def center (p x : ι → ℝ) (i : ι) : ℝ := x i - mean p x
def ip (p x y : ι → ℝ) : ℝ := ∑ i, p i * (x i * y i)
def energy (p x : ι → ℝ) : ℝ := ip p x x
def diff (x q : ι → ℝ) (b : ℝ) (i : ι) := x i - b * q i
def coeff (p x q : ι → ℝ) := ip p x q / energy p q
def along (p x q : ι → ℝ) (i : ι) := coeff p x q * q i
def remnant (p x q : ι → ℝ) := diff x q (coeff p x q)

variable (p x q : ι → ℝ)

theorem mean_center (h : ∑ i, p i = 1) : mean p (center p x) = 0 := by
  unfold center mean
  simp_rw [mul_sub]
  rw [Finset.sum_sub_distrib, ← Finset.sum_mul, h, one_mul, sub_self]

theorem mean_diff (b : ℝ) : mean p (diff x q b) = mean p x - b * mean p q := by
  unfold mean diff
  rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro i _
  ring

theorem zero_remnant (h : ∑ i, p i = 1) :
    mean p (remnant p (center p x) (center p q)) = 0 := by
  unfold remnant
  rw [mean_diff, mean_center p x h, mean_center p q h, mul_zero, sub_zero]

theorem constant_invariance (h : ∑ i, p i = 1) (a : ℝ) :
    center p (fun i => x i + a) = center p x := by
  funext i
  unfold center mean
  simp_rw [mul_add]
  rw [Finset.sum_add_distrib, ← Finset.sum_mul, h]
  ring

theorem nonnegative (h : ∀ i, 0 ≤ p i) : 0 ≤ energy p x := by
  exact Finset.sum_nonneg fun i _ => mul_nonneg (h i) (mul_self_nonneg _)

theorem ip_diff (b : ℝ) : ip p (diff x q b) q = ip p x q - b * energy p q := by
  unfold energy ip diff
  rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro i _
  ring

theorem normal_eq (h : 0 < energy p q) : coeff p x q * energy p q = ip p x q :=
  div_mul_cancel₀ _ h.ne'

theorem orthogonal (h : 0 < energy p q) : ip p (remnant p x q) q = 0 := by
  unfold remnant
  rw [ip_diff, normal_eq p x q h, sub_self]

theorem quadratic (b : ℝ) :
    energy p (diff x q b) = energy p x + b^2 * energy p q - (2*b) * ip p x q := by
  unfold energy ip diff
  rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib,
    ← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro i _
  ring

theorem error_split (h : 0 < energy p q) (b : ℝ) :
    energy p (diff x q b) =
    energy p (remnant p x q) + (b - coeff p x q)^2 * energy p q := by
  unfold remnant
  rw [quadratic, quadratic, ← normal_eq p x q h]
  ring

theorem optimal (h : 0 < energy p q) (b : ℝ) :
    energy p (remnant p x q) ≤ energy p (diff x q b) := by
  rw [error_split p x q h]
  exact le_add_of_nonneg_right (mul_nonneg (sq_nonneg _) h.le)

theorem unique (h : 0 < energy p q) (b : ℝ) :
    energy p (diff x q b) = energy p (remnant p x q) ↔ b = coeff p x q := by
  rw [error_split p x q h, add_eq_left]
  simp [h.ne', sub_eq_zero]

theorem parallel_energy :
    energy p (along p x q) = coeff p x q ^ 2 * energy p q := by
  unfold energy ip along
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro i _
  ring

theorem variance_split (h : 0 < energy p q) :
    energy p x = energy p (along p x q) + energy p (remnant p x q) := by
  have e := error_split p x q h 0
  have hx : diff x q 0 = x := by funext i; simp [diff]
  rw [hx, zero_sub, neg_sq, add_comm] at e
  rw [parallel_energy]
  exact e

theorem fraction_bounds (hp : ∀ i, 0 ≤ p i) (h : 0 < energy p q) (hx : 0 < energy p x) :
    0 ≤ energy p (along p x q) / energy p x ∧ energy p (along p x q) / energy p x ≤ 1 := by
  refine ⟨div_nonneg (nonnegative p _ hp) hx.le, (div_le_one hx).2 ?_⟩
  exact (le_add_of_nonneg_right (nonnegative p (remnant p x q) hp)).trans_eq
    (variance_split p x q h).symm

theorem slope_add (y : ι) :
    center p x y = center p (along p x q) y + center p (remnant p x q) y := by
  have a : mean p (along p x q) = coeff p x q * mean p q := by
    unfold mean along
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro i _
    ring
  unfold center remnant
  rw [mean_diff, a]
  unfold diff along
  ring

theorem score_gap (i j : ι) (c : ℝ) :
    (q i + c * center p q i) - (q j + c * center p q j) = (1+c)*(q i-q j) := by
  unfold center
  ring

theorem reversal (i j : ι) (c : ℝ) (h : q j < q i) :
    q i + c * center p q i < q j + c * center p q j ↔ c < -1 := by
  rw [← sub_neg, score_gap]
  constructor
  · intro hc
    by_contra hn
    exact (not_lt_of_ge (mul_nonneg (show 0 ≤ 1 + c by linarith) (sub_pos.mpr h).le)) hc
  · intro hc
    exact mul_neg_of_neg_of_pos (by linarith) (sub_pos.mpr h)

theorem matched_energy (h : 0 < energy p q) (hx : 0 ≤ energy p x) :
    energy p (fun i => Real.sqrt (energy p x / energy p q) * q i) = energy p x := by
  set b := Real.sqrt (energy p x / energy p q)
  have e : energy p (fun i => b * q i) = b^2 * energy p q := by
    unfold energy ip
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro i _
    ring
  rw [e]
  dsimp [b]
  rw [Real.sq_sqrt (div_nonneg hx h.le), div_mul_cancel₀ _ h.ne']

end
end FisherEdit
#print axioms FisherEdit.mean_center
#print axioms FisherEdit.mean_diff
#print axioms FisherEdit.zero_remnant
#print axioms FisherEdit.constant_invariance
#print axioms FisherEdit.nonnegative
#print axioms FisherEdit.ip_diff
#print axioms FisherEdit.normal_eq
#print axioms FisherEdit.orthogonal
#print axioms FisherEdit.quadratic
#print axioms FisherEdit.error_split
#print axioms FisherEdit.optimal
#print axioms FisherEdit.unique
#print axioms FisherEdit.parallel_energy
#print axioms FisherEdit.variance_split
#print axioms FisherEdit.fraction_bounds
#print axioms FisherEdit.slope_add
#print axioms FisherEdit.score_gap
#print axioms FisherEdit.reversal
#print axioms FisherEdit.matched_energy
