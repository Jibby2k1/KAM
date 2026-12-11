import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
A positive base law on a finite candidate set is exponentially tilted.
The rest of the alphabet is fixed. All results concern finite changes,
with no quadratic approximation or independence assumption.
-/
namespace MemoryTilt
noncomputable section

variable {ι : Type*} (S : Finset ι) (q s : ι → ℝ)

def Z := ∑ i ∈ S, q i * Real.exp (s i)
def law (i : ι) := q i * Real.exp (s i) / Z S q s
def meanScore := ∑ i ∈ S, q i * s i
def cost := Real.log (Z S q s) - meanScore S q s

variable (hq : ∀ i ∈ S, 0 < q i) (hn : ∑ i ∈ S, q i = 1)

include hq hn in
theorem partition_pos : 0 < Z S q s := by
  have ha : S.Nonempty := by
    by_contra h
    rw [Finset.not_nonempty_iff_eq_empty.mp h, Finset.sum_empty] at hn
    exact zero_ne_one hn
  exact Finset.sum_pos (fun i hi => mul_pos (hq i hi) (Real.exp_pos _)) ha

include hq hn in
theorem normalized : ∑ i ∈ S, law S q s i = 1 := by
  unfold law
  simp_rw [div_eq_mul_inv]
  rw [← Finset.sum_mul, ← div_eq_mul_inv]
  exact div_self (partition_pos S q s hq hn).ne'

include hq hn in
theorem log_ratio (i : ι) (hi : i ∈ S) :
    Real.log (law S q s i) - Real.log (q i) = s i - Real.log (Z S q s) := by
  have hu := hq i hi
  unfold law
  rw [Real.log_div (mul_pos hu (Real.exp_pos _)).ne' (partition_pos S q s hq hn).ne',
    Real.log_mul hu.ne' (Real.exp_pos _).ne', Real.log_exp]
  ring

include hq hn in
theorem forward_KL :
    ∑ i ∈ S, q i * (Real.log (q i) - Real.log (law S q s i)) = cost S q s := by
  calc
    _ = ∑ i ∈ S, (q i * Real.log (Z S q s) - q i * s i) := by
        apply Finset.sum_congr rfl
        intro i hi
        rw [← neg_sub, log_ratio S q s hq hn i hi]
        ring
    _ = _ := by rw [Finset.sum_sub_distrib, ← Finset.sum_mul, hn, one_mul]; rfl

include hq hn in
theorem cost_nonneg : 0 ≤ cost S q s := by
  rw [← forward_KL S q s hq hn]
  have he : (0 : ℝ) = ∑ i ∈ S, (q i - law S q s i) := by
    rw [Finset.sum_sub_distrib, normalized S q s hq hn, hn, sub_self]
  rw [he]
  apply Finset.sum_le_sum
  intro i hi
  have hu := hq i hi
  have hv : 0 < law S q s i := div_pos (mul_pos hu (Real.exp_pos _)) (partition_pos S q s hq hn)
  have h := mul_le_mul_of_nonneg_left (Real.log_le_sub_one_of_pos (div_pos hv hu)) hu.le
  rw [Real.log_div hv.ne' hu.ne', mul_sub (q i) (law S q s i / q i), mul_div_cancel₀ _ hu.ne'] at h
  linarith

include hq hn in
theorem predictive_cost (m : ℝ) (hm : 0 < m) :
    ∑ i ∈ S, m * q i * (Real.log (m * q i) - Real.log (m * law S q s i)) =
      m * cost S q s := by
  rw [← forward_KL S q s hq hn, Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro i hi
  have hu := hq i hi
  have hv : 0 < law S q s i := div_pos (mul_pos hu (Real.exp_pos _)) (partition_pos S q s hq hn)
  rw [Real.log_mul hm.ne' hu.ne', Real.log_mul hm.ne' hv.ne']
  ring

include hq hn in
theorem hit_gain (m : ℝ) (hm : 0 < m) (y : ι) (hy : y ∈ S) :
    Real.log (m * law S q s y) - Real.log (m * q y) =
    (s y - meanScore S q s) - m * cost S q s - (1 - m) * cost S q s := by
  have hu := hq y hy
  have hv : 0 < law S q s y := div_pos (mul_pos hu (Real.exp_pos _)) (partition_pos S q s hq hn)
  rw [Real.log_mul hm.ne' hu.ne', Real.log_mul hm.ne' hv.ne', add_sub_add_left_eq_sub,
      log_ratio S q s hq hn y hy]
  unfold cost
  ring

theorem miss_gain (p m k : ℝ) :
    Real.log p - Real.log p = 0 - m * k - (0 - m) * k := by ring

/-- A finite-panel optimizer comparison. The correction includes the difference
of conditional KL costs, even when the overall KL budgets match exactly. -/
theorem matched_gap (hit mass alignA alignB kA kB : ι → ℝ)
    (hbudget : ∑ i ∈ S, mass i * kA i = ∑ i ∈ S, mass i * kB i) :
    (∑ i ∈ S, (alignA i - hit i * kA i)) - (∑ i ∈ S, (alignB i - hit i * kB i)) =
    (∑ i ∈ S, (alignA i - alignB i)) - ∑ i ∈ S, (hit i - mass i) * (kA i - kB i) := by
  have e : ∑ i ∈ S, mass i * (kA i - kB i) = 0 := by
    simp_rw [mul_sub]
    rw [Finset.sum_sub_distrib, hbudget, sub_self]
  simp_rw [sub_mul]
  rw [Finset.sum_sub_distrib (s := S) (f := fun i => hit i * (kA i - kB i)), e]
  simp_rw [mul_sub, Finset.sum_sub_distrib]
  ring

theorem correction_bound (hit mass kA kB : ι → ℝ) :
    (∑ i ∈ S, (hit i - mass i) * (kA i - kB i)) ^ 2 ≤
    (∑ i ∈ S, (hit i - mass i) ^ 2) * ∑ i ∈ S, (kA i - kB i) ^ 2 :=
  Finset.sum_mul_sq_le_sq_mul_sq S (fun i => hit i - mass i) (fun i => kA i - kB i)

end
end MemoryTilt

#print axioms MemoryTilt.partition_pos
#print axioms MemoryTilt.normalized
#print axioms MemoryTilt.log_ratio
#print axioms MemoryTilt.forward_KL
#print axioms MemoryTilt.cost_nonneg
#print axioms MemoryTilt.predictive_cost
#print axioms MemoryTilt.hit_gain
#print axioms MemoryTilt.miss_gain
#print axioms MemoryTilt.matched_gap
#print axioms MemoryTilt.correction_bound
