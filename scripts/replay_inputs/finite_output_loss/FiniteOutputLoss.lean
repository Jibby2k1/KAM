import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp

open scoped BigOperators

namespace KAM.FiniteOutputLoss

noncomputable section

variable {I : Type*} [Fintype I]

def expectation (p f : I → ℝ) : ℝ := ∑ i, p i * f i

def partition (p d : I → ℝ) : ℝ := expectation p (fun i => Real.exp (d i))

def tilt (p d : I → ℝ) (i : I) : ℝ := p i * Real.exp (d i) / partition p d

def divergence (p r : I → ℝ) : ℝ := expectation p (fun i => Real.log (p i) - Real.log (r i))

def pointGain (p d : I → ℝ) (i : I) : ℝ := Real.log (tilt p d i) - Real.log (p i)

theorem partition_pos (p d : I → ℝ) (hp : ∀ i, 0 < p i) (mass : ∑ i, p i = 1) :
    0 < partition p d := by
  classical
  have nonempty : (Finset.univ : Finset I).Nonempty := by
    by_contra! h
    rw [Finset.not_nonempty_iff_eq_empty.mp h, Finset.sum_empty] at mass
    exact zero_ne_one mass
  unfold partition expectation
  exact Finset.sum_pos (fun i _ => mul_pos (hp i) (Real.exp_pos _)) nonempty

theorem tilt_pos (p d : I → ℝ) (hp : ∀ i, 0 < p i) (mass : ∑ i, p i = 1) (i : I) :
    0 < tilt p d i := div_pos (mul_pos (hp i) (Real.exp_pos _)) (partition_pos p d hp mass)

theorem tilt_mass (p d : I → ℝ) (hp : ∀ i, 0 < p i) (mass : ∑ i, p i = 1) :
    ∑ i, tilt p d i = 1 := by
  simp only [tilt, div_eq_mul_inv, ← Finset.sum_mul]
  change partition p d * (partition p d)⁻¹ = 1
  exact mul_inv_cancel₀ (partition_pos p d hp mass).ne'

theorem log_tilt (p d : I → ℝ) (hp : ∀ i, 0 < p i) (mass : ∑ i, p i = 1) (i : I) :
    Real.log (tilt p d i) = Real.log (p i) + d i - Real.log (partition p d) := by
  rw [tilt, Real.log_div (mul_pos (hp i) (Real.exp_pos _)).ne' (partition_pos p d hp mass).ne',
    Real.log_mul (hp i).ne' (Real.exp_pos _).ne', Real.log_exp]

theorem movement_cost_identity (p d : I → ℝ) (hp : ∀ i, 0 < p i)
    (mass : ∑ i, p i = 1) :
    divergence p (tilt p d) = Real.log (partition p d) - expectation p d := by
  unfold divergence expectation
  rw [← one_mul (Real.log (partition p d)), ← mass, Finset.sum_mul, ← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro i _
  dsimp only
  rw [log_tilt p d hp mass i]
  ring

theorem point_gain_identity (p d : I → ℝ) (hp : ∀ i, 0 < p i)
    (mass : ∑ i, p i = 1) (y : I) :
    pointGain p d y = d y - expectation p d - divergence p (tilt p d) := by
  unfold pointGain
  rw [log_tilt p d hp mass y, movement_cost_identity p d hp mass]
  ring

theorem divergence_nonneg (p r : I → ℝ) (hp : ∀ i, 0 < p i) (hr : ∀ i, 0 < r i)
    (mp : ∑ i, p i = 1) (mr : ∑ i, r i = 1) : 0 ≤ divergence p r := by
  have bound (i : I) : p i - r i ≤ p i * (Real.log (p i) - Real.log (r i)) := by
    have h := Real.log_le_sub_one_of_pos (div_pos (hr i) (hp i))
    rw [Real.log_div (hr i).ne' (hp i).ne'] at h
    have m := mul_le_mul_of_nonneg_left h (hp i).le
    have recovered : p i * (r i / p i) = r i := by
      rw [mul_comm (p i), div_mul_cancel₀ _ (hp i).ne']
    simp only [mul_sub, recovered, mul_one] at m
    linarith
  have hsum := Finset.sum_le_sum (fun i (_ : i ∈ Finset.univ) => bound i)
  rw [Finset.sum_sub_distrib, mp, mr, sub_self] at hsum
  exact hsum

theorem expected_gain_identity (p target d : I → ℝ) (hp : ∀ i, 0 < p i)
    (mp : ∑ i, p i = 1) (mt : ∑ i, target i = 1) :
    expectation target (pointGain p d) =
      expectation target d - expectation p d - divergence p (tilt p d) := by
  unfold expectation
  simp_rw [point_gain_identity p d hp mp]
  change (∑ i, target i * (d i - (∑ j, p j * d j) - divergence p (tilt p d))) = _
  simp_rw [mul_sub]
  rw [Finset.sum_sub_distrib, Finset.sum_sub_distrib, ← Finset.sum_mul, ← Finset.sum_mul,
    mt, one_mul, one_mul]

theorem calibrated_nonpositive_gain (p d : I → ℝ) (hp : ∀ i, 0 < p i)
    (mp : ∑ i, p i = 1) : expectation p (pointGain p d) ≤ 0 := by
  rw [expected_gain_identity p p d hp mp mp, sub_self, zero_sub]
  exact neg_nonpos.mpr (divergence_nonneg p (tilt p d) hp (tilt_pos p d hp mp) mp (tilt_mass p d hp mp))

theorem partition_add_constant (p d : I → ℝ) (c : ℝ) :
    partition p (fun i => d i + c) = partition p d * Real.exp c := by
  unfold partition expectation
  rw [Finset.sum_mul]
  simp_rw [Real.exp_add, mul_assoc]

theorem tilt_add_constant (p d : I → ℝ) (c : ℝ) (i : I) :
    tilt p (fun j => d j + c) i = tilt p d i := by
  unfold tilt
  rw [partition_add_constant, Real.exp_add, ← mul_assoc, mul_div_mul_right _ _ (Real.exp_pos c).ne']

theorem tilt_zero (p : I → ℝ) (mass : ∑ i, p i = 1) (i : I) :
    tilt p (fun _ => 0) i = p i := by
  simp [tilt, partition, expectation, mass]

theorem constant_edit_has_zero_gain (p : I → ℝ) (mass : ∑ i, p i = 1)
    (c : ℝ) (i : I) : pointGain p (fun _ => c) i = 0 := by
  unfold pointGain
  have h := tilt_add_constant p (fun _ => 0) c i
  simp only [zero_add, tilt_zero p mass i] at h
  rw [h, sub_self]

theorem expected_gain_pos_iff_correction_gt_cost (p target d : I → ℝ)
    (hp : ∀ i, 0 < p i) (mp : ∑ i, p i = 1) (mt : ∑ i, target i = 1) :
    0 < expectation target (pointGain p d) ↔
      divergence p (tilt p d) < expectation target d - expectation p d := by
  rw [expected_gain_identity p target d hp mp mt, sub_pos]

end

end KAM.FiniteOutputLoss
