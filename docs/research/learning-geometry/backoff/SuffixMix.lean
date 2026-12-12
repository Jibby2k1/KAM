import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

/-!
Finite likelihood maximization with the copy mass held fixed.
The observed token has positive endpoint probabilities B and E on each row.
-/
namespace SuffixMix
noncomputable section
open Finset
def mix (B E t : ℝ) := (1-t)*B + t*E
def prob (p a C L t : ℝ) := (1-a)*p + a*mix C L t
def slope (B E t : ℝ) := (E-B) / mix B E t

theorem endpoints (p a C L t : ℝ) :
    prob p a C L t = mix ((1-a)*p+a*C) ((1-a)*p+a*L) t := by
  unfold prob mix
  ring

theorem fixed_absence (p a t : ℝ) : prob p a 0 0 t = (1-a)*p := by
  simp [prob,mix]

theorem absent_log_gain {p a : ℝ} (hp : 0 < p) (ha : a < 1) (t : ℝ) :
    Real.log (prob p a 0 0 t) - Real.log p = Real.log (1-a) := by
  rw [fixed_absence,Real.log_mul (sub_pos.mpr ha).ne' hp.ne']
  ring

theorem positive {B E t : ℝ} (hb : 0 < B) (he : 0 < E)
    (ht : 0 ≤ t) (ht' : t ≤ 1) : 0 < mix B E t := by
  rcases ht.eq_or_lt with rfl|h
  · simpa [mix] using hb
  exact add_pos_of_nonneg_of_pos (mul_nonneg (sub_nonneg.mpr ht') hb.le) (mul_pos h he)

theorem slope_change {B E t u : ℝ}
    (ht : 0 < mix B E t) (hu : 0 < mix B E u) :
    slope B E t - slope B E u =
    (u-t)*(E-B)^2 / (mix B E t * mix B E u) := by
  unfold slope
  field_simp [ht.ne',hu.ne']
  unfold mix
  ring

theorem slope_decreases {B E t u : ℝ}
    (ht : 0 < mix B E t) (hu : 0 < mix B E u) (h : t ≤ u) :
    slope B E u ≤ slope B E t := by
  rw [← sub_nonneg, slope_change ht hu]
  exact div_nonneg (mul_nonneg (sub_nonneg.mpr h) (sq_nonneg _)) (mul_pos ht hu).le

theorem tangent {B E t u : ℝ} (ht : 0 < mix B E t) (hu : 0 < mix B E u) :
    Real.log (mix B E u) - Real.log (mix B E t) ≤ (u-t) * slope B E t := by
  rw [← Real.log_div hu.ne' ht.ne']
  refine (Real.log_le_sub_one_of_pos (div_pos hu ht)).trans_eq ?_
  unfold slope
  field_simp [ht.ne']
  unfold mix
  ring

variable {I : Type*} [Fintype I]
def objective (B E : I → ℝ) (t : ℝ) := ∑ i, Real.log (mix (B i) (E i) t)
def score (B E : I → ℝ) (t : ℝ) := ∑ i, slope (B i) (E i) t

theorem global_bound {B E : I → ℝ} {t u : ℝ}
    (hb : ∀ i, 0 < B i) (he : ∀ i, 0 < E i)
    (ht : 0 ≤ t) (ht' : t ≤ 1) (hu : 0 ≤ u) (hu' : u ≤ 1) :
    objective B E u - objective B E t ≤ (u-t)*score B E t := by
  unfold objective score
  rw [← sum_sub_distrib, mul_sum]
  exact sum_le_sum fun i _ => tangent (positive (hb i) (he i) ht ht')
    (positive (hb i) (he i) hu hu')

theorem optimal {B E : I → ℝ} {t u : ℝ}
    (hb : ∀ i, 0 < B i) (he : ∀ i, 0 < E i)
    (ht : 0 ≤ t) (ht' : t ≤ 1) (hu : 0 ≤ u) (hu' : u ≤ 1)
    (cert : score B E t = 0 ∨ (t=0 ∧ score B E t ≤ 0) ∨ (t=1 ∧ 0 ≤ score B E t)) :
    objective B E u ≤ objective B E t := by
  apply sub_nonpos.mp
  refine (global_bound hb he ht ht' hu hu').trans ?_
  rcases cert with e|⟨h,s⟩|⟨h,s⟩
  · rw [e,mul_zero]
  · rw [h] at s ⊢
    exact mul_nonpos_of_nonneg_of_nonpos (sub_nonneg.mpr hu) s
  · rw [h] at s ⊢
    exact mul_nonpos_of_nonpos_of_nonneg (sub_nonpos.mpr hu') s
end
end SuffixMix
#print axioms SuffixMix.endpoints
#print axioms SuffixMix.fixed_absence
#print axioms SuffixMix.absent_log_gain
#print axioms SuffixMix.positive
#print axioms SuffixMix.slope_change
#print axioms SuffixMix.slope_decreases
#print axioms SuffixMix.tangent
#print axioms SuffixMix.global_bound
#print axioms SuffixMix.optimal
