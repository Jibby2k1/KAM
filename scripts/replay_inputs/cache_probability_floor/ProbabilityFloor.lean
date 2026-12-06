import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

open scoped BigOperators

namespace ProbabilityFloor
variable {ι : Type*}

noncomputable def surplus (p q : ι → ℝ) (floor : ℝ) (i : ι) :=
  max 0 (q i - floor*p i)

/-- Leave the required probability on every byte and distribute the
remaining mass proportionally to the proposal's positive surplus. -/
noncomputable def repair (s : Finset ι) (p q : ι → ℝ) (floor : ℝ) (i : ι) :=
  floor*p i + ((1-floor)/(∑ j ∈ s, surplus p q floor j))*surplus p q floor i

theorem positive_surplus (s : Finset ι) (p q : ι → ℝ) (floor : ℝ)
    (hp : ∑ i ∈ s, p i = 1) (hq : ∑ i ∈ s, q i = 1) (hf : floor < 1) :
    0 < ∑ i ∈ s, surplus p q floor i := by
  have h := Finset.sum_le_sum (s := s) (f := fun i => q i - floor*p i)
    (g := surplus p q floor) (fun i _ => le_max_right 0 (q i-floor*p i))
  rw [Finset.sum_sub_distrib, ← Finset.mul_sum, hp, hq, mul_one] at h
  exact lt_of_lt_of_le (sub_pos.mpr hf) h

theorem repair_mass (s : Finset ι) (p q : ι → ℝ) (floor : ℝ)
    (hp : ∑ i ∈ s, p i = 1) (hq : ∑ i ∈ s, q i = 1) (hf : floor < 1) :
    ∑ i ∈ s, repair s p q floor i = 1 := by
  have h := (positive_surplus s p q floor hp hq hf).ne'
  unfold repair
  rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, hp, mul_one]
  field_simp; ring

theorem repair_floor (s : Finset ι) (p q : ι → ℝ) (floor : ℝ)
    (hp : ∑ i ∈ s, p i = 1) (hq : ∑ i ∈ s, q i = 1) (hf : floor < 1) (i : ι) :
    floor*p i ≤ repair s p q floor i := by
  unfold repair
  exact le_add_of_nonneg_right (mul_nonneg
    (div_nonneg (sub_pos.mpr hf).le (positive_surplus s p q floor hp hq hf).le)
    (le_max_left 0 _))

theorem repair_identity (s : Finset ι) (p q : ι → ℝ) (floor : ℝ)
    (hp : ∑ i ∈ s, p i = 1) (hq : ∑ i ∈ s, q i = 1) (hf : floor < 1)
    (already : ∀ i ∈ s, floor*p i ≤ q i) (i : ι) (hi : i ∈ s) :
    repair s p q floor i = q i := by
  have hs : (∑ j ∈ s, surplus p q floor j) = 1-floor := by
    calc
      _ = ∑ j ∈ s, (q j-floor*p j) := by
        apply Finset.sum_congr rfl
        intro j hj
        exact max_eq_right (sub_nonneg.mpr (already j hj))
      _ = _ := by
        rw [Finset.sum_sub_distrib, ← Finset.mul_sum, hp, hq, mul_one]
  unfold repair
  rw [hs, div_self (sub_pos.mpr hf).ne', one_mul, surplus, max_eq_right (sub_nonneg.mpr (already i hi))]
  ring

/-- Repair raises a deficient coordinate exactly to its floor and
moves mass out of, never into, the coordinates already above their floor. -/
theorem positive_change (s : Finset ι) (p q : ι → ℝ) (floor : ℝ)
    (hp : ∑ i ∈ s, p i = 1) (hq : ∑ i ∈ s, q i = 1) (hf : floor < 1) (i : ι) :
    max 0 (repair s p q floor i - q i) = max 0 (floor*p i-q i) := by
  by_cases above : floor*p i ≤ q i
  · have h := Finset.sum_le_sum (s := s) (f := fun j => q j-floor*p j)
      (g := surplus p q floor) (fun j _ => le_max_right 0 (q j-floor*p j))
    rw [Finset.sum_sub_distrib, ← Finset.mul_sum, hp, hq, mul_one] at h
    have hS := positive_surplus s p q floor hp hq hf
    have ratio : (1-floor)/(∑ j ∈ s, surplus p q floor j) ≤ 1 :=
      (div_le_iff₀ hS).mpr (by simpa using h)
    have below : repair s p q floor i ≤ q i := by
      unfold repair surplus
      rw [max_eq_right (sub_nonneg.mpr above)]
      have hr := mul_le_mul_of_nonneg_right ratio (sub_nonneg.mpr above)
      unfold surplus at hr
      linarith
    rw [max_eq_left (sub_nonpos.mpr below), max_eq_left (sub_nonpos.mpr above)]
  · have h : q i-floor*p i ≤ 0 := sub_nonpos.mpr (le_of_not_ge above)
    simp [repair, surplus, max_eq_left h]

theorem minimum_mass_moved (s : Finset ι) (p q r : ι → ℝ) (floor : ℝ)
    (hp : ∑ i ∈ s, p i = 1) (hq : ∑ i ∈ s, q i = 1) (hf : floor < 1)
    (feasible : ∀ i ∈ s, floor*p i ≤ r i) :
    ∑ i ∈ s, max 0 (repair s p q floor i-q i) ≤ ∑ i ∈ s, max 0 (r i-q i) := by
  apply Finset.sum_le_sum
  intro i hi
  rw [positive_change s p q floor hp hq hf i]
  exact max_le_max_left 0 (sub_le_sub_right (feasible i hi) (q i))

/-- For two distributions of equal mass, the positive mass moved is
one half the L1 distance, so the directional minimum is a TV minimum. -/
theorem abs_eq_twice_moved (s : Finset ι) (p q : ι → ℝ)
    (hMass : ∑ i ∈ s, p i = ∑ i ∈ s, q i) :
    ∑ i ∈ s, |p i-q i| = 2 * ∑ i ∈ s, max 0 (p i-q i) := by
  calc
    _ = ∑ i ∈ s, (2 * max 0 (p i-q i) - (p i-q i)) := by
      apply Finset.sum_congr rfl
      intro i _
      by_cases h : 0 ≤ p i-q i
      · rw [abs_of_nonneg h, max_eq_right h]
        ring
      · have h₀ := le_of_not_ge h
        rw [abs_of_nonpos h₀, max_eq_left h₀]
        ring
    _ = _ := by
      rw [Finset.sum_sub_distrib, Finset.sum_sub_distrib, hMass, sub_self, sub_zero, ← Finset.mul_sum]

/-- The floor protects an observed coordinate whether or not it appears
in the cache's emitted subset. -/
theorem repair_log_bound (s : Finset ι) (p q : ι → ℝ) (budget : ℝ)
    (hpMass : ∑ i ∈ s, p i = 1) (hqMass : ∑ i ∈ s, q i = 1)
    (hb : 0 < budget) (i : ι) (hi : 0 < p i) :
    Real.log (p i) - Real.log (repair s p q (Real.exp (-budget)) i) ≤ budget := by
  have hr : Real.exp (-budget) < 1 := Real.exp_lt_one_iff.mpr (neg_neg_of_pos hb)
  have hFloor := repair_floor s p q (Real.exp (-budget)) hpMass hqMass hr i
  have hLog := Real.log_le_log (mul_pos (Real.exp_pos _) hi) hFloor
  rw [Real.log_mul (Real.exp_pos _).ne' hi.ne', Real.log_exp] at hLog
  linarith

end ProbabilityFloor

#print axioms ProbabilityFloor.positive_surplus
#print axioms ProbabilityFloor.repair_mass
#print axioms ProbabilityFloor.repair_floor
#print axioms ProbabilityFloor.repair_identity

#print axioms ProbabilityFloor.positive_change
#print axioms ProbabilityFloor.minimum_mass_moved
#print axioms ProbabilityFloor.abs_eq_twice_moved

#print axioms ProbabilityFloor.repair_log_bound
