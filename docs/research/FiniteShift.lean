import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
The minimum relative entropy required to erase a strictly positive mean gain.
The reference law p has full support. Alternative laws may assign zero mass
to individual cells. All logarithms are natural.
-/
namespace FiniteShift
noncomputable section
open Finset
variable {I : Type*} [Fintype I]

def Law (p : I → ℝ) := (∀ i, 0 ≤ p i) ∧ ∑ i, p i = 1
def Positive (p : I → ℝ) := (∀ i, 0 < p i) ∧ ∑ i, p i = 1
def avg (p g : I → ℝ) := ∑ i, p i * g i
def kl (r p : I → ℝ) := ∑ i, r i * (Real.log (r i) - Real.log (p i))
def partition (p g : I → ℝ) (t : ℝ) := ∑ i, p i * Real.exp (-t * g i)
def tilt (p g : I → ℝ) (t : ℝ) (i : I) := p i * Real.exp (-t * g i) / partition p g t

variable {p r g : I → ℝ} {t : ℝ}

theorem as_law (hp : Positive p) : Law p := ⟨fun i => (hp.1 i).le, hp.2⟩

theorem some_mass (hr : Law r) : ∃ i, 0 < r i := by
  obtain ⟨i, _, h⟩ := exists_ne_zero_of_sum_ne_zero (show ∑ i, r i ≠ 0 by rw [hr.2]; norm_num)
  exact ⟨i, (hr.1 i).lt_of_ne h.symm⟩

theorem positive_cells (hr : Law r) (hg : ∀ i, 0 < g i) : 0 < avg r g := by
  obtain ⟨i, hi⟩ := some_mass hr
  exact sum_pos' (fun j _ => mul_nonneg (hr.1 j) (hg j).le)
    ⟨i, mem_univ _, mul_pos hi (hg i)⟩

theorem lower_average (hr : Law r) {a : ℝ} (h : ∀ i, a ≤ g i) : a ≤ avg r g := by
  calc
    a = ∑ i, r i * a := by rw [← sum_mul, hr.2, one_mul]
    _ ≤ _ := sum_le_sum (fun i _ => mul_le_mul_of_nonneg_left (h i) (hr.1 i))

/-- This form also covers competitors with zero mass on a cell. -/
private lemma scalar_kl {x y : ℝ} (hx : 0 ≤ x) (hy : 0 < y) :
    0 ≤ x*(Real.log x - Real.log y) + (y-x) ∧
    (x*(Real.log x - Real.log y) + (y-x) = 0 ↔ x = y) := by
  rcases hx.eq_or_lt with e|h
  · subst x
    simp [hy.le, hy.ne', hy.ne]
  by_cases he : x = y
  · subst x
    simp
  have k := mul_lt_mul_of_pos_left
    (Real.log_lt_sub_one_of_pos (div_pos hy h)
      (fun eq => he ((div_eq_one_iff_eq h.ne').mp eq).symm)) h
  rw [Real.log_div hy.ne' h.ne', mul_sub x (y/x), mul_div_cancel₀ _ h.ne'] at k
  have strict : 0 < x*(Real.log x - Real.log y) + (y-x) := by linarith
  exact ⟨strict.le, iff_of_false strict.ne' he⟩

theorem kl_properties (hr : Law r) (hp : Positive p) :
    0 ≤ kl r p ∧ (kl r p = 0 ↔ r = p) := by
  let term i := r i * (Real.log (r i) - Real.log (p i)) + (p i - r i)
  have h (i : I) (_ : i ∈ univ) : 0 ≤ term i := (scalar_kl (hr.1 i) (hp.1 i)).1
  have decomp : kl r p = ∑ i, term i := by
    unfold term kl
    rw [sum_add_distrib, sum_sub_distrib, hp.2, hr.2, sub_self, add_zero]
  refine ⟨decomp.symm ▸ sum_nonneg h, ?_⟩
  constructor
  · intro e
    rw [decomp, sum_eq_zero_iff_of_nonneg h] at e
    exact funext fun i => (scalar_kl (hr.1 i) (hp.1 i)).2.mp (e i (mem_univ i))
  · rintro rfl
    simp [kl]

theorem partition_pos (hp : Positive p) (g : I → ℝ) (t : ℝ) :
    0 < partition p g t := by
  obtain ⟨i, _⟩ := some_mass (as_law hp)
  exact sum_pos (fun j _ => mul_pos (hp.1 j) (Real.exp_pos _)) ⟨i, mem_univ i⟩

theorem tilt_positive (hp : Positive p) (g : I → ℝ) (t : ℝ) : Positive (tilt p g t) := by
  have h := partition_pos hp g t
  refine ⟨fun i => div_pos (mul_pos (hp.1 i) (Real.exp_pos _)) h, ?_⟩
  simp only [tilt, div_eq_mul_inv, ← sum_mul]
  exact mul_inv_cancel₀ h.ne'

theorem tilt_log (hp : Positive p) (g : I → ℝ) (t : ℝ) (i : I) :
    Real.log (tilt p g t i) = Real.log (p i) - t * g i - Real.log (partition p g t) := by
  rw [tilt, Real.log_div (mul_pos (hp.1 i) (Real.exp_pos _)).ne' (partition_pos hp g t).ne',
    Real.log_mul (hp.1 i).ne' (Real.exp_pos _).ne', Real.log_exp]
  ring

/-- The competing law may vanish away from its support. -/
theorem kl_split (hp : Positive p) (hr : Law r) (g : I → ℝ) (t : ℝ) :
    kl r p = kl r (tilt p g t) - t * avg r g - Real.log (partition p g t) := by
  have ha : Real.log (partition p g t) = ∑ i, r i * Real.log (partition p g t) := by
    rw [← sum_mul, hr.2, one_mul]
  unfold kl avg
  rw [ha, mul_sum, ← sum_sub_distrib, ← sum_sub_distrib]
  exact sum_congr rfl fun i _ => by rw [tilt_log hp]; ring

theorem tilt_cost (hp : Positive p) (g : I → ℝ) (t : ℝ) :
    kl (tilt p g t) p = -t * avg (tilt p g t) g - Real.log (partition p g t) := by
  have h := tilt_positive hp g t
  rw [kl_split hp (as_law h) g t, (kl_properties (as_law h) h).2.mpr rfl]
  ring

/-- Exact excess divergence above the tilted law. -/
theorem excess (hp : Positive p) (hr : Law r) (g : I → ℝ) (t : ℝ) :
    kl r p - kl (tilt p g t) p =
    kl r (tilt p g t) + t * (avg (tilt p g t) g - avg r g) := by
  rw [kl_split hp hr g t, tilt_cost hp g t]
  ring

theorem halfspace_minimum (hp : Positive p) (hr : Law r) (ht : 0 < t)
    (h : avg r g ≤ avg (tilt p g t) g) :
    kl (tilt p g t) p ≤ kl r p ∧ (kl r p = kl (tilt p g t) p ↔ r = tilt p g t) := by
  have k := kl_properties hr (tilt_positive hp g t)
  have a := mul_nonneg ht.le (sub_nonneg.mpr h)
  have e := excess hp hr g t
  refine ⟨by linarith [k.1], ?_⟩
  constructor
  · intro eq
    exact k.2.mp (by linarith [k.1])
  · rintro rfl
    rfl

/-- The boundary law is the unique worst mean at its own KL radius. -/
theorem ball_minimum (hp : Positive p) (hr : Law r) (ht : 0 < t)
    (bound : kl r p ≤ kl (tilt p g t) p) :
    avg (tilt p g t) g ≤ avg r g ∧
    (avg r g = avg (tilt p g t) g ↔ r = tilt p g t) := by
  by_cases e : avg r g ≤ avg (tilt p g t) g
  · have eq := (halfspace_minimum hp hr ht e).2.mp
      (le_antisymm bound (halfspace_minimum hp hr ht e).1)
    subst r
    simp
  · exact ⟨(lt_of_not_ge e).le, iff_of_false (fun he => e he.le)
      (fun hr' => e (by rw [hr']))⟩

theorem zero_threshold (hp : Positive p) (hr : Law r) (ht : 0 < t)
    (hz : avg (tilt p g t) g = 0) (h : avg r g ≤ 0) :
    -Real.log (partition p g t) = kl (tilt p g t) p ∧
    kl (tilt p g t) p ≤ kl r p ∧
    (kl r p = kl (tilt p g t) p ↔ r = tilt p g t) := by
  refine ⟨?_, halfspace_minimum hp hr ht (by rw [hz]; exact h)⟩
  rw [tilt_cost hp g t, hz]
  ring

/-- Every real trial parameter gives a dual lower bound, even away
from an exact zero. A feasible trial law gives a primal upper bound. -/
theorem reversal_bracket (hp : Positive p) (ht : 0 < t)
    (hz : avg (tilt p g t) g = 0)
    (s : ℝ) (hr : Law r) (h : avg r g ≤ 0) :
    -Real.log (partition p g s) ≤ kl (tilt p g t) p ∧
    kl (tilt p g t) p ≤ kl r p := by
  refine ⟨?_, (zero_threshold hp hr ht hz h).2.1⟩
  have q := as_law (tilt_positive hp g t)
  have e := kl_split hp q g s
  have nonneg := (kl_properties q (tilt_positive hp g s)).1
  rw [hz, mul_zero] at e
  linarith

theorem below_threshold (hp : Positive p) (hr : Law r) (ht : 0 < t)
    (hz : avg (tilt p g t) g = 0) (h : kl r p < kl (tilt p g t) p) :
    0 < avg r g :=
  lt_of_not_ge fun e => h.not_ge (zero_threshold hp hr ht hz e).2.1

def numerator (p g : I → ℝ) (t : ℝ) : ℝ :=
  ∑ i, (p i * g i) * Real.exp (-t * g i)

theorem numerator_eq (p g : I → ℝ) (t : ℝ) :
    avg (tilt p g t) g = numerator p g t / partition p g t := by
  simp only [tilt, avg, numerator, div_eq_mul_inv, sum_mul]
  exact sum_congr rfl fun i _ => by ring

theorem numerator_zero (p g : I → ℝ) : numerator p g 0 = avg p g := by
  simp [numerator,avg]

theorem numerator_continuous (p g : I → ℝ) : Continuous (numerator p g) := by
  unfold numerator
  exact continuous_finset_sum univ fun i _ =>
    continuous_const.mul (Real.continuous_exp.comp
      (continuous_id.neg.mul continuous_const))

private lemma term_decreases {x y u v : ℝ} (hx : 0 < x) (h : u < v) (hy : y ≠ 0) :
    x*y*Real.exp (-v*y) < x*y*Real.exp (-u*y) := by
  rcases hy.lt_or_gt with hneg|hpos
  · exact mul_lt_mul_of_neg_left
      (Real.exp_lt_exp.mpr (mul_lt_mul_of_neg_right (neg_lt_neg h) hneg))
      (mul_neg_of_pos_of_neg hx hneg)
  · exact mul_lt_mul_of_pos_left
      (Real.exp_lt_exp.mpr (mul_lt_mul_of_pos_right (neg_lt_neg h) hpos)) (mul_pos hx hpos)

private lemma term_nonincrease {x y u v : ℝ} (hx : 0 < x) (h : u < v) :
    x*y*Real.exp (-v*y) ≤ x*y*Real.exp (-u*y) := by
  by_cases hy : y = 0
  · simp [hy]
  · exact (term_decreases hx h hy).le

theorem numerator_decreases (hp : Positive p) (j : I) (hj : g j < 0) :
    StrictAnti (numerator p g) := by
  intro u v huv
  exact sum_lt_sum (fun i _ => term_nonincrease (hp.1 i) huv)
    ⟨j, mem_univ j, term_decreases (hp.1 j) huv hj.ne⟩

/-- Any one cell with negative gain gives a finite search bound. -/
theorem numerator_upper (hp : Positive p) (ht : 0 < t) (j : I) (hj : g j < 0) :
    numerator p g t ≤ avg p g - t * (p j * g j ^ 2) := by
  let diff i := p i * g i * Real.exp (-0 * g i) - p i * g i * Real.exp (-t * g i)
  have nn (i : I) (_ : i ∈ univ) : 0 ≤ diff i :=
    sub_nonneg.mpr (term_nonincrease (hp.1 i) ht)
  have le : diff j ≤ ∑ i, diff i := single_le_sum nn (mem_univ j)
  have id : ∑ i, diff i = avg p g - numerator p g t := by
    unfold diff
    rw [sum_sub_distrib, ← numerator_zero]
    rfl
  have one := mul_le_mul_of_nonpos_left (Real.add_one_le_exp (-t * g j))
    (mul_neg_of_pos_of_neg (hp.1 j) hj).le
  rw [id] at le
  simp only [diff, neg_zero, zero_mul, Real.exp_zero, mul_one] at le
  linarith

/-- Under positive original mean and a negative cell, the zero-mean tilt exists
and has a unique finite positive parameter. -/
theorem unique_zero (hp : Positive p) (pos : 0 < avg p g) (j : I) (hj : g j < 0) :
    ∃! t : ℝ, 0 < t ∧ avg (tilt p g t) g = 0 := by
  let a := p j * g j ^ 2
  have ha : 0 < a := mul_pos (hp.1 j) (sq_pos_of_ne_zero hj.ne)
  let b := avg p g / a
  have hb : 0 < b := div_pos pos ha
  have low : numerator p g b ≤ 0 := by
    have k := numerator_upper hp hb j hj
    have e : b * (p j * g j ^ 2) = avg p g := div_mul_cancel₀ _ ha.ne'
    rwa [e, sub_self] at k
  have high : 0 < numerator p g 0 := by rwa [numerator_zero]
  obtain ⟨t, bounds, ht⟩ := intermediate_value_Icc' hb.le
    (numerator_continuous p g).continuousOn (show (0:ℝ) ∈ Set.Icc _ _ from ⟨low,high.le⟩)
  refine ⟨t, ⟨?_, ?_⟩, ?_⟩
  · exact lt_of_le_of_ne bounds.1 (fun e => by subst t; exact high.ne' ht)
  · rw [numerator_eq, ht, zero_div]
  · rintro s ⟨_,hs⟩
    rw [numerator_eq] at hs
    exact (numerator_decreases hp j hj).injective
      (((div_eq_zero_iff).mp hs).resolve_right (partition_pos hp g s).ne' |>.trans ht.symm)

theorem threshold_positive (hp : Positive p) (pos : 0 < avg p g)
    (hz : avg (tilt p g t) g = 0) :
    0 < kl (tilt p g t) p := by
  have h := kl_properties (as_law (tilt_positive hp g t)) hp
  refine lt_of_le_of_ne h.1 ?_
  intro zero
  rw [h.2.mp zero.symm] at hz
  exact pos.ne' hz

theorem threshold_signs (hp : Positive p) (j : I) (hj : g j < 0)
    (hz : avg (tilt p g t) g = 0) (s : ℝ) :
    (s < t → 0 < avg (tilt p g s) g) ∧ (t < s → avg (tilt p g s) g < 0) := by
  rw [numerator_eq] at hz
  have z := (div_eq_zero_iff.mp hz).resolve_right (partition_pos hp g t).ne'
  have k := numerator_decreases hp j hj
  rw [numerator_eq]
  constructor
  · intro h
    exact div_pos (z ▸ k h) (partition_pos hp g s)
  · intro h
    exact div_neg_of_neg_of_pos (z ▸ k h) (partition_pos hp g s)

theorem continuous_cost (hp : Positive p) (g : I → ℝ) :
    Continuous (fun t => kl (tilt p g t) p) := by
  have hZ : Continuous (partition p g) := by
    unfold partition
    exact continuous_finset_sum univ fun i _ =>
      continuous_const.mul (Real.continuous_exp.comp (continuous_id.neg.mul continuous_const))
  have hn := numerator_continuous p g
  have nz := fun s => (partition_pos hp g s).ne'
  simp only [tilt_cost hp, numerator_eq]
  exact (continuous_id.neg.mul (hn.div hZ nz)).sub (hZ.log nz)

/-- Every larger radius allows strict reversal with a full-support law. -/
theorem above_threshold (hp : Positive p) (j : I) (hj : g j < 0)
    (hz : avg (tilt p g t) g = 0) {b : ℝ} (h : kl (tilt p g t) p < b) :
    ∃ r : I → ℝ, Positive r ∧ kl r p < b ∧ avg r g < 0 := by
  have near : ∀ᶠ s in nhds t, kl (tilt p g s) p < b :=
    (continuous_cost hp g).continuousAt.eventually (gt_mem_nhds h)
  have inside : ∀ᶠ s in nhdsWithin t (Set.Ioi t), kl (tilt p g s) p < b :=
    near.filter_mono nhdsWithin_le_nhds
  obtain ⟨s, low, above⟩ := (inside.and self_mem_nhdsWithin).exists
  exact ⟨tilt p g s, tilt_positive hp g s, low, (threshold_signs hp j hj hz s).2 above⟩

end
end FiniteShift

#print axioms FiniteShift.as_law
#print axioms FiniteShift.some_mass
#print axioms FiniteShift.positive_cells
#print axioms FiniteShift.lower_average
#print axioms FiniteShift.kl_properties
#print axioms FiniteShift.partition_pos
#print axioms FiniteShift.tilt_positive
#print axioms FiniteShift.tilt_log
#print axioms FiniteShift.kl_split
#print axioms FiniteShift.tilt_cost
#print axioms FiniteShift.excess
#print axioms FiniteShift.halfspace_minimum
#print axioms FiniteShift.ball_minimum
#print axioms FiniteShift.zero_threshold
#print axioms FiniteShift.reversal_bracket
#print axioms FiniteShift.below_threshold
#print axioms FiniteShift.numerator_eq
#print axioms FiniteShift.numerator_zero
#print axioms FiniteShift.numerator_continuous
#print axioms FiniteShift.numerator_decreases
#print axioms FiniteShift.numerator_upper
#print axioms FiniteShift.unique_zero
#print axioms FiniteShift.threshold_positive
#print axioms FiniteShift.threshold_signs
#print axioms FiniteShift.continuous_cost
#print axioms FiniteShift.above_threshold
