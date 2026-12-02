import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity

/-! Exact finite-block calculus for a clamped global Euclidean normalization. -/

namespace KAM.BlockNormalizationVJP

open Filter
open scoped BigOperators Topology

noncomputable section

variable {I J : Type*} [Fintype I] [Fintype J]

def dot (x y : I → ℝ) : ℝ := ∑ i, x i * y i

def sqNorm (x : I → ℝ) : ℝ := ∑ i, (x i)^2

theorem sqNorm_nonnegative (x : I → ℝ) : 0 ≤ sqNorm x := by
  exact Finset.sum_nonneg fun _ _ => sq_nonneg _

theorem moved_square_expansion (p u : I → ℝ) (t : ℝ) :
    sqNorm (fun i => p i + t * u i) = sqNorm p + 2 * dot p u * t + t^2 * sqNorm u := by
  have coordinate (i : I) :
      (p i + t * u i)^2 = (p i)^2 + (2 * t) * (p i * u i) + t^2 * (u i)^2 := by
    ring
  simp only [sqNorm, dot, coordinate, Finset.sum_add_distrib, ← Finset.mul_sum]
  ring

/-- A real constant represents the squared norm of the frozen block. -/
def energy (fixed : ℝ) (p u : I → ℝ) (t : ℝ) : ℝ :=
  fixed + sqNorm p + 2 * dot p u * t + t^2 * sqNorm u

def radius (fixed : ℝ) (p u : I → ℝ) (t : ℝ) : ℝ := Real.sqrt (energy fixed p u t)

def clampedProbe (numerator floor fixed : ℝ) (p u : I → ℝ) (t : ℝ) : ℝ :=
  numerator / max (radius fixed p u t) floor

def unclampedProbe (numerator fixed : ℝ) (p u : I → ℝ) (t : ℝ) : ℝ :=
  numerator / radius fixed p u t

theorem radius_is_moved_euclidean (f : J → ℝ) (p u : I → ℝ) (t : ℝ) :
    radius (sqNorm f) p u t = Real.sqrt (sqNorm f + sqNorm (fun i => p i + t * u i)) := by
  unfold radius
  rw [moved_square_expansion]
  congr 1
  unfold energy
  ring

theorem energy_derivative_zero (fixed : ℝ) (p u : I → ℝ) :
    HasDerivAt (energy fixed p u) (2 * dot p u) 0 := by
  have ident := hasDerivAt_id (0 : ℝ)
  have linear : HasDerivAt (fun t : ℝ => (2 * dot p u) * t) (2 * dot p u) 0 := by
    simpa using ident.const_mul (2 * dot p u)
  have quadratic : HasDerivAt (fun t : ℝ => t^2 * sqNorm u) 0 0 := by
    simpa using (ident.pow 2).mul_const (sqNorm u)
  have withConstant := (hasDerivAt_const (0 : ℝ) (fixed + sqNorm p)).add linear
  simpa [energy] using withConstant.add quadratic

theorem continuous_radius (fixed : ℝ) (p u : I → ℝ) :
    Continuous (radius fixed p u) := by
  unfold radius energy
  fun_prop

theorem radius_derivative_zero (fixed : ℝ) (p u : I → ℝ)
    (positive : 0 < radius fixed p u 0) :
    HasDerivAt (radius fixed p u) (dot p u / radius fixed p u 0) 0 := by
  have energyNonzero : energy fixed p u 0 ≠ 0 :=
    ne_of_gt (Real.sqrt_pos.mp positive)
  have h := (energy_derivative_zero fixed p u).sqrt energyNonzero
  change HasDerivAt (radius fixed p u) ((2 * dot p u) / (2 * radius fixed p u 0)) 0 at h
  have denom : radius fixed p u 0 ≠ 0 := ne_of_gt positive
  convert h using 1
  field_simp

theorem unclamped_probe_derivative (numerator fixed : ℝ) (p u : I → ℝ)
    (positive : 0 < radius fixed p u 0) :
    HasDerivAt (unclampedProbe numerator fixed p u)
      (-(numerator * dot p u) / (radius fixed p u 0)^3) 0 := by
  have denom : radius fixed p u 0 ≠ 0 := ne_of_gt positive
  have h := ((radius_derivative_zero fixed p u positive).inv denom).const_mul numerator
  change HasDerivAt (fun t => numerator * (radius fixed p u t)⁻¹)
    (numerator * (-(dot p u / radius fixed p u 0) / (radius fixed p u 0)^2)) 0 at h
  unfold unclampedProbe
  simp only [div_eq_mul_inv] at h ⊢
  convert h using 1
  ring

/-- Above the clamp, variation in the other block differentiates through
the common denominator. Numerator and frozen-block energy stay fixed. -/
theorem clamped_probe_above (numerator floor fixed : ℝ) (p u : I → ℝ)
    (floorNonnegative : 0 ≤ floor) (above : floor < radius fixed p u 0) :
    HasDerivAt (clampedProbe numerator floor fixed p u)
      (-(numerator * dot p u) / (radius fixed p u 0)^3) 0 := by
  apply (unclamped_probe_derivative numerator fixed p u (floorNonnegative.trans_lt above)).congr_of_eventuallyEq
  have near := (continuousAt_const : ContinuousAt (fun _ : ℝ => floor) 0).eventually_lt
    (continuous_radius fixed p u).continuousAt above
  filter_upwards [near] with t ht
  simp [clampedProbe, unclampedProbe, max_eq_left ht.le]

/-- Strictly below the clamp the denominator is locally constant. -/
theorem clamped_probe_below (numerator floor fixed : ℝ) (p u : I → ℝ)
    (below : radius fixed p u 0 < floor) :
    HasDerivAt (clampedProbe numerator floor fixed p u) 0 0 := by
  apply (hasDerivAt_const (0 : ℝ) (numerator / floor)).congr_of_eventuallyEq
  have near := (continuous_radius fixed p u).continuousAt.eventually_lt
    (continuousAt_const : ContinuousAt (fun _ : ℝ => floor) 0) below
  filter_upwards [near] with t ht
  simp [clampedProbe, max_eq_right ht.le]

/-- At positive clamp equality the tangential case is differentiable and
zero. The general equality case can have unequal one-sided derivatives. -/
theorem clamped_probe_boundary_tangent (numerator floor fixed : ℝ) (p u : I → ℝ)
    (floorPositive : 0 < floor) (equalFloor : radius fixed p u 0 = floor)
    (tangent : dot p u = 0) :
    HasDerivAt (clampedProbe numerator floor fixed p u) 0 0 := by
  have positive : 0 < radius fixed p u 0 := equalFloor ▸ floorPositive
  have regular := unclamped_probe_derivative numerator fixed p u positive
  rw [tangent, mul_zero, neg_zero, zero_div] at regular
  apply regular.congr_of_eventuallyEq
  apply Filter.Eventually.of_forall
  intro t
  have high : floor ≤ radius fixed p u t := by
    rw [← equalFloor]
    apply Real.sqrt_le_sqrt
    simp [energy, tangent, mul_nonneg (sq_nonneg t) (sqNorm_nonnegative u)]
  simp [clampedProbe, unclampedProbe, max_eq_left high]

/-- Exact one-sided derivatives when the positive clamp equals the radius.
The nonsmooth boundary of the real objective need not choose the derivative
of any particular automatic differentiation implementation. -/
theorem clamped_probe_boundary_sides (numerator floor fixed : ℝ) (p u : I → ℝ)
    (floorPositive : 0 < floor) (equalFloor : radius fixed p u 0 = floor) :
    HasDerivWithinAt (clampedProbe numerator floor fixed p u)
      (-(numerator * max (dot p u) 0) / floor^3) (Set.Ici 0) 0 ∧
    HasDerivWithinAt (clampedProbe numerator floor fixed p u)
      (-(numerator * min (dot p u) 0) / floor^3) (Set.Iic 0) 0 := by
  let linear := fun t : ℝ => 2 * dot p u + t * sqNorm u
  have changeEnergy (t : ℝ) : energy fixed p u t = energy fixed p u 0 + t * linear t := by
    simp [energy, linear]
    ring
  have continuously : Continuous linear := by unfold linear; fun_prop
  have atZero : linear 0 = 2 * dot p u := by simp [linear]
  have tRight : ∀ᶠ t in 𝓝[Set.Ici (0 : ℝ)] 0, 0 ≤ t := self_mem_nhdsWithin
  have tLeft : ∀ᶠ t in 𝓝[Set.Iic (0 : ℝ)] 0, t ≤ 0 := self_mem_nhdsWithin
  have rising {t : ℝ} (d : 0 ≤ t * linear t) : floor ≤ radius fixed p u t := by
    rw [← equalFloor]
    apply Real.sqrt_le_sqrt
    exact (le_add_of_nonneg_right d).trans_eq (changeEnergy t).symm
  have falling {t : ℝ} (d : t * linear t ≤ 0) : radius fixed p u t ≤ floor := by
    rw [← equalFloor]
    apply Real.sqrt_le_sqrt
    rw [changeEnergy t]
    linarith
  have regular (domain : Set ℝ)
      (locally : ∀ᶠ t in 𝓝[domain] (0 : ℝ), floor ≤ radius fixed p u t) :
      HasDerivWithinAt (clampedProbe numerator floor fixed p u)
        (-(numerator * dot p u) / floor^3) domain 0 := by
    have h := unclamped_probe_derivative numerator fixed p u (equalFloor ▸ floorPositive)
    rw [equalFloor] at h
    apply h.hasDerivWithinAt.congr_of_eventuallyEq
    · filter_upwards [locally] with t ht
      simp [clampedProbe, unclampedProbe, max_eq_left ht]
    · simp [clampedProbe, unclampedProbe, equalFloor]
  have flat (domain : Set ℝ)
      (locally : ∀ᶠ t in 𝓝[domain] (0 : ℝ), radius fixed p u t ≤ floor) :
      HasDerivWithinAt (clampedProbe numerator floor fixed p u) 0 domain 0 := by
    apply (hasDerivAt_const (0 : ℝ) (numerator / floor)).hasDerivWithinAt.congr_of_eventuallyEq
    · filter_upwards [locally] with t ht
      simp [clampedProbe, max_eq_right ht]
    · simp [clampedProbe, equalFloor]
  rcases lt_trichotomy (dot p u) 0 with negative | tangent | positive
  · have hAt : linear 0 < 0 := by rw [atZero]; linarith
    have negNear : ∀ᶠ t in 𝓝 (0 : ℝ), linear t < 0 :=
      (continuously.continuousAt : ContinuousAt linear 0).eventually_lt
        (continuousAt_const : ContinuousAt (fun _ : ℝ => (0 : ℝ)) 0) hAt
    rw [max_eq_right negative.le, min_eq_left negative.le, mul_zero, neg_zero, zero_div]
    constructor
    · apply flat
      filter_upwards [tRight, negNear.filter_mono nhdsWithin_le_nhds] with t ht hx
      exact falling (mul_nonpos_of_nonneg_of_nonpos ht hx.le)
    · apply regular
      filter_upwards [tLeft, negNear.filter_mono nhdsWithin_le_nhds] with t ht hx
      exact rising (mul_nonneg_of_nonpos_of_nonpos ht hx.le)
  · rw [tangent, min_self, max_self, mul_zero, neg_zero, zero_div]
    have h := clamped_probe_boundary_tangent numerator floor fixed p u floorPositive equalFloor tangent
    exact ⟨h.hasDerivWithinAt, h.hasDerivWithinAt⟩
  · have hAt : 0 < linear 0 := by rw [atZero]; linarith
    have posNear : ∀ᶠ t in 𝓝 (0 : ℝ), 0 < linear t :=
      (continuousAt_const : ContinuousAt (fun _ : ℝ => (0 : ℝ)) 0).eventually_lt
        (continuously.continuousAt : ContinuousAt linear 0) hAt
    rw [max_eq_left positive.le, min_eq_right positive.le, mul_zero, neg_zero, zero_div]
    constructor
    · apply regular
      filter_upwards [tRight, posNear.filter_mono nhdsWithin_le_nhds] with t ht hx
      exact rising (mul_nonneg ht hx.le)
    · apply flat
      filter_upwards [tLeft, posNear.filter_mono nhdsWithin_le_nhds] with t ht hx
      exact falling (mul_nonpos_of_nonpos_of_nonneg ht hx.le)

theorem clamped_probe_boundary_not_differentiable (numerator floor fixed : ℝ) (p u : I → ℝ)
    (floorPositive : 0 < floor) (equalFloor : radius fixed p u 0 = floor)
    (nonzero : numerator * dot p u ≠ 0) :
    ¬ DifferentiableAt ℝ (clampedProbe numerator floor fixed p u) 0 := by
  intro h
  obtain ⟨right, left⟩ := clamped_probe_boundary_sides numerator floor fixed p u floorPositive equalFloor
  have hR := right.derivWithin (uniqueDiffWithinAt_Ici 0)
  have hL := left.derivWithin (uniqueDiffWithinAt_Iic 0)
  have actualR := h.hasDerivAt.hasDerivWithinAt.derivWithin (uniqueDiffWithinAt_Ici 0)
  have actualL := h.hasDerivAt.hasDerivWithinAt.derivWithin (uniqueDiffWithinAt_Iic 0)
  have agree := (hR.symm.trans actualR).trans (actualL.symm.trans hL)
  have d : dot p u ≠ 0 := fun zero => nonzero (by rw [zero, mul_zero])
  have denom : floor^3 ≠ 0 := pow_ne_zero _ (ne_of_gt floorPositive)
  rcases lt_or_gt_of_ne d with neg | pos
  · rw [max_eq_right neg.le, min_eq_left neg.le, mul_zero, neg_zero, zero_div] at agree
    exact nonzero (neg_eq_zero.mp ((div_eq_zero_iff.mp agree.symm).resolve_right denom))
  · rw [max_eq_left pos.le, min_eq_right pos.le, mul_zero, neg_zero, zero_div] at agree
    exact nonzero (neg_eq_zero.mp ((div_eq_zero_iff.mp agree).resolve_right denom))

/-- The normalized cotangent objective is exactly a fixed numerator when
only the other block moves. -/
theorem cotangent_is_shared_denominator (floor : ℝ) (f v : J → ℝ) (p u : I → ℝ) (t : ℝ) :
    dot v (fun j => f j / max (radius (sqNorm f) p u t) floor) =
      clampedProbe (dot v f) floor (sqNorm f) p u t := by
  unfold dot clampedProbe
  simp only [div_eq_mul_inv, ← mul_assoc, ← Finset.sum_mul]

/-- A coordinate of the frozen first block, moving only the second block. -/
theorem normalized_component_cross_derivative (floor : ℝ) (f : J → ℝ) (p u : I → ℝ)
    (j : J) (floorNonnegative : 0 ≤ floor) (above : floor < radius (sqNorm f) p u 0) :
    HasDerivAt (fun t => f j / max (Real.sqrt (sqNorm f + sqNorm (fun i => p i + t * u i))) floor)
      (-(f j * dot p u) / (radius (sqNorm f) p u 0)^3) 0 := by
  have h := clamped_probe_above (f j) floor (sqNorm f) p u floorNonnegative above
  change HasDerivAt (fun t => f j / max (radius (sqNorm f) p u t) floor)
    (-(f j * dot p u) / (radius (sqNorm f) p u 0)^3) 0 at h
  simpa only [radius_is_moved_euclidean] using h

/-- The raw second-block VJP contributed by a first-block cotangent. -/
def crossVJP (numerator r : ℝ) (p : I → ℝ) (i : I) : ℝ :=
  -(numerator * p i) / r^3

theorem cross_vjp_contracts_to_directional (numerator r : ℝ) (p u : I → ℝ) :
    dot (crossVJP numerator r p) u = -(numerator * dot p u) / r^3 := by
  have coordinate (i : I) : (-(numerator * p i) / r^3) * u i =
      ((-numerator) / r^3) * (p i * u i) := by
    ring
  simp only [dot, crossVJP, coordinate, ← Finset.mul_sum]
  ring

/-- For every raw motion, the exact derivative contracts with the off-block
VJP. This is the first-block cotangent, not the full shared-parameter update. -/
theorem normalized_cotangent_cross_vjp (floor : ℝ) (f v : J → ℝ) (p u : I → ℝ)
    (floorNonnegative : 0 ≤ floor) (above : floor < radius (sqNorm f) p u 0) :
    HasDerivAt (clampedProbe (dot v f) floor (sqNorm f) p u)
      (dot (crossVJP (dot v f) (radius (sqNorm f) p u 0) p) u) 0 := by
  rw [cross_vjp_contracts_to_directional]
  exact clamped_probe_above (dot v f) floor (sqNorm f) p u floorNonnegative above

/-- A real flat branch yields a zero cross-block derivative for all
first-block cotangents and all second-block directions. -/
theorem normalized_cotangent_below_zero (floor : ℝ) (f v : J → ℝ) (p u : I → ℝ)
    (below : radius (sqNorm f) p u 0 < floor) :
    HasDerivAt (clampedProbe (dot v f) floor (sqNorm f) p u) 0 0 :=
  clamped_probe_below (dot v f) floor (sqNorm f) p u below

def stock (own cross : I → ℝ) (i : I) : ℝ := own i + cross i
def dropCross (native cross : I → ℝ) (i : I) : ℝ := native i - cross i
def addCross (native cross : I → ℝ) (i : I) : ℝ := native i + cross i

omit [Fintype I] in
theorem drop_yields_diagonal (own cross : I → ℝ) (i : I) :
    dropCross (stock own cross) cross i = own i := by
  unfold dropCross stock
  ring

omit [Fintype I] in
theorem add_yields_double_cross (own cross : I → ℝ) (i : I) :
    addCross (stock own cross) cross i = own i + 2 * cross i := by
  unfold addCross stock
  ring

omit [Fintype I] in
theorem symmetric_edit_midpoint (native cross : I → ℝ) (i : I) :
    (dropCross native cross i + addCross native cross i) / 2 = native i := by
  unfold dropCross addCross
  ring

/-- Holding the anchor, original value and proposed VJP fixed models the
detached pieces. This statement is along a raw-parameter line in exact reals. -/
def anchoredSurrogate (oldValue : ℝ) (base desired direction : I → ℝ) (t : ℝ) : ℝ :=
  oldValue + dot desired (fun i => (base i + t * direction i) - base i)

theorem anchored_forward_preserved (oldValue : ℝ) (base desired direction : I → ℝ) :
    anchoredSurrogate oldValue base desired direction 0 = oldValue := by
  simp [anchoredSurrogate, dot]

theorem anchored_line_exact (oldValue : ℝ) (base desired direction : I → ℝ) (t : ℝ) :
    anchoredSurrogate oldValue base desired direction t = oldValue + t * dot desired direction := by
  have rearrange (i : I) :
      desired i * (base i + t * direction i - base i) = t * (desired i * direction i) := by
    ring
  simp only [anchoredSurrogate, dot, rearrange, ← Finset.mul_sum]

theorem anchored_surrogate_derivative (oldValue : ℝ) (base desired direction : I → ℝ) :
    HasDerivAt (anchoredSurrogate oldValue base desired direction) (dot desired direction) 0 := by
  have h : HasDerivAt (fun t => oldValue + t * dot desired direction) (dot desired direction) 0 := by
    have raw := (hasDerivAt_const (0 : ℝ) oldValue).add ((hasDerivAt_id (0 : ℝ)).mul_const (dot desired direction))
    change HasDerivAt (fun t : ℝ => oldValue + t * dot desired direction)
      (0 + 1 * dot desired direction) 0 at raw
    simpa only [zero_add, one_mul] using raw
  exact h.congr_of_eventuallyEq (Filter.Eventually.of_forall (anchored_line_exact oldValue base desired direction))

end

end KAM.BlockNormalizationVJP
