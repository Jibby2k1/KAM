import CenteredRange
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Analysis.Calculus.Deriv.Pow

namespace KAM.BoundedFixedKeyWrite

open KAM.RadialRefitTangent KAM.FixedKeyWrite
open scoped RealInnerProductSpace

variable {ι U : Type*} [Fintype ι] [Nonempty ι]
variable [NormedAddCommGroup U] [NormedSpace ℝ U]

/-- One-sided Taylor bound on a single unit-speed parameter interval. -/
theorem segment_taylor_upper (f d h : ℝ → ℝ) (L : ℝ)
    (hf : ∀ t ∈ Set.Icc (0:ℝ) 1, HasDerivAt f (d t) t)
    (hd : ∀ t ∈ Set.Icc (0:ℝ) 1, HasDerivAt d (h t) t)
    (upper : ∀ t ∈ Set.Icc (0:ℝ) 1, h t ≤ L) :
    f 1-f 0 ≤ d 0+L/2 := by
  let slope := fun t => L*t-d t
  have dSlope (t : ℝ) (ht : t ∈ Set.Icc (0:ℝ) 1) :
      HasDerivAt slope (L-h t) t := by
    simpa only [slope,mul_one] using
      (HasDerivAt.const_mul L (hasDerivAt_id t)).fun_sub (hd t ht)
  have slopeMono : MonotoneOn slope (Set.Icc (0:ℝ) 1) := by
    apply monotoneOn_of_hasDerivWithinAt_nonneg (convex_Icc (0:ℝ) 1) (f' := fun t => L-h t)
    · exact fun t ht => (dSlope t ht).continuousAt.continuousWithinAt
    · intro t ht
      exact (dSlope t (interior_subset ht)).hasDerivWithinAt
    · intro t ht
      exact sub_nonneg.mpr (upper t (interior_subset ht))
  have zeroMem : (0:ℝ) ∈ Set.Icc (0:ℝ) 1 := ⟨le_rfl,zero_le_one⟩
  let gap := fun t => L*(t^2/2)+t*d 0-f t
  have dGap (t : ℝ) (ht : t ∈ Set.Icc (0:ℝ) 1) : HasDerivAt gap (L*t+d 0-d t) t := by
    have quad := HasDerivAt.const_mul L (((hasDerivAt_id t).pow 2).div_const 2)
    have lin := (hasDerivAt_id t).mul_const (d 0)
    convert (quad.fun_add lin).fun_sub (hf t ht) using 1
    simp only [id_eq,Nat.cast_ofNat,Nat.reduceSub,pow_one,one_mul]
    ring
  have gapMono : MonotoneOn gap (Set.Icc (0:ℝ) 1) := by
    apply monotoneOn_of_hasDerivWithinAt_nonneg (convex_Icc (0:ℝ) 1)
      (f' := fun t => L*t+d 0-d t)
    · exact fun t ht => (dGap t ht).continuousAt.continuousWithinAt
    · intro t ht
      exact (dGap t (interior_subset ht)).hasDerivWithinAt
    · intro t ht
      have closed : t ∈ Set.Icc (0:ℝ) 1 := interior_subset ht
      have hmono := slopeMono zeroMem closed closed.1
      dsimp only [slope] at hmono
      linarith only [hmono]
  have oneMem : (1:ℝ) ∈ Set.Icc (0:ℝ) 1 := ⟨zero_le_one,le_rfl⟩
  have hmono := gapMono zeroMem oneMem zero_le_one
  dsimp only [gap] at hmono
  norm_num at hmono
  linarith only [hmono]

private theorem softmax_segment_first (base : ι → ℝ) (key : ι → U →L[ℝ] ℝ)
    (value : ι → ℝ) (positive : ∀ i, 0 < base i) (q u : U) (t : ℝ) :
    HasDerivAt (fun s : ℝ => fixedKeyWrite base key value (q+s • u))
      (jacobian (probability base key (q+t • u)) key value u) t := by
  have line : HasDerivAt (fun s : ℝ => q+s • u) u t := by
    simpa only [one_smul] using ((hasDerivAt_id t).smul_const u).const_add q
  exact (fixed_key_write_has_fderiv base key value positive (q+t • u)).comp_hasDerivAt t line

private theorem softmax_segment_second (base : ι → ℝ) (key : ι → U →L[ℝ] ℝ)
    (value : ι → ℝ) (positive : ∀ i, 0 < base i) (q u : U) (t : ℝ) :
    HasDerivAt (fun s : ℝ => jacobian (probability base key (q+s • u)) key value u)
      (thirdWrite (probability base key (q+t • u)) (fun i => key i u) (fun i => key i u) value) t := by
  have second := fixed_key_covariance_direction_has_derivative base key value positive (q+t • u) u u
  have translate : HasDerivAt (fun s : ℝ => s-t) 1 t := (hasDerivAt_id t).sub_const t
  have eq (s : ℝ) : (q+t • u)+(s-t) • u = q+s • u := by
    rw [add_assoc,← add_smul,show t+(s-t) = s by ring]
  have composed := second.comp_of_eq t translate (sub_self t).symm
  change HasDerivAt (fun s : ℝ => jacobian (probability base key ((q+t • u)+(s-t) • u))
    key value u) (_*1) t at composed
  simpa only [eq,mul_one] using composed

/-- A measured upper bound on the score variance can replace a diameter along this segment. -/
theorem softmax_segment_variance_upper (base : ι → ℝ) (key : ι → U →L[ℝ] ℝ)
    (value : ι → ℝ) (positive : ∀ i, 0 < base i) (q u : U) (D B : ℝ)
    (Dnonneg : 0 ≤ D) (rangeV : ∀ i j, |value i-value j| ≤ D)
    (variance : ∀ t ∈ Set.Icc (0:ℝ) 1,
      scoreVariance (probability base key (q+t • u)) (fun i => key i u) ≤ B) :
    fixedKeyWrite base key value (q+u)-fixedKeyWrite base key value q ≤
      jacobian (probability base key q) key value u+D*B/2 := by
  let f := fun t : ℝ => fixedKeyWrite base key value (q+t • u)
  let d := fun t : ℝ => jacobian (probability base key (q+t • u)) key value u
  let h := fun t : ℝ => thirdWrite (probability base key (q+t • u)) (fun i => key i u)
    (fun i => key i u) value
  have bound (t : ℝ) (ht : t ∈ Set.Icc (0:ℝ) 1) : h t ≤ D*B := by
    have hp := probability_normalized_positive base key positive (q+t • u)
    exact (le_abs_self (h t)).trans
      ((scalar_diagonal_hessian_bound _ _ _ D (fun i => (hp.1 i).le) hp.2 rangeV).trans
        (mul_le_mul_of_nonneg_left (variance t ht) Dnonneg))
  have estimate := segment_taylor_upper f d h (D*B)
    (fun t _ => softmax_segment_first base key value positive q u t)
    (fun t _ => softmax_segment_second base key value positive q u t) bound
  simpa only [f,d,one_smul,zero_smul,add_zero] using estimate

/-- Interval width gives a fixed Taylor remainder through variance rather than maximal centered deviation. -/
theorem softmax_segment_range_upper (base : ι → ℝ) (key : ι → U →L[ℝ] ℝ)
    (value : ι → ℝ) (positive : ∀ i, 0 < base i) (q u : U) (D lo hi : ℝ)
    (Dnonneg : 0 ≤ D) (rangeV : ∀ i j, |value i-value j| ≤ D)
    (rangeK : ∀ i, lo ≤ key i u ∧ key i u ≤ hi) :
    fixedKeyWrite base key value (q+u)-fixedKeyWrite base key value q ≤
      jacobian (probability base key q) key value u+D*(hi-lo)^2/8 := by
  have estimate := softmax_segment_variance_upper base key value positive q u D ((hi-lo)^2/4)
    Dnonneg rangeV fun t _ => by
      have hp := probability_normalized_positive base key positive (q+t • u)
      exact score_variance_bound_range _ _ lo hi (fun i => (hp.1 i).le) hp.2 rangeK
  convert estimate using 1
  ring

end KAM.BoundedFixedKeyWrite
