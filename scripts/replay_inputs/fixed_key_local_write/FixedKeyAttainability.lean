import FixedKeySoftmax
import Mathlib.Analysis.InnerProductSpace.Dual

namespace KAM.FixedKeyWrite

open KAM.RadialRefitTangent
open ContinuousLinearMap

variable {ι U V : Type*} [Fintype ι] [Nonempty ι]
variable [NormedAddCommGroup U] [InnerProductSpace ℝ U]
variable [NormedAddCommGroup V] [NormedSpace ℝ V]

noncomputable def dotKeys (keys : ι → U) : ι → U →L[ℝ] ℝ := fun i => innerSL ℝ (keys i)

noncomputable def rightJacobian (base : Scores ι) (keys : ι → U)
    (value : ι → V) (θ : U) (R : V →L[ℝ] U) (z : V) : V →L[ℝ] V :=
  (jacobian (probability base (dotKeys keys) (θ+R z)) (dotKeys keys) value).comp R

theorem right_jacobian_lipschitz (base : Scores ι) (positive : ∀ i, 0 < base i)
    (keys : ι → U) (value : ι → V) (θ : U) (R : V →L[ℝ] U)
    (DV DK : ℝ) (hdv : 0 ≤ DV) (hdk : 0 ≤ DK)
    (valueDiameter : ∀ i j, ‖value i - value j‖ ≤ DV)
    (keyDiameter : ∀ i j, ‖keys i - keys j‖ ≤ DK) (z w : V) :
    ‖rightJacobian base keys value θ R w - rightJacobian base keys value θ R z‖ ≤
        (DV * DK^2 * ‖R‖^2) * ‖w-z‖ := by
  let L : ℝ := DV * DK^2 * ‖R‖^2
  let k := dotKeys keys
  let J := rightJacobian base keys value θ R
  let b := R (w-z)
  let χ : ℝ → U := fun t => θ+R z+t • b
  have hL : 0 ≤ L := by dsimp [L]; positivity
  apply ContinuousLinearMap.opNorm_le_bound _ (mul_nonneg hL (norm_nonneg _))
  intro v
  let ψ : ℝ → V := fun t => jacobian (probability base k (χ t)) k value (R v)
  let deriv : ℝ → V := fun t => thirdWrite (probability base k (χ t))
    (fun i => k i (R v)) (fun i => k i b) value
  have hder (t : ℝ) : HasDerivAt ψ (deriv t) t := by
    have h0 := fixed_key_covariance_direction_has_derivative base k value positive (χ t) (R v) b
    have shift : HasDerivAt (fun s : ℝ => s-t) 1 t := (hasDerivAt_id t).sub_const t
    have anch : HasDerivAt (fun s : ℝ => jacobian (probability base k (χ t+s • b)) k value (R v))
        (deriv t) ((fun s : ℝ => s-t) t) := by simpa only [sub_self] using h0
    have comp := HasDerivAt.scomp (h := fun s : ℝ => s-t) (h' := 1) t anch shift
    have step : (fun s : ℝ => jacobian (probability base k (χ t+s • b)) k value (R v)) ∘
        (fun s : ℝ => s-t) = ψ := by
      funext s
      have he : χ t + (s-t) • b = χ s := by
        change θ+R z+t • b+(s-t) • b = θ+R z+s • b
        rw [sub_smul]
        abel
      change jacobian (probability base k (χ t+(s-t) • b)) k value (R v) = ψ s
      rw [he]
    simpa only [step,one_smul] using comp
  have db (t : ℝ) : ‖deriv t‖ ≤ L*‖w-z‖*‖v‖ := by
    have positiveNormalized := probability_normalized_positive base k positive (χ t)
    have h := third_dot_bound (probability base k (χ t)) keys value R v (w-z) DV DK hdk
      (fun i => (positiveNormalized.1 i).le) positiveNormalized.2 valueDiameter keyDiameter
    have h' : ‖deriv t‖ ≤ L * ‖v‖ * ‖w-z‖ := by
      simpa only [deriv,k,b,dotKeys,innerSL_apply,L] using h
    exact h'.trans_eq (by ring)
  have bv := (convex_Icc (0:ℝ) 1).norm_image_sub_le_of_norm_hasDerivWithin_le
      (fun t _ => (hder t).hasDerivWithinAt) (fun t _ => db t)
      (Set.left_mem_Icc.mpr zero_le_one) (Set.right_mem_Icc.mpr zero_le_one)
  have hχ0 : χ 0 = θ+R z := by simp [χ]
  have hχ1 : χ 1 = θ+R w := by simp only [χ,one_smul,b,map_sub]; abel
  change ‖(J w-J z) v‖ ≤ L*‖w-z‖*‖v‖
  simpa only [ψ,hχ0,hχ1,sub_zero,norm_one,mul_one,J,rightJacobian,sub_apply,comp_apply]
    using bv

variable [CompleteSpace V]

theorem fixed_key_attainable_writes (base : Scores ι) (positive : ∀ i, 0 < base i)
    (keys : ι → U) (value : ι → V) (θ : U) (R : V →L[ℝ] U)
    (rightInverse : rightJacobian base keys value θ R 0 = id ℝ V)
    (DV DK : ℝ) (hdv : 0 ≤ DV) (hdk : 0 ≤ DK)
    (valueDiameter : ∀ i j, ‖value i - value j‖ ≤ DV)
    (keyDiameter : ∀ i j, ‖keys i - keys j‖ ≤ DK)
    (L : ℝ) (hL : 0 < L) (above : DV * DK^2 * ‖R‖^2 ≤ L)
    (u : V) (hu : ‖u‖ ≤ 3/(8*L)) :
    ∃! z, ‖z‖ ≤ 1/(2*L) ∧
      fixedKeyWrite base (dotKeys keys) value (θ+R z) =
          fixedKeyWrite base (dotKeys keys) value θ + u := by
  let F : V → V := fun z =>
    fixedKeyWrite base (dotKeys keys) value (θ+R z)-fixedKeyWrite base (dotKeys keys) value θ
  let D := rightJacobian base keys value θ R
  have hF0 : F 0 = 0 := by simp [F]
  have grad (z : V) : HasFDerivAt F (D z) z := by
    have line : HasFDerivAt (fun x : V => θ+R x) R z := R.hasFDerivAt.const_add θ
    exact ((fixed_key_write_has_fderiv base (dotKeys keys) value positive _).comp z line).sub_const _
  have bnd (x y : V) : ‖D y-D x‖ ≤ L * ‖y-x‖ :=
    (right_jacobian_lipschitz base positive keys value θ R DV DK hdv hdk valueDiameter keyDiameter x y).trans
      (mul_le_mul_of_nonneg_right above (norm_nonneg _))
  have lip : LipschitzWith ⟨L,hL.le⟩ D := LipschitzWith.of_dist_le_mul fun x y => by
    simpa only [dist_eq_norm] using bnd y x
  have fort := constructive_local_surjectivity F D L hL hF0 rightInverse lip.continuous
    (fun z _ => grad z) (fun z _ => by simpa only [sub_zero] using bnd 0 z) u hu
  simpa only [F,sub_eq_iff_eq_add,add_comm u (fixedKeyWrite base (dotKeys keys) value θ)] using fort

end KAM.FixedKeyWrite
