import ProbeGeometry
import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FinCases

namespace KAM.SuffixWriteResponse

abbrev Plane := EuclideanSpace ℝ (Fin 2)

noncomputable def plane (x y : ℝ) : Plane :=
  WithLp.toLp 2 (fun i : Fin 2 => if i = 0 then x else y)

private theorem plane0 (x y : ℝ) : plane x y 0 = x := by
  simp only [plane,PiLp.toLp_apply,if_true,eq_self]

private theorem plane1 (x y : ℝ) : plane x y 1 = y := by
  simp only [plane,PiLp.toLp_apply,if_neg (show (1 : Fin 2) ≠ 0 by decide)]

theorem plane_norm_sq (x y : ℝ) : ‖plane x y‖^2 = x^2+y^2 := by
  rw [EuclideanSpace.norm_eq,Real.sq_sqrt (by positivity)]
  simp only [Fin.sum_univ_two,plane0,plane1,Real.norm_eq_abs,sq_abs]

private theorem plane_minus (a b c d : ℝ) : plane a b-plane c d = plane (a-c) (b-d) := by
  apply PiLp.ext
  intro i
  fin_cases i <;> rfl

theorem plane_inner (a b c d : ℝ) : inner ℝ (plane a b) (plane c d) = a*c+b*d := by
  rw [PiLp.inner_apply, Fin.sum_univ_two]
  simp only [plane0,plane1,RCLike.inner_apply,starRingEnd_apply,star_trivial]
  ring

/-- Zero query, keys 0 and 1, two equal base scores and value rows (1,0), (0,0).
The radial penalty multiplies scores by the exponential of minus half the
weighted squared key norm before normalizing. -/
noncomputable def radialWrite (metric : ℝ) : Plane :=
  plane (Real.exp (-metric/2 * (0:ℝ)^2) /
      (Real.exp (-metric/2 * (0:ℝ)^2) + Real.exp (-metric/2 * (1:ℝ)^2))) 0

noncomputable def suffixMargin (v : Plane) : ℝ :=
  (v 0-1/2)/64 + v 1 + (v 0-1/2)^2

theorem exact_radial_attention_dose :
    radialWrite 0 = plane (1/2) 0 ∧
    radialWrite (2*Real.log 2) - radialWrite 0 = plane (1/6) 0 := by
  have minus : Real.exp (-(Real.log 2)) = 1/2 := by
    rw [Real.exp_neg,Real.exp_log (by norm_num : (0:ℝ)<2)]
    norm_num
  have w0 : radialWrite 0 = plane (1/2) 0 := by
    norm_num [radialWrite,Real.exp_zero]
  have w1 : radialWrite (2*Real.log 2) = plane (2/3) 0 := by
    simp only [radialWrite,zero_pow (by decide : (2:ℕ) ≠ 0),mul_zero,Real.exp_zero,
      one_pow,mul_one]
    rw [show -(2*Real.log 2)/2 = -(Real.log 2) by ring,minus]
    norm_num
  rw [w0,w1,plane_minus]
  exact ⟨rfl,by norm_num⟩

theorem weak_genuine_radial_and_strong_equal_dose_probe :
    let recipient := radialWrite 0
    let radial := radialWrite (2*Real.log 2)-recipient
    let probe := plane 0 (1/6)
    ‖radial‖^2 = ‖probe‖^2 ∧ 0 < ‖radial‖ ∧
      odd suffixMargin recipient radial = 1/384 ∧
      odd suffixMargin recipient probe = 1/6 ∧
      bend suffixMargin recipient radial = 1/36 ∧
      bend suffixMargin recipient probe = 0 := by
  dsimp only
  rw [exact_radial_attention_dose.2, exact_radial_attention_dose.1]
  refine ⟨by rw [plane_norm_sq,plane_norm_sq]; norm_num, ?_,?_,?_,?_,?_⟩
  · have h : (0:ℝ) < ‖plane (1/6) 0‖^2 := by rw [plane_norm_sq]; norm_num
    exact lt_of_le_of_ne (norm_nonneg _) (by intro e; rw [← e] at h; norm_num at h)
  all_goals
    norm_num [odd,bend,suffixMargin,PiLp.add_apply,PiLp.sub_apply,plane0,plane1]

noncomputable def evenInteraction (v : Plane) : ℝ := v 0*v 1
noncomputable def oddInteraction (v : Plane) : ℝ := (v 0)^2*v 1

theorem even_and_odd_axis_blindness (dose : ℝ) :
    (odd evenInteraction 0 (plane dose 0) = 0 ∧ bend evenInteraction 0 (plane dose 0) = 0) ∧
    (odd evenInteraction 0 (plane 0 dose) = 0 ∧ bend evenInteraction 0 (plane 0 dose) = 0) ∧
    (odd oddInteraction 0 (plane dose 0) = 0 ∧ bend oddInteraction 0 (plane dose 0) = 0) ∧
    (odd oddInteraction 0 (plane 0 dose) = 0 ∧ bend oddInteraction 0 (plane 0 dose) = 0) := by
  norm_num [odd,bend,evenInteraction,oddInteraction,PiLp.sub_apply,plane0,plane1]

theorem off_axis_at_equal_norm_survives :
    ‖plane 3 4‖^2 = ‖plane 5 0‖^2 ∧ ‖plane 3 4‖^2 = ‖plane 0 5‖^2 ∧
    odd evenInteraction 0 (plane 3 4) = 0 ∧ bend evenInteraction 0 (plane 3 4) = 12 ∧
    odd oddInteraction 0 (plane 3 4) = 36 ∧ bend oddInteraction 0 (plane 3 4) = 0 := by
  norm_num [plane_norm_sq,odd,bend,evenInteraction,oddInteraction,PiLp.sub_apply,plane0,plane1]

theorem axis_blind_examples_also_have_zero_derivative :
    HasFDerivAt evenInteraction (0 : Plane →L[ℝ] ℝ) 0 ∧
      HasFDerivAt oddInteraction (0 : Plane →L[ℝ] ℝ) 0 := by
  let x : Plane →L[ℝ] ℝ := EuclideanSpace.proj 0
  let y : Plane →L[ℝ] ℝ := EuclideanSpace.proj 1
  have hx : HasFDerivAt (fun p : Plane => x p) x 0 := x.hasFDerivAt
  have hy : HasFDerivAt (fun p : Plane => y p) y 0 := y.hasFDerivAt
  constructor
  · change HasFDerivAt ((fun p : Plane => x p) * (fun p : Plane => y p))
      (0 : Plane →L[ℝ] ℝ) (0 : Plane)
    simpa only [map_zero,zero_smul,add_zero] using hx.mul hy
  · have form : oddInteraction =
        (fun p : Plane => x p) * (fun p : Plane => x p) * (fun p : Plane => y p) := by
       funext p
       change (p 0)^2*p 1 = (p 0*p 0)*p 1
       rw [pow_two]
    rw [form]
    simpa only [Pi.mul_apply,map_zero,mul_zero,zero_smul,add_zero] using (hx.mul hx).mul hy

theorem complete_plane_axes :
    let e : Fin 2 → Plane := fun i => if i=0 then plane 1 0 else plane 0 1
    Orthonormal ℝ e ∧ Submodule.span ℝ (Set.range e) = ⊤ := by
  let e : Fin 2 → Plane := fun i => if i=0 then plane 1 0 else plane 0 1
  change Orthonormal ℝ e ∧ Submodule.span ℝ (Set.range e) = ⊤
  constructor
  · apply orthonormal_iff_ite.mpr
    intro i j
    fin_cases i <;> fin_cases j <;> norm_num [e,plane_inner]
  · apply top_unique
    intro v _
    have h : v = v 0 • e 0 + v 1 • e 1 := by
      apply PiLp.ext
      intro i
      fin_cases i <;> simp [e,PiLp.smul_apply,PiLp.add_apply,plane0,plane1,smul_eq_mul]
    rw [h]
    exact (Submodule.span ℝ (Set.range e)).add_mem
      ((Submodule.span ℝ (Set.range e)).smul_mem _ (Submodule.subset_span ⟨0,rfl⟩))
      ((Submodule.span ℝ (Set.range e)).smul_mem _ (Submodule.subset_span ⟨1,rfl⟩))

theorem one_axis_projection_can_miss_the_entire_gradient :
    let e : Unit → Plane := fun _ => plane 1 0
    Orthonormal ℝ e ∧ probeProjection e (plane 0 1) = 0 ∧ ‖plane 0 1‖ = 1 := by
  let e : Unit → Plane := fun _ => plane 1 0
  change Orthonormal ℝ e ∧ probeProjection e (plane 0 1) = 0 ∧ ‖plane 0 1‖ = 1
  have unit (a b : ℝ) (hab : a^2+b^2 = 1) : ‖plane a b‖ = 1 := by
    have h : ‖plane a b‖^2 = 1 := (plane_norm_sq a b).trans hab
    nlinarith only [h,norm_nonneg (plane a b)]
  refine ⟨?_,?_,unit 0 1 (by norm_num)⟩
  · exact ⟨fun _ => unit 1 0 (by norm_num),fun i j neq => (neq (Subsingleton.elim i j)).elim⟩
  · simp [probeProjection,synthesis,e,plane_inner]

end KAM.SuffixWriteResponse
