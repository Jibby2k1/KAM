import Mathlib.Analysis.InnerProductSpace.Calculus
import Mathlib.Analysis.Calculus.FDeriv.Mul
import Mathlib.Analysis.Calculus.ContDiff.Operations
import Mathlib.Analysis.SpecialFunctions.ExpDeriv

/-!
A finite set of positive dose spheres, even observed in every direction,
does not identify the derivative of a fixed recipient's score at stock.
The origin represents no edit, in the recipient's residual coordinates.
-/

open scoped BigOperators

namespace KAM.FiniteDoseIdentifiability

variable {E : Type*} [NormedAddCommGroup E]

noncomputable def doseGate (radii : Finset ℝ) (x : E) : ℝ :=
  ∏ r ∈ radii, (1 - (r ^ 2)⁻¹ * ‖x‖ ^ 2)

@[simp] theorem doseGate_zero (radii : Finset ℝ) : doseGate radii (0 : E) = 1 := by
  simp [doseGate]

theorem doseGate_eq_zero_on_sphere {radii : Finset ℝ} {x : E} {r : ℝ}
    (member : r ∈ radii) (positive : 0 < r) (onSphere : ‖x‖ = r) :
    doseGate radii x = 0 := by
  have hsq : r ^ 2 ≠ 0 := pow_ne_zero _ (ne_of_gt positive)
  exact Finset.prod_eq_zero member (by simp [onSphere, hsq])

variable [InnerProductSpace ℝ E]

theorem doseGate_has_zero_derivative (radii : Finset ℝ) :
    HasFDerivAt (doseGate radii : E → ℝ) (0 : E →L[ℝ] ℝ) 0 := by
  have hsq : HasFDerivAt (fun x : E => ‖x‖ ^ 2) (0 : E →L[ℝ] ℝ) 0 := by
    simpa using (hasFDerivAt_id (𝕜 := ℝ) (0 : E)).norm_sq
  have hfactor (r : ℝ) (_ : r ∈ radii) :
      HasFDerivAt (fun x : E => 1 - (r ^ 2)⁻¹ * ‖x‖ ^ 2) (0 : E →L[ℝ] ℝ) 0 := by
    simpa using (hsq.const_mul ((r ^ 2)⁻¹)).const_sub 1
  simpa [doseGate] using HasFDerivAt.finset_prod hfactor

theorem smooth_doseGate (radii : Finset ℝ) :
    ContDiff ℝ ⊤ (doseGate radii : E → ℝ) := by
  have hsq : ContDiff ℝ ⊤ (fun x : E => ‖x‖ ^ 2) :=
    (contDiff_id : ContDiff ℝ ⊤ (id : E → E)).norm_sq ℝ
  unfold doseGate
  induction radii using Finset.induction_on with
  | empty => simpa using (contDiff_const : ContDiff ℝ ⊤ (fun _ : E => (1 : ℝ)))
  | @insert r radii hr ih =>
    simp only [Finset.prod_insert hr]
    exact (contDiff_const.sub (contDiff_const.mul hsq)).mul ih

noncomputable def perturbation (radii : Finset ℝ) (direction : E →L[ℝ] ℝ) (x : E) : ℝ :=
  doseGate radii x * direction x

theorem smooth_perturbation (radii : Finset ℝ) (direction : E →L[ℝ] ℝ) :
    ContDiff ℝ ⊤ (perturbation radii direction) :=
  (smooth_doseGate radii).mul direction.contDiff

theorem perturbation_has_prescribed_derivative (radii : Finset ℝ) (direction : E →L[ℝ] ℝ) :
    HasFDerivAt (perturbation radii direction) direction 0 := by
  simpa [perturbation] using
    (doseGate_has_zero_derivative (E := E) radii).mul (direction.hasFDerivAt (x := (0 : E)))

/-- Every stock value and all positive tested spheres remain exactly identical. The
    derivative can be replaced by any compatible continuous linear functional. -/
theorem replace_derivative_preserving_dose_observations
    (radii : Finset ℝ) (score : E → ℝ) (oldDerivative wanted : E →L[ℝ] ℝ)
    (hscore : HasFDerivAt score oldDerivative 0) :
    ∃ alternative : E → ℝ, alternative 0 = score 0 ∧
      (∀ x r, r ∈ radii → 0 < r → ‖x‖ = r → alternative x = score x) ∧
      HasFDerivAt alternative wanted 0 := by
  let bump := perturbation radii (wanted - oldDerivative)
  refine ⟨score + bump, ?_, ?_, ?_⟩
  · simp [bump, perturbation]
  · intro x r hr hp hs
    simp [bump, perturbation, doseGate_eq_zero_on_sphere hr hp hs]
  · simpa [bump, add_sub_cancel] using
      hscore.add (perturbation_has_prescribed_derivative radii (wanted - oldDerivative))

/-- Strictly negative score outputs do not identify the derivative either.
    Parameterize a negative response as minus the exponential of a latent score. -/
theorem negative_score_replace_derivative (radii : Finset ℝ) (latent : E → ℝ)
    (oldLatent wanted : E →L[ℝ] ℝ) (hlatent : HasFDerivAt latent oldLatent 0) :
    ∃ alternative : E → ℝ, (∀ x, alternative x < 0) ∧ alternative 0 = -Real.exp (latent 0) ∧
      (∀ x r, r ∈ radii → 0 < r → ‖x‖ = r → alternative x = -Real.exp (latent x)) ∧
      HasFDerivAt alternative wanted 0 := by
  obtain ⟨other, hzero, hsphere, hderivative⟩ :=
    replace_derivative_preserving_dose_observations radii latent oldLatent
      ((-Real.exp (latent 0))⁻¹ • wanted) hlatent
  refine ⟨fun x => -Real.exp (other x), fun x => neg_neg_of_pos (Real.exp_pos _), ?_, ?_, ?_⟩
  · simp [hzero]
  · intro x r hr hp hs
    simp [hsphere x r hr hp hs]
  · have hscale : Real.exp (latent 0) • ((-Real.exp (latent 0))⁻¹ • wanted) = -wanted := by
      rw [smul_smul, inv_neg, mul_neg, mul_inv_cancel₀ (ne_of_gt (Real.exp_pos _))]
      exact neg_one_smul ℝ wanted
    have hd := hderivative.exp
    rw [hzero, hscale] at hd
    simpa only [neg_neg] using hd.neg

end KAM.FiniteDoseIdentifiability

#print axioms KAM.FiniteDoseIdentifiability.doseGate_zero
#print axioms KAM.FiniteDoseIdentifiability.doseGate_eq_zero_on_sphere
#print axioms KAM.FiniteDoseIdentifiability.doseGate_has_zero_derivative
#print axioms KAM.FiniteDoseIdentifiability.perturbation_has_prescribed_derivative
#print axioms KAM.FiniteDoseIdentifiability.replace_derivative_preserving_dose_observations
#print axioms KAM.FiniteDoseIdentifiability.smooth_doseGate
#print axioms KAM.FiniteDoseIdentifiability.smooth_perturbation
#print axioms KAM.FiniteDoseIdentifiability.negative_score_replace_derivative
