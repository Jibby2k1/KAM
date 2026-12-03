import FixedKeyMoments
import FixedKeyContraction

namespace KAM.FixedKeyWrite

open KAM.RadialRefitTangent
open ContinuousLinearMap

variable {ι U V : Type*} [Fintype ι] [Nonempty ι]
variable [NormedAddCommGroup U] [NormedSpace ℝ U]
variable [NormedAddCommGroup V] [NormedSpace ℝ V]

noncomputable def weightedExp (base : Scores ι) (keys : ι → U →L[ℝ] ℝ) (θ : U) (i : ι) : ℝ :=
  base i * Real.exp (keys i θ)

noncomputable def massExp (base : Scores ι) (keys : ι → U →L[ℝ] ℝ) (θ : U) : ℝ :=
  ∑ i, weightedExp base keys θ i

noncomputable def probability (base : Scores ι) (keys : ι → U →L[ℝ] ℝ) (θ : U) : Scores ι :=
  fun i => weightedExp base keys θ i / massExp base keys θ

noncomputable def meanKey (p : Scores ι) (keys : ι → U →L[ℝ] ℝ) : U →L[ℝ] ℝ :=
  ∑ j, p j • keys j

noncomputable def jacobian (p : Scores ι) (keys : ι → U →L[ℝ] ℝ) (value : ι → V) : U →L[ℝ] V :=
  ∑ i, (p i • (keys i - meanKey p keys)).smulRight (value i)

noncomputable def fixedKeyWrite (base : Scores ι) (keys : ι → U →L[ℝ] ℝ) (value : ι → V) (θ : U) : V :=
  write (probability base keys θ) value

private theorem mass_exp_positive (base : Scores ι) (keys : ι → U →L[ℝ] ℝ)
    (positive : ∀ i, 0 < base i) (θ : U) : 0 < massExp base keys θ :=
  Finset.sum_pos (fun i _ => mul_pos (positive i) (Real.exp_pos _)) Finset.univ_nonempty

theorem probability_normalized_positive (base : Scores ι) (keys : ι → U →L[ℝ] ℝ)
    (positive : ∀ i, 0 < base i) (θ : U) :
    (∀ i, 0 < probability base keys θ i) ∧ ∑ i, probability base keys θ i = 1 := by
  have hz := mass_exp_positive base keys positive θ
  refine ⟨fun i => div_pos (mul_pos (positive i) (Real.exp_pos _)) hz,?_⟩
  simp only [probability, ← Finset.sum_div]
  exact div_self hz.ne'

theorem softmax_probability_has_fderiv (base : Scores ι) (keys : ι → U →L[ℝ] ℝ)
    (positive : ∀ i, 0 < base i) (θ : U) (i : ι) :
    HasFDerivAt (fun z => probability base keys z i)
      (probability base keys θ i • (keys i - meanKey (probability base keys θ) keys)) θ := by
  let n := fun z j => weightedExp base keys z j
  let Z := massExp base keys
  let S := ∑ j, n θ j • keys j
  have hz : Z θ ≠ 0 := (mass_exp_positive base keys positive θ).ne'
  have hn (j : ι) : HasFDerivAt (fun z => n z j) (n θ j • keys j) θ := by
    simpa only [n, weightedExp, smul_smul] using (keys j).hasFDerivAt.exp.const_mul (base j)
  have HZ : HasFDerivAt Z S θ := HasFDerivAt.fun_sum fun j _ => hn j
  have inv := ((hasDerivAt_inv hz).hasFDerivAt).comp θ HZ
  have mult := (hn i).mul inv
  have hclm : n θ i • (((1 : ℝ →L[ℝ] ℝ).smulRight (-(Z θ ^ 2)⁻¹)).comp S) +
      (Z θ)⁻¹ • (n θ i • keys i) =
        probability base keys θ i • (keys i - meanKey (probability base keys θ) keys) := by
    ext x
    simp only [add_apply, smul_apply, comp_apply, smulRight_apply, one_apply, smul_eq_mul,
      sub_apply, meanKey, sum_apply, probability]
    have key : (∑ j, weightedExp base keys θ j / massExp base keys θ * keys j x) =
        (S x) / Z θ := by
      calc
        _ = ∑ j, n θ j * keys j x / Z θ := by
          apply Finset.sum_congr rfl
          intro j _
          change (n θ j / Z θ * keys j x) = _
          ring
        _ = _ := by rw [← Finset.sum_div]; simp only [S, sum_apply, smul_apply, smul_eq_mul]
    rw [key]
    change n θ i * (S x * -(Z θ ^ 2)⁻¹) + (Z θ)⁻¹ * (n θ i * keys i x) =
      n θ i / Z θ * (keys i x - S x / Z θ)
    field_simp
    ring
  rw [← hclm]
  exact mult

omit [Nonempty ι] in
theorem jacobian_evaluates_covariance (p : Scores ι) (keys : ι → U →L[ℝ] ℝ)
    (value : ι → V) (u : U) :
    jacobian p keys value u = covarianceWrite p (fun i => keys i u) value := by
  simp only [jacobian,covarianceWrite,sum_apply,smulRight_apply,meanKey,smul_apply,
    sub_apply,smul_eq_mul,center,mean]

theorem fixed_key_write_has_fderiv (base : Scores ι) (keys : ι → U →L[ℝ] ℝ)
    (value : ι → V) (positive : ∀ i, 0 < base i) (θ : U) :
    HasFDerivAt (fixedKeyWrite base keys value) (jacobian (probability base keys θ) keys value) θ :=
  HasFDerivAt.fun_sum fun i _ => (softmax_probability_has_fderiv base keys positive θ i).smul_const (value i)

theorem reanchor_linear_softmax (base : Scores ι) (keys : ι → U →L[ℝ] ℝ)
    (positive : ∀ i, 0 < base i) (θ d : U) (t : ℝ) :
    probability base keys (θ+t • d) =
      normalizedTilt (probability base keys θ) (fun i t => t * keys i d) t := by
  let θ' := θ + t • d
  have oldMass := (mass_exp_positive base keys positive θ).ne'
  have newMass := (mass_exp_positive base keys positive θ').ne'
  have h (i : ι) : weightedExp base keys θ' i =
      weightedExp base keys θ i * Real.exp (t * keys i d) := by
    simp only [weightedExp,θ',map_add,map_smul,smul_eq_mul,Real.exp_add,mul_assoc]
  have ht (i : ι) : probability base keys θ i * Real.exp (t*keys i d) =
      weightedExp base keys θ' i / massExp base keys θ := by
    rw [h]
    unfold probability
    ring
  funext i
  simp only [normalizedTilt,ht,← Finset.sum_div]
  change weightedExp base keys θ' i / massExp base keys θ' =
    (weightedExp base keys θ' i / massExp base keys θ) /
      (massExp base keys θ' / massExp base keys θ)
  field_simp

theorem fixed_key_covariance_direction_has_derivative (base : Scores ι) (keys : ι → U →L[ℝ] ℝ)
    (value : ι → V) (positive : ∀ i, 0 < base i) (θ a b : U) :
    HasDerivAt (fun t : ℝ => jacobian (probability base keys (θ+t • b)) keys value a)
      (thirdWrite (probability base keys θ) (fun i => keys i a) (fun i => keys i b) value) 0 := by
  have normalize := (probability_normalized_positive base keys positive θ).2
  have zero : ∀ i, (0 : ℝ) * keys i b = 0 := fun _ => zero_mul _
  have speed (i : ι) : HasDerivAt (fun t => t * keys i b) (keys i b) 0 := by
    simpa only [one_mul] using (hasDerivAt_id (0 : ℝ)).mul_const (keys i b)
  simpa only [reanchor_linear_softmax base keys positive, jacobian_evaluates_covariance] using
    covariance_tilt_derivative (probability base keys θ) (fun i => keys i a) (fun i => keys i b)
      (fun i t => t * keys i b) value normalize zero speed

end KAM.FixedKeyWrite
