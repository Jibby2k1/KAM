import GroupedSoftmax
import Mathlib.Analysis.SpecificLimits.Basic

namespace KAM.ExposedKeyWrite

open Filter

variable {G V : Type*} [Fintype G] [NormedAddCommGroup V] [NormedSpace ℝ V]

/-- Strict key-score exposure controls each losing group's probability exponentially. -/
theorem exposed_ray_other_mass (w s : G → ℝ) (positive : ∀ i, 0 < w i) (g j : G)
    (t δ : ℝ) (tnonneg : 0 ≤ t) (margin : δ ≤ s g-s j) :
    probability w (fun i => t*s i) j ≤ (w j/w g)*Real.exp (-(t*δ)) := by
  let st : G → ℝ := fun i => t*s i
  have win : scoreMass w st g ≤ normalizer w st := by
    exact Finset.single_le_sum
      (fun i _ => (mul_pos (positive i) (Real.exp_pos (st i))).le) (Finset.mem_univ g)
  have denom : 0 < scoreMass w st g := mul_pos (positive g) (Real.exp_pos _)
  have weight : 0 ≤ w j/w g := div_nonneg (positive j).le (positive g).le
  have ratio : scoreMass w st j/scoreMass w st g =
      (w j/w g)*Real.exp (t*s j-t*s g) := by
    rw [Real.exp_sub]
    unfold scoreMass st
    field_simp
  have bound : t*s j-t*s g ≤ -(t*δ) := by
    have h := mul_le_mul_of_nonneg_left margin tnonneg
    linarith only [mul_sub t (s g) (s j),h]
  calc
    _ ≤ scoreMass w st j/scoreMass w st g :=
      div_le_div_of_nonneg_left (mul_pos (positive j) (Real.exp_pos _)).le denom win
    _ = _ := ratio
    _ ≤ _ := mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr bound) weight

theorem exposed_ray_write_error [DecidableEq G] (w s : G → ℝ) (v : G → V)
    (positive : ∀ i, 0 < w i) (g : G) (t δ D : ℝ) (tnonneg : 0 ≤ t)
    (margin : ∀ j, j ≠ g → δ ≤ s g-s j) (radius : ∀ j, ‖v j-v g‖ ≤ D) :
    ‖write w (fun i => t*s i) v-v g‖ ≤
      D*((∑ j ∈ Finset.univ.erase g, w j)/w g)*Real.exp (-(t*δ)) := by
  let st : G → ℝ := fun i => t*s i
  letI : Nonempty G := ⟨g⟩
  have split : write w st v-v g = ∑ j ∈ Finset.univ.erase g, probability w st j • (v j-v g) := by
    have all : write w st v-v g = ∑ j, probability w st j • (v j-v g) := by
      simp only [write,smul_sub,Finset.sum_sub_distrib,← Finset.sum_smul,sum_probability w st positive,one_smul]
    rw [all,← Finset.sum_erase_add Finset.univ _ (Finset.mem_univ g),sub_self,smul_zero,add_zero]
  change ‖write w st v-v g‖ ≤ _
  rw [split]
  calc
    _ ≤ ∑ j ∈ Finset.univ.erase g, ‖probability w st j • (v j-v g)‖ := norm_sum_le _ _
    _ ≤ ∑ j ∈ Finset.univ.erase g, (w j/w g)*Real.exp (-(t*δ))*D := by
      refine Finset.sum_le_sum fun i hi => ?_
      have ppos := (positive_probability w st positive i).le
      have point := exposed_ray_other_mass w s positive g i t δ tnonneg (margin i (Finset.mem_erase.mp hi).1)
      rw [norm_smul,Real.norm_of_nonneg ppos]
      exact mul_le_mul point (radius i) (norm_nonneg _) (mul_nonneg
        (div_nonneg (positive i).le (positive g).le) (Real.exp_pos _).le)
    _ = _ := by simp only [← Finset.sum_mul,← Finset.sum_div]; ring

/-- Strictly exposed groups' within-duplicate values are limits along their exposing rays. -/
theorem exposed_ray_write_tendsto [DecidableEq G] (w s : G → ℝ) (v : G → V)
    (positive : ∀ i, 0 < w i) (g : G) (δ D : ℝ) (δpos : 0 < δ)
    (margin : ∀ j, j ≠ g → δ ≤ s g-s j) (radius : ∀ j, ‖v j-v g‖ ≤ D) :
    Tendsto (fun t : ℝ => write w (fun i => t*s i) v) atTop (nhds (v g)) := by
  let C := D*((∑ j ∈ Finset.univ.erase g, w j)/w g)
  have endpoint : Tendsto (fun t : ℝ => -(t*δ)) atTop atBot := by
    refine tendsto_atBot.2 fun b => ?_
    filter_upwards [eventually_ge_atTop (-b/δ)] with t ht
    have h := (div_le_iff₀ δpos).mp ht
    linarith only [h]
  have gap : Tendsto (fun t : ℝ => C*Real.exp (-(t*δ))) atTop (nhds 0) := by
    simpa only [Function.comp_apply,mul_zero] using (Real.tendsto_exp_atBot.comp endpoint).const_mul C
  have small :
      Tendsto (fun t : ℝ => write w (fun i => t*s i) v-v g) atTop (nhds 0) := by
    apply squeeze_zero_norm' _ gap
    filter_upwards [eventually_ge_atTop (0:ℝ)] with t nonneg
    exact exposed_ray_write_error w s v positive g t δ D nonneg margin radius
  simpa only [sub_add_cancel,zero_add] using small.add_const (v g)

theorem strict_exposure_has_positive_margin [DecidableEq G] (s : G → ℝ) (g : G)
    (strict : ∀ j, j ≠ g → s j < s g) :
    ∃ δ > 0, ∀ j, j ≠ g → δ ≤ s g-s j := by
  letI : Nonempty G := ⟨g⟩
  let width := fun j => if j=g then 1 else s g-s j
  obtain ⟨i,_,minimal⟩ := Finset.exists_min_image Finset.univ width Finset.univ_nonempty
  refine ⟨width i,?_,?_⟩
  · by_cases h : i=g
    · simp [width,h]
    · simpa [width,h] using sub_pos.mpr (strict i h)
  · intro j other
    simpa only [width,if_neg other] using minimal j (Finset.mem_univ j)

theorem strict_exposure_write_limit [DecidableEq G] (w s : G → ℝ) (v : G → V)
    (positive : ∀ i, 0 < w i) (g : G)
    (strict : ∀ j, j ≠ g → s j < s g) :
    Tendsto (fun t : ℝ => write w (fun i => t*s i) v) atTop (nhds (v g)) := by
  letI : Nonempty G := ⟨g⟩
  obtain ⟨δ,hδ,margin⟩ := strict_exposure_has_positive_margin s g strict
  obtain ⟨j,_,maximal⟩ :=
    Finset.exists_max_image Finset.univ (fun i => ‖v i-v g‖) Finset.univ_nonempty
  exact exposed_ray_write_tendsto w s v positive g δ _ hδ margin
    (fun i => maximal i (Finset.mem_univ i))

variable {K : Type*} [AddCommGroup K] [Module ℝ K]

theorem strictly_exposed_linear_query_ray_limit [DecidableEq G]
    (keys : G → K) (q : K →ₗ[ℝ] ℝ) (w : G → ℝ) (v : G → V)
    (positive : ∀ i, 0 < w i) (g : G)
    (strict : ∀ j, j ≠ g → q (keys j) < q (keys g)) :
    Tendsto (fun t : ℝ => write w (fun i => (t • q) (keys i)) v) atTop (nhds (v g)) := by
  simpa only [LinearMap.smul_apply,smul_eq_mul] using strict_exposure_write_limit w
    (fun i => q (keys i)) v positive g strict

end KAM.ExposedKeyWrite
