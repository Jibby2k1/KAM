import Mathlib.Analysis.Normed.Module.Basic
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic.Module
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

namespace KAM.FiniteMomentWrite

open scoped BigOperators

variable {ι X V : Type*} [Fintype ι]
variable [AddCommGroup X] [Module ℝ X]
variable [NormedAddCommGroup V] [NormedSpace ℝ V]

noncomputable def write {Y : Type*} [AddCommGroup Y] [Module ℝ Y]
    (p : ι → ℝ) (v : ι → Y) : Y := ∑ i, p i • v i

noncomputable def variation (p r : ι → ℝ) : ℝ := (∑ i, |p i-r i|)/2

noncomputable def rise (p r : ι → ℝ) (i : ι) : ℝ := max (p i-r i) 0
noncomputable def fall (p r : ι → ℝ) (i : ι) : ℝ := max (r i-p i) 0

omit [Fintype ι] in
private theorem parts_exact (p r : ι → ℝ) (i : ι) :
    rise p r i-fall p r i = p i-r i ∧ rise p r i+fall p r i = |p i-r i| := by
  unfold rise fall
  by_cases h : r i ≤ p i
  · rw [max_eq_left (sub_nonneg.mpr h),
        max_eq_right (sub_nonpos.mpr h), abs_of_nonneg (sub_nonneg.mpr h)]
    exact ⟨sub_zero _,add_zero _⟩
  · have hh : p i ≤ r i := (lt_of_not_ge h).le
    rw [max_eq_right (sub_nonpos.mpr hh),max_eq_left (sub_nonneg.mpr hh),
      abs_of_nonpos (sub_nonpos.mpr hh)]
    constructor <;> ring

omit [Fintype ι] in
private theorem rise_nonneg (p r : ι → ℝ) (i : ι) : 0 ≤ rise p r i := le_max_right _ _
omit [Fintype ι] in
private theorem fall_nonneg (p r : ι → ℝ) (i : ι) : 0 ≤ fall p r i := le_max_right _ _

theorem variation_nonnegative (p r : ι → ℝ) : 0 ≤ variation p r :=
  div_nonneg (Finset.sum_nonneg fun i _ => abs_nonneg _) (by norm_num)

theorem signed_parts_equal_variation (p r : ι → ℝ) (mass : ∑ i, p i = ∑ i, r i) :
    (∑ i, rise p r i) = variation p r ∧ (∑ i, fall p r i) = variation p r := by
  have d : (∑ i, rise p r i) - (∑ i, fall p r i) = 0 := by
    rw [← Finset.sum_sub_distrib]
    simp only [(parts_exact p r _).1,Finset.sum_sub_distrib,mass,sub_self]
  have s : (∑ i, rise p r i) + (∑ i, fall p r i) = 2*variation p r := by
    unfold variation
    rw [← Finset.sum_add_distrib]
    simp only [(parts_exact p r _).2]
    ring
  exact ⟨by linarith only [d,s],by linarith only [d,s]⟩

theorem affine_moment_cancellation (p r : ι → ℝ) (k : ι → X) (v : ι → V)
    (C : X →ₗ[ℝ] V) (c : V)
    (mass : ∑ i, p i = ∑ i, r i) (moments : write p k = write r k) :
    write p v-write r v =
      write p (fun i => v i-c-C (k i))-write r (fun i => v i-c-C (k i)) := by
  have split (a : ι → ℝ) :
      write a (fun i => v i-c-C (k i)) =
        write a v-(∑ i, a i) • c-C (write a k) := by
    unfold write
    simp only [smul_sub,Finset.sum_sub_distrib,← Finset.sum_smul,map_sum,map_smul]
  rw [split,split,mass,moments]
  abel

theorem affine_payloads_identical (p r : ι → ℝ) (k : ι → X) (C : X →ₗ[ℝ] V) (c : V)
    (mass : ∑ i, p i = ∑ i, r i) (moments : write p k = write r k) :
    write p (fun i => c+C (k i)) = write r (fun i => c+C (k i)) := by
  have split (a : ι → ℝ) : write a (fun i => c+C (k i)) =
      (∑ i, a i) • c+C (write a k) := by
    unfold write
    simp only [smul_add,Finset.sum_add_distrib,← Finset.sum_smul,map_sum,map_smul]
  rw [split,split,mass,moments]

/-- The unnormalized product coupling has the exact signed value moment. -/
theorem equal_mass_product_coupling (a b : ι → ℝ) (v : ι → V) (T : ℝ)
    (ha : ∑ i, a i = T) (hb : ∑ i, b i = T) :
    (∑ i, ∑ j, (a i*b j) • (v i-v j)) = T • (write a v-write b v) := by
  have left : (∑ i, ∑ j, (a i*b j) • v i) = T • write a v := by
    unfold write
    calc
      _ = ∑ i, T • (a i • v i) := by
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [← Finset.sum_smul,← Finset.mul_sum,hb,smul_smul,mul_comm T (a i)]
      _ = _ := Finset.smul_sum.symm
  have right : (∑ i, ∑ j, (a i*b j) • v j) = T • write b v := by
    unfold write
    rw [Finset.sum_comm]
    calc
      _ = ∑ j, T • (b j • v j) := by
        refine Finset.sum_congr rfl fun j _ => ?_
        rw [← Finset.sum_smul,← Finset.sum_mul,ha,smul_smul]
      _ = _ := Finset.smul_sum.symm
  rw [smul_sub,← left,← right]
  simp only [smul_sub,Finset.sum_sub_distrib]

private theorem split_write_difference (p r : ι → ℝ) (v : ι → V) :
    write p v-write r v = write (rise p r) v-write (fall p r) v := by
  unfold write
  rw [← Finset.sum_sub_distrib,← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl fun i _ => by rw [← sub_smul,← sub_smul,(parts_exact p r i).1]

theorem diameter_transmission_bound (p r : ι → ℝ) (v : ι → V) (D : ℝ)
    (mass : ∑ i, p i = ∑ i, r i)
    (diameter : ∀ i j, ‖v i-v j‖ ≤ D) : ‖write p v-write r v‖ ≤ D*variation p r := by
  let T := variation p r
  have hT : 0 ≤ T := variation_nonnegative p r
  have ⟨pa, pb⟩ := signed_parts_equal_variation p r mass
  have sumIdentity : (∑ i, ∑ j, (rise p r i*fall p r j) • (v i-v j)) = T • (write p v-write r v) := by
    rw [split_write_difference]
    exact equal_mass_product_coupling _ _ v T pa pb
  by_cases zero : T = 0
  · have zeroA (i : ι) : rise p r i = 0 := by
      have za : ∑ i, rise p r i = 0 := pa.trans zero
      exact (Finset.sum_eq_zero_iff_of_nonneg (fun i _ => rise_nonneg p r i)).1 za i (Finset.mem_univ i)
    have zeroB (i : ι) : fall p r i = 0 := by
      have zb : ∑ i, fall p r i = 0 := pb.trans zero
      exact (Finset.sum_eq_zero_iff_of_nonneg (fun i _ => fall_nonneg p r i)).1 zb i (Finset.mem_univ i)
    rw [split_write_difference]
    change ‖write (rise p r) v-write (fall p r) v‖ ≤ D*T
    simp only [write,zeroA,zeroB,zero_smul,Finset.sum_const_zero,sub_self,norm_zero,zero,mul_zero,le_refl]
  · have positive : 0 < T := lt_of_le_of_ne hT (fun e => zero e.symm)
    have normBound : T*‖write p v-write r v‖ ≤ T*(D*T) := by
      calc
        _ = ‖T • (write p v-write r v)‖ := by rw [norm_smul,Real.norm_of_nonneg hT]
        _ = ‖∑ i, ∑ j, (rise p r i*fall p r j) • (v i-v j)‖ := by rw [sumIdentity]
        _ ≤ ∑ i, ∑ j, (rise p r i*fall p r j) * D := by
          refine (norm_sum_le _ _).trans (Finset.sum_le_sum fun i _ =>
            (norm_sum_le _ _).trans (Finset.sum_le_sum fun j _ => ?_))
          have posWeight := mul_nonneg (rise_nonneg p r i) (fall_nonneg p r j)
          rw [norm_smul,Real.norm_of_nonneg posWeight]
          exact mul_le_mul_of_nonneg_left (diameter i j) posWeight
        _ = _ := by
          simp only [← Finset.sum_mul,← Finset.mul_sum,pa,pb]
          ring
    exact (mul_le_mul_iff_right₀ positive).1 normBound

theorem moment_residual_transmission (p r : ι → ℝ) (k : ι → X) (v : ι → V)
    (C : X →ₗ[ℝ] V) (c : V) (D : ℝ)
    (mass : ∑ i, p i = ∑ i, r i) (moments : write p k = write r k)
    (diameter : ∀ i j, ‖(v i-c-C (k i))-(v j-c-C (k j))‖ ≤ D) :
    ‖write p v-write r v‖ ≤ D*variation p r := by
  rw [affine_moment_cancellation p r k v C c mass moments]
  exact diameter_transmission_bound _ _ _ D mass diameter

/-- The diameter constant is attained by two strictly positive unit-mass rows. -/
theorem two_site_sharpness (u : V) :
    let p : Bool → ℝ := fun i => if i then 3/4 else 1/4
    let r : Bool → ℝ := fun i => if i then 1/4 else 3/4
    let v : Bool → V := fun i => if i then u else 0
    (∀ i, 0 < p i ∧ 0 < r i) ∧ (∑ i, p i) = 1 ∧ (∑ i, r i) = 1 ∧
    write p (fun _ => (1 : ℝ)) = write r (fun _ => (1 : ℝ)) ∧
    (∀ i j, ‖v i-v j‖ ≤ ‖u‖) ∧
    ‖write p v-write r v‖ = ‖u‖*variation p r := by
  dsimp only
  refine ⟨?_,?_,?_,?_,?_,?_⟩
  · intro i
    cases i <;> norm_num
  · norm_num [Fintype.sum_bool]
  · norm_num [Fintype.sum_bool]
  · norm_num [write,Fintype.sum_bool]
  · intro i j
    cases i <;> cases j <;> simp [norm_neg]
  · have hu : (3/4 : ℝ) • u - (1/4 : ℝ) • u = (1/2 : ℝ) • u := by module
    norm_num [write,variation,Fintype.sum_bool,hu,norm_smul,Real.norm_eq_abs]
    rw [abs_of_nonneg (by norm_num : (0:ℝ) ≤ 1/2)]
    exact mul_comm _ _

end KAM.FiniteMomentWrite
