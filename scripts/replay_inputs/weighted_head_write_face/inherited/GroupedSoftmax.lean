import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Analysis.Normed.Module.Basic
import Mathlib.Tactic.Abel
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

namespace KAM.ExposedKeyWrite

variable {G I V : Type*} [Fintype G]
variable [AddCommGroup V] [Module ℝ V]

noncomputable def scoreMass (w s : G → ℝ) (g : G) : ℝ := w g*Real.exp (s g)

noncomputable def normalizer (w s : G → ℝ) : ℝ := ∑ g, scoreMass w s g

noncomputable def probability (w s : G → ℝ) (g : G) : ℝ := scoreMass w s g/normalizer w s

noncomputable def write (w s : G → ℝ) (payload : G → V) : V :=
  ∑ g, probability w s g • payload g

theorem positive_normalizer [Nonempty G] (w s : G → ℝ) (positive : ∀ g, 0 < w g) :
    0 < normalizer w s :=
  Finset.sum_pos (fun g _ => mul_pos (positive g) (Real.exp_pos _)) Finset.univ_nonempty

theorem positive_probability [Nonempty G] (w s : G → ℝ) (positive : ∀ g, 0 < w g) (g : G) :
    0 < probability w s g :=
  div_pos (mul_pos (positive g) (Real.exp_pos _)) (positive_normalizer w s positive)

theorem sum_probability [Nonempty G] (w s : G → ℝ) (positive : ∀ g, 0 < w g) :
    ∑ g, probability w s g = 1 := by
  simp only [probability,← Finset.sum_div]
  exact div_self (positive_normalizer w s positive).ne'

/-- A maximizer of the unweighted key score retains at least its stock base-mass share. -/
theorem maximizing_score_mass_floor (w s : G → ℝ) (positive : ∀ g, 0 < w g) (g : G)
    (maximum : ∀ j, s j ≤ s g) : w g/(∑ j, w j) ≤ probability w s g := by
  letI : Nonempty G := ⟨g⟩
  have total : 0 < ∑ j, w j := Finset.sum_pos (fun j _ => positive j) Finset.univ_nonempty
  have bound : normalizer w s ≤ (∑ j, w j)*Real.exp (s g) := by
    rw [Finset.sum_mul]
    exact Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr (maximum j))
      (positive j).le
  apply (div_le_div_iff₀ total (positive_normalizer w s positive)).mpr
  calc
    _ ≤ w g*((∑ j, w j)*Real.exp (s g)) := mul_le_mul_of_nonneg_left bound (positive g).le
    _ = _ := by unfold scoreMass; ring

section DuplicateGroups

variable [Fintype I] [DecidableEq G]

noncomputable def baseGroupMass (group : I → G) (w : I → ℝ) (g : G) : ℝ :=
  ∑ i ∈ Finset.univ.filter (fun i => group i = g), w i

noncomputable def groupValue (group : I → G) (w : I → ℝ) (values : I → V) (g : G) : V :=
  (baseGroupMass group w g)⁻¹ •
    (∑ i ∈ Finset.univ.filter (fun i => group i = g), w i • values i)

theorem grouped_normalizer (group : I → G) (w : I → ℝ) (s : G → ℝ) :
    normalizer w (s ∘ group) = normalizer (baseGroupMass group w) s := by
  unfold normalizer
  rw [← Finset.sum_fiberwise Finset.univ group]
  refine Finset.sum_congr rfl fun g _ => ?_
  rw [scoreMass,baseGroupMass,Finset.sum_mul]
  refine Finset.sum_congr rfl fun i hi => ?_
  simp only [scoreMass,Function.comp_apply,(Finset.mem_filter.mp hi).2]

/-- In each duplicate-key group the softmax shares are proportional to the fixed base weights. -/
theorem duplicate_key_value_compression (group : I → G) (w : I → ℝ) (s : G → ℝ) (v : I → V)
    (positiveGroup : ∀ g, 0 < baseGroupMass group w g) :
    write w (s ∘ group) v = write (baseGroupMass group w) s (groupValue group w v) := by
  rw [write,← Finset.sum_fiberwise Finset.univ group]
  apply Finset.sum_congr rfl
  intro g _
  let W := baseGroupMass group w g
  let Z := normalizer (baseGroupMass group w) s
  have cancel : (W*Real.exp (s g)/Z)*W⁻¹ = Real.exp (s g)/Z := by
    letI : Nonempty G := ⟨g⟩
    have hW : W ≠ 0 := (positiveGroup g).ne'
    have hZ : Z ≠ 0 := (positive_normalizer (baseGroupMass group w) s positiveGroup).ne'
    field_simp [hW,hZ]
  rw [groupValue,smul_smul]
  change (∑ i ∈ Finset.univ.filter (fun i => group i = g),
      probability w (s ∘ group) i • v i) =
    ((W*Real.exp (s g)/Z)*W⁻¹) • (∑ i ∈ Finset.univ.filter (fun i => group i = g), w i • v i)
  rw [cancel,Finset.smul_sum]
  apply Finset.sum_congr rfl
  intro i hi
  rw [smul_smul,probability,scoreMass,grouped_normalizer]
  rw [Function.comp_apply,(Finset.mem_filter.mp hi).2]
  congr 1
  change w i*Real.exp (s g)/Z = (Real.exp (s g)/Z)*w i
  ring

end DuplicateGroups

section ScalarWitness

noncomputable def baseDeficit (w payoff : G → ℝ) (m : ℝ) (g : G) : ℝ :=
  (m-payoff g)*(w g/(∑ j,w j))

noncomputable def exposedDeficit (w payoff : G → ℝ) (m : ℝ) (E : Finset G) (hE : E.Nonempty) : ℝ := by
  classical
  exact (E.image (baseDeficit w payoff m)).min' (Finset.image_nonempty.mpr hE)

/-- A covered maximum-score group costs at least the least exposed base-weighted payoff deficit. -/
theorem exposed_scalar_write_upper (w s payoff : G → ℝ) (positive : ∀ g, 0 < w g)
    (m : ℝ) (upper : ∀ g, payoff g ≤ m) (E : Finset G) (hE : E.Nonempty)
    (covered : ∃ g ∈ E, ∀ j, s j ≤ s g) :
    write w s payoff ≤ m-exposedDeficit w payoff m E hE := by
  classical
  obtain ⟨g, membership, maximum⟩ := covered
  letI : Nonempty G := ⟨g⟩
  have nonneg (j : G) : 0 ≤ probability w s j*(m-payoff j) :=
    mul_nonneg (positive_probability w s positive j).le (sub_nonneg.mpr (upper j))
  have pick : probability w s g*(m-payoff g) ≤ ∑ j, probability w s j*(m-payoff j) :=
    Finset.single_le_sum (fun j _ => nonneg j) (Finset.mem_univ g)
  have hshare := maximizing_score_mass_floor w s positive g maximum
  have bound : baseDeficit w payoff m g ≤ probability w s g*(m-payoff g) := by
    unfold baseDeficit
    rw [mul_comm (m-payoff g)]
    exact mul_le_mul_of_nonneg_right hshare (sub_nonneg.mpr (upper g))
  have floor : exposedDeficit w payoff m E hE ≤ baseDeficit w payoff m g := by
    unfold exposedDeficit
    exact Finset.min'_le _ _ (Finset.mem_image_of_mem _ membership)
  have val : (∑ j, probability w s j*(m-payoff j)) = m-write w s payoff := by
    unfold write
    simp only [smul_eq_mul,mul_sub,Finset.sum_sub_distrib,← Finset.sum_mul,sum_probability w s positive,one_mul]
  rw [val] at pick
  linarith only [floor.trans (bound.trans pick)]

theorem exposed_deficit_strict (w payoff : G → ℝ) (positive : ∀ g, 0 < w g)
    (m : ℝ) (E : Finset G) (hE : E.Nonempty) (strict : ∀ g ∈ E, payoff g < m) :
    0 < exposedDeficit w payoff m E hE := by
  classical
  have member : exposedDeficit w payoff m E hE ∈ E.image (baseDeficit w payoff m) :=
    Finset.min'_mem _ (Finset.image_nonempty.mpr hE)
  obtain ⟨g,hg,value⟩ := Finset.mem_image.mp member
  letI : Nonempty G := ⟨g⟩
  rw [← value]
  have tot : 0 < ∑ j, w j := Finset.sum_pos (fun j _ => positive j) Finset.univ_nonempty
  exact mul_pos (sub_pos.mpr (strict g hg)) (div_pos (positive g) tot)

theorem scalarized_write (w s : G → ℝ) (v : G → V) (a : V →ₗ[ℝ] ℝ) :
    a (write w s v) = write w s (fun g => a (v g)) := by
  unfold write
  simp only [map_sum,map_smul]

theorem exposed_value_write_upper (w s : G → ℝ) (v : G → V) (a : V →ₗ[ℝ] ℝ)
    (positive : ∀ g, 0 < w g) (m : ℝ) (upper : ∀ g, a (v g) ≤ m)
    (E : Finset G) (hE : E.Nonempty) (covered : ∃ g ∈ E, ∀ j, s j ≤ s g) :
    a (write w s v) ≤ m-exposedDeficit w (fun g => a (v g)) m E hE := by
  rw [scalarized_write]
  exact exposed_scalar_write_upper w s _ positive m upper E hE covered

end ScalarWitness

end KAM.ExposedKeyWrite
