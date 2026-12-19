import Bernoulli

noncomputable section
namespace Gain

/-- Compare on the unit interval by integrating a derivative inequality. -/
theorem compare (f g df dg : ℝ → ℝ)
    (hf : ∀ x, HasDerivAt f (df x) x) (hg : ∀ x, HasDerivAt g (dg x) x)
    (hz : f 0 ≤ g 0) (hb : ∀ x ∈ Set.Icc (0 : ℝ) 1, df x ≤ dg x) :
    ∀ x ∈ Set.Icc (0 : ℝ) 1, f x ≤ g x := by
  intro x hx
  have hcf : Continuous f := continuous_iff_continuousAt.mpr fun y => (hf y).continuousAt
  have hcg : Continuous g := continuous_iff_continuousAt.mpr fun y => (hg y).continuousAt
  exact image_le_of_deriv_right_le_deriv_boundary (f' := df) (B' := dg) hcf.continuousOn
    (fun y _ => (hf y).hasDerivWithinAt) hz hcg.continuousOn
    (fun y _ => (hg y).hasDerivWithinAt) (fun y hy => hb y (Set.Ico_subset_Icc_self hy)) hx

theorem quadratic_upper (f df ddf : ℝ → ℝ) (C : ℝ)
    (hf : ∀ x, HasDerivAt f (df x) x) (hd : ∀ x, HasDerivAt df (ddf x) x)
    (hb : ∀ x ∈ Set.Icc (0 : ℝ) 1, ddf x ≤ C) :
    f 1 ≤ f 0 + df 0 + C / 2 := by
  let dg := fun x => df 0 + x * C
  let g := fun x => f 0 + x * df 0 + x ^ 2 * C / 2
  have hdd (x : ℝ) : HasDerivAt dg C x := by
    simpa only [one_mul] using (((hasDerivAt_id' x).mul_const C).const_add (df 0))
  have hg (x : ℝ) : HasDerivAt g (dg x) x := by
    have h := (((hasDerivAt_id' x).mul_const (df 0)).const_add (f 0)).fun_add
      ((((hasDerivAt_id' x).fun_pow 2).mul_const C).div_const 2)
    convert h using 1
    simp only [dg]
    norm_num
    ring
  have hfirst := compare df dg ddf (fun _ => C) hd hdd (by simp [dg]) hb
  have hfinal := compare f g df dg hf hg (by simp [g]) hfirst 1 ⟨zero_le_one, le_rfl⟩
  simpa [g] using hfinal

theorem soft_upper (z d : ℝ) :
    soft (z + d) ≤ soft z + prob z * d + d ^ 2 / 8 := by
  let a := fun x => z + x * d
  let f := fun x => soft (a x)
  let df := fun x => prob (a x) * d
  let ddf := fun x => prob (a x) * (1 - prob (a x)) * d * d
  have ha (x : ℝ) : HasDerivAt a d x := by
    simpa only [one_mul] using (((hasDerivAt_id' x).mul_const d).const_add z)
  have hf (x : ℝ) : HasDerivAt f (df x) x := (soft_derivative (a x)).comp x (ha x)
  have hd (x : ℝ) : HasDerivAt df (ddf x) x :=
    ((prob_derivative (a x)).comp x (ha x)).mul_const d
  have hbound (x : ℝ) (_ : x ∈ Set.Icc (0 : ℝ) 1) : ddf x ≤ d ^ 2 / 4 := by
    have h := mul_le_mul_of_nonneg_right (curvature_bound (a x)).2 (sq_nonneg d)
    unfold ddf
    linarith
  have h := quadratic_upper f df ddf _ hf hd hbound
  simp only [f, a, df, one_mul, zero_mul, add_zero] at h
  linarith

theorem kl_as_remainder (z d : ℝ) :
    kl (prob z) (prob (z + d)) = soft (z + d) - soft z - prob z * d := by
  rw [kl_ce _ (interior _).1 (interior _).2, ce_formula, ce_formula]
  ring

theorem kl_bound (z d : ℝ) :
    0 ≤ kl (prob z) (prob (z + d)) ∧ kl (prob z) (prob (z + d)) ≤ d ^ 2 / 8 := by
  constructor
  · exact kl_nonnegative (interior _).1.le (interior _).2.le (interior _).1 (interior _).2
  · rw [kl_as_remainder]
    linarith [soft_upper z d]

theorem kl_exact_zero (z d : ℝ) :
    kl (prob z) (prob (z + d)) = 0 ↔ d = 0 := by
  rw [kl_zero (interior _).1.le (interior _).2.le (interior _).1 (interior _).2,
    prob_injective.eq_iff]
  constructor <;> intro h <;> linarith

#print axioms compare
#print axioms quadratic_upper
#print axioms soft_upper
#print axioms kl_as_remainder
#print axioms kl_bound
#print axioms kl_exact_zero

end Gain
