import WeightedMidpoint
import Mathlib.Tactic.Abel

/-! A weighted stencil cancels its common tangent, leaving only a quadratic bound. -/
namespace WeightedMidpoint
open Finset Set
open scoped BigOperators

private theorem upper_taylor {g g' : ℝ → ℝ} {d K : ℝ}
    (hc : ContinuousOn g (Set.Icc (0 : ℝ) 1))
    (hd : ∀ t ∈ Set.Ioo (0 : ℝ) 1, HasDerivAt g (g' t) t)
    (hB : ∀ t ∈ Set.Ioo (0 : ℝ) 1, g' t - d ≤ K * t) :
    g 1 - g 0 - d ≤ K / 2 := by
  let f : ℝ → ℝ := fun t => (K / 2) * t^2 - g t + d * t
  have hcts : ContinuousOn f (Set.Icc (0 : ℝ) 1) :=
    ((continuous_const.mul (continuous_id.pow 2)).continuousOn.sub hc).add
      (continuous_const.mul continuous_id).continuousOn
  have hderiv : ∀ t ∈ Set.Ioo (0 : ℝ) 1, HasDerivAt f (K*t - g' t + d) t := by
    intro t ht
    have hq : HasDerivAt (fun v : ℝ => (K/2) * v^2) (K*t) t := by
      convert (hasDerivAt_pow 2 t).const_mul (K/2) using 1
      norm_num
      ring
    have hl : HasDerivAt (fun v : ℝ => d*v) d t := by
      simpa using (hasDerivAt_id t).const_mul d
    exact (hq.sub (hd t ht)).add hl
  have hmono : MonotoneOn f (Set.Icc (0 : ℝ) 1) := by
    apply monotoneOn_of_deriv_nonneg (convex_Icc (0 : ℝ) 1) hcts
    · rw [interior_Icc]
      exact fun t ht => (hderiv t ht).differentiableAt.differentiableWithinAt
    · rw [interior_Icc]
      intro t ht
      rw [(hderiv t ht).deriv]
      linarith [hB t ht]
  have h01 : f 0 ≤ f 1 := hmono (by norm_num) (by norm_num) zero_le_one
  dsimp [f] at h01
  norm_num at h01
  linarith

/-- Sharp one-sided Taylor bound on a unit parameter interval. -/
theorem one_sided_taylor {g g' : ℝ → ℝ} {d K : ℝ}
    (hc : ContinuousOn g (Set.Icc (0 : ℝ) 1))
    (hd : ∀ t ∈ Set.Ioo (0 : ℝ) 1, HasDerivAt g (g' t) t)
    (hB : ∀ t ∈ Set.Ioo (0 : ℝ) 1, |g' t - d| ≤ K * t) :
    |g 1 - g 0 - d| ≤ K / 2 := by
  have hu := upper_taylor hc hd (fun t ht => (abs_le.mp (hB t ht)).2)
  have hl := upper_taylor (g := fun t => -g t) (g' := fun t => -g' t) (d := -d)
    hc.neg (fun t ht => (hd t ht).neg) (fun t ht => by
      linarith [(abs_le.mp (hB t ht)).1])
  exact abs_le.mpr ⟨by linarith, hu⟩

/-- An exact barycenter cancels the tangent and aggregates pointwise remainder bounds. -/
theorem weighted_taylor_bound {I E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (s : Finset I) (w : I → ℝ) (x : I → E) (m : E) (f : E → ℝ) (L : E →ₗ[ℝ] ℝ) (κ : ℝ)
    (hw : ∑ i ∈ s, w i = 1) (hm : ∑ i ∈ s, w i • x i = m)
    (hp : ∀ i ∈ s, 0 ≤ w i)
    (hB : ∀ i ∈ s, |f (x i) - (f m + L (x i - m))| ≤ κ / 2 * ‖x i - m‖^2) :
    |(∑ i ∈ s, w i * f (x i)) - f m| ≤ κ / 2 * ∑ i ∈ s, w i * ‖x i - m‖^2 := by
  have hl : (∑ i ∈ s, w i * (f m + L (x i - m))) = f m := by
    calc
      _ = ∑ i ∈ s, w i * (L (x i) + (f m - L m)) := by
        apply sum_congr rfl
        intro i _
        rw [map_sub]
        ring
      _ = L m + (f m - L m) := affine_mean s w x m L (f m - L m) hw hm
      _ = f m := by ring
  have hsplit : (∑ i ∈ s, w i * f (x i)) - f m =
      ∑ i ∈ s, w i * (f (x i) - (f m + L (x i - m))) := by
    simp_rw [mul_sub, sum_sub_distrib, hl]
  rw [hsplit, mul_sum]
  refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum ?_)
  intro i hi
  rw [abs_mul, abs_of_nonneg (hp i hi), ← mul_assoc, mul_comm (κ / 2), mul_assoc]
  exact mul_le_mul_of_nonneg_left (hB i hi) (hp i hi)

/-- A derivative Lipschitz from the common midpoint on each stencil segment suffices. -/
theorem weighted_fderiv_bound {I E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (s : Finset I) (w : I → ℝ) (x : I → E) (m : E) (f : E → ℝ)
    (D : E → E →L[ℝ] ℝ) (κ : ℝ)
    (hw : ∑ i ∈ s, w i = 1) (hm : ∑ i ∈ s, w i • x i = m)
    (hp : ∀ i ∈ s, 0 ≤ w i)
    (hc : ∀ i ∈ s, ContinuousOn (fun t : ℝ => f (m + t • (x i - m))) (Set.Icc (0 : ℝ) 1))
    (hd : ∀ i ∈ s, ∀ t ∈ Set.Ioo (0 : ℝ) 1,
      HasFDerivAt f (D (m + t • (x i - m))) (m + t • (x i - m)))
    (hκ : ∀ i ∈ s, ∀ t ∈ Set.Ioo (0 : ℝ) 1,
      ‖D (m + t • (x i - m)) - D m‖ ≤ κ * ‖t • (x i - m)‖) :
    |(∑ i ∈ s, w i * f (x i)) - f m| ≤ κ / 2 * ∑ i ∈ s, w i * ‖x i - m‖^2 := by
  apply weighted_taylor_bound s w x m f (D m).toLinearMap κ hw hm hp
  intro i hi
  let e := x i - m
  let g : ℝ → ℝ := fun t => f (m + t • e)
  let g' : ℝ → ℝ := fun t => D (m + t • e) e
  have hderiv : ∀ t ∈ Set.Ioo (0 : ℝ) 1, HasDerivAt g (g' t) t := by
    intro t ht
    have hline : HasDerivAt (fun v : ℝ => m + v • e) e t := by
      simpa only [id_eq, one_smul] using ((hasDerivAt_id t).smul_const e).const_add m
    exact (hd i hi t ht).comp_hasDerivAt t hline
  have hb : ∀ t ∈ Set.Ioo (0 : ℝ) 1, |g' t - D m e| ≤ (κ*‖e‖^2)*t := by
    intro t ht
    have ht0 := ht.1.le
    calc
      _ = ‖(D (m + t • e) - D m) e‖ := by
        rw [ContinuousLinearMap.sub_apply, Real.norm_eq_abs]
      _ ≤ ‖D (m + t • e) - D m‖ * ‖e‖ := ContinuousLinearMap.le_opNorm _ _
      _ ≤ (κ * ‖t • e‖) * ‖e‖ := mul_le_mul_of_nonneg_right (hκ i hi t ht) (norm_nonneg e)
      _ = _ := by rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg ht0]; ring
  have result := one_sided_taylor (hc i hi) hderiv hb
  have h1 : m + (x i - m) = x i := by abel
  simp only [e, one_smul, zero_smul, add_zero, h1] at result
  change |f (x i) - (f m + D m (x i - m))| ≤ κ / 2 * ‖x i - m‖^2
  rw [show f (x i) - (f m + D m (x i - m)) = f (x i) - f m - D m (x i - m) by ring,
      show κ / 2 * ‖x i - m‖^2 = κ * ‖x i - m‖^2 / 2 by ring]
  exact result

/-- The quadratic error constant is attained at any exact scalar weighted mean. -/
theorem weighted_quadratic_sharp {I : Type*} (s : Finset I) (w x : I → ℝ)
    (m κ b c : ℝ) (hw : ∑ i ∈ s, w i = 1) (hm : ∑ i ∈ s, w i * x i = m) :
    let g : ℝ → ℝ := fun y => κ / 2 * y^2 + b * y + c
    (∑ i ∈ s, w i * g (x i)) - g m = κ / 2 * ∑ i ∈ s, w i * (x i - m)^2 := by
  dsimp only
  have hsplit : (∑ i ∈ s, w i * (x i - m)^2) = (∑ i ∈ s, w i * (x i)^2) - m^2 := by
    have hpoint : ∀ i, w i * (x i - m)^2 =
        w i * (x i)^2 + (-2*m) * (w i * x i) + w i * m^2 := by
      intro i
      ring
    simp_rw [hpoint, sum_add_distrib, ← mul_sum, ← sum_mul, hw, hm, one_mul]
    ring
  simp_rw [mul_add, sum_add_distrib, mul_left_comm (w _) (_ / 2), mul_left_comm (w _) b,
    ← mul_sum, ← sum_mul, hm, hw, one_mul, hsplit]
  ring

end WeightedMidpoint
