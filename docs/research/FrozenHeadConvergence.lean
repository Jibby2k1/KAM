import Mathlib.Analysis.InnerProductSpace.LinearMap
import Mathlib.Analysis.Convex.Deriv
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
### Exact full-batch descent on a frozen finite representation

The parameters are a single trainable linear head in a real inner-product space.
The initial inequalities describe smooth convex descent. The intended loss is
a sum of logistic cross-entropy terms on fixed signed feature vectors.
-/

namespace KAM.FrozenHeadConvergence

open scoped BigOperators InnerProductSpace

section Smooth

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

def supportingModel (loss : E → ℝ) (grad : E → E) : Prop :=
  ∀ x y, loss x + ⟪grad x, y - x⟫_ℝ ≤ loss y

def quadraticModel (loss : E → ℝ) (grad : E → E) (L : ℝ) : Prop :=
  ∀ x d, loss (x + d) ≤ loss x + ⟪grad x, d⟫_ℝ + (L / 2) * ‖d‖ ^ 2

theorem next_loss_upper (loss : E → ℝ) (grad : E → E) (L η : ℝ) (x : E)
    (positive : 0 < η) (small : L * η ≤ 1) (upper : quadraticModel loss grad L) :
    loss (x + (-η) • grad x) ≤ loss x - η / 2 * ‖grad x‖ ^ 2 := by
  have h := upper x ((-η) • grad x)
  rw [real_inner_smul_right, real_inner_self_eq_norm_sq,
    norm_smul, Real.norm_eq_abs, abs_neg, abs_of_pos positive] at h
  have scale := mul_le_mul_of_nonneg_right small
    (show 0 ≤ η * ‖grad x‖ ^ 2 by positivity)
  nlinarith

theorem distance_reduction (x z g : E) (η : ℝ) :
    ‖x - z‖ ^ 2 - ‖x + (-η) • g - z‖ ^ 2 =
      2 * η * ⟪g, x - z⟫_ℝ - η ^ 2 * ‖g‖ ^ 2 := by
  have rearrange : x + (-η) • g - z = (x-z) - η • g := by
    rw [neg_smul]
    abel
  rw [rearrange, norm_sub_sq_real (x-z) (η • g), real_inner_smul_right, real_inner_comm (x-z) g,
    norm_smul, Real.norm_eq_abs, mul_pow, sq_abs]
  ring

theorem one_step_regret_bound (loss : E → ℝ) (grad : E → E) (L η : ℝ) (x z : E)
    (positive : 0 < η) (small : L * η ≤ 1)
    (lower : supportingModel loss grad) (upper : quadraticModel loss grad L) :
    2 * η * (loss (x + (-η) • grad x) - loss z) ≤
      ‖x-z‖ ^ 2 - ‖x + (-η) • grad x - z‖ ^ 2 := by
  have convex := lower x z
  have sign : ⟪grad x, z - x⟫_ℝ = -⟪grad x, x - z⟫_ℝ := by
    rw [← neg_sub, inner_neg_right]
  rw [sign] at convex
  have extra := next_loss_upper loss grad L η x positive small upper
  have scaled := mul_le_mul_of_nonneg_left
    (show loss (x+(-η) • grad x)-loss z ≤
      ⟪grad x, x-z⟫_ℝ - η / 2 * ‖grad x‖ ^ 2 by linarith) (by linarith : 0 ≤ 2*η)
  rw [distance_reduction]
  nlinarith

/-- The last iterate is no worse than its preceding iterates and has a telescoping regret bound. -/
theorem last_iterate_regret (loss : E → ℝ) (grad : E → E) (L η : ℝ) (z : E)
    (positive : 0 < η) (small : L * η ≤ 1)
    (lower : supportingModel loss grad) (upper : quadraticModel loss grad L)
    (x : ℕ → E) (step : ∀ n, x (n+1) = x n + (-η) • grad (x n)) :
    ∀ n : ℕ, 2 * η * (n : ℝ) * (loss (x n)-loss z) ≤
      ‖x 0-z‖ ^ 2 - ‖x n-z‖ ^ 2 := by
  intro n
  induction n with
  | zero => simp
  | succ n ih =>
      have descent := next_loss_upper loss grad L η (x n) positive small upper
      have mono : loss (x (n+1)) ≤ loss (x n) := by
        rw [step]
        exact descent.trans (sub_le_self _ (by positivity))
      have scaled := mul_le_mul_of_nonneg_left
        (sub_le_sub_right mono (loss z)) (show 0 ≤ 2*η*(n : ℝ) by positivity)
      have next := one_step_regret_bound loss grad L η (x n) z positive small lower upper
      rw [← step] at next
      push_cast
      nlinarith

theorem last_iterate_rate (loss : E → ℝ) (grad : E → E) (L η : ℝ) (z : E)
    (positive : 0 < η) (small : L * η ≤ 1) (lower : supportingModel loss grad)
    (upper : quadraticModel loss grad L) (x : ℕ → E)
    (step : ∀ n, x (n+1) = x n + (-η) • grad (x n)) (n : ℕ) (later : 0 < n) :
    loss (x n)-loss z ≤ ‖x 0-z‖ ^ 2 / (2 * η * n) := by
  have h := last_iterate_regret loss grad L η z positive small lower upper x step n
  have hp : 0 < (n : ℝ) := by exact_mod_cast later
  apply (le_div_iff₀ (by positivity : 0 < 2*η*(n : ℝ))).mpr
  nlinarith [sq_nonneg ‖x n-z‖]

end Smooth


section Logistic

noncomputable def logistic (x : ℝ) : ℝ := Real.log (1 + Real.exp (-x))

noncomputable def slopeAt (x : ℝ) : ℝ := -1 / (1 + Real.exp x)

noncomputable def curvatureAt (x : ℝ) : ℝ := Real.exp x / (1 + Real.exp x) ^ 2

theorem logistic_derivative (x : ℝ) : HasDerivAt logistic (slopeAt x) x := by
  have hneg := (hasDerivAt_id x).neg
  have hexp := (Real.hasDerivAt_exp (-x)).comp x hneg
  have hsum := hexp.const_add 1
  have hn : 1 + Real.exp (-x) ≠ 0 := (by positivity : 0 < 1 + Real.exp (-x)).ne'
  unfold logistic slopeAt
  convert (Real.hasDerivAt_log hn).comp x hsum using 1
  have hx : Real.exp x ≠ 0 := (Real.exp_pos x).ne'
  simp only [Real.exp_neg]
  field_simp [hx]
  ring

theorem slope_derivative (x : ℝ) : HasDerivAt slopeAt (curvatureAt x) x := by
  have hsum := (Real.hasDerivAt_exp x).const_add 1
  have hn : 1 + Real.exp x ≠ 0 := (by positivity : 0 < 1 + Real.exp x).ne'
  have h := (hsum.inv hn).neg
  convert h using 1
  · funext y
    simp [slopeAt, div_eq_mul_inv]
  · simp only [curvatureAt, neg_div, neg_neg]

theorem logistic_curvature_bounds (x : ℝ) : 0 ≤ curvatureAt x ∧ curvatureAt x ≤ 1/4 := by
  unfold curvatureAt
  refine ⟨by positivity, ?_⟩
  have positive : 0 < (1+Real.exp x)^2 := by positivity
  apply (div_le_iff₀ positive).mpr
  nlinarith [sq_nonneg (Real.exp x-1)]

theorem logistic_convex : ConvexOn ℝ Set.univ logistic := by
  apply convexOn_of_hasDerivWithinAt2_nonneg (f' := slopeAt) (f'' := curvatureAt) convex_univ
  · exact (continuous_iff_continuousAt.mpr (fun x => (logistic_derivative x).continuousAt)).continuousOn
  · exact fun x _ => (logistic_derivative x).hasDerivWithinAt
  · exact fun x _ => (slope_derivative x).hasDerivWithinAt
  · exact fun x _ => (logistic_curvature_bounds x).1

theorem tangent_to_convex (f : ℝ → ℝ) (x y d : ℝ) (convex : ConvexOn ℝ Set.univ f)
    (derivative : HasDerivAt f d x) :
    f x + d*(y-x) ≤ f y := by
  rcases lt_trichotomy x y with lt | eq | gt
  · have h := convex.le_slope_of_hasDerivAt (Set.mem_univ x) (Set.mem_univ y) lt derivative
    rw [slope_def_field] at h
    have h' := (le_div_iff₀ (sub_pos.mpr lt)).mp h
    linarith
  · subst y
    simp
  · have h := convex.slope_le_of_hasDerivAt (Set.mem_univ y) (Set.mem_univ x) gt derivative
    rw [slope_def_field] at h
    have h' := (div_le_iff₀ (sub_pos.mpr gt)).mp h
    linarith

theorem logistic_tangent_lower (x y : ℝ) :
    logistic x + slopeAt x*(y-x) ≤ logistic y :=
  tangent_to_convex logistic x y (slopeAt x) logistic_convex (logistic_derivative x)

theorem logistic_quadratic_upper (x y : ℝ) :
    logistic y ≤ logistic x + slopeAt x*(y-x) + (y-x)^2/8 := by
  let h := fun t : ℝ => t ^ 2 / 8 - logistic t
  let h' := fun t : ℝ => t / 4 - slopeAt t
  let h'' := fun t : ℝ => 1 / 4 - curvatureAt t
  have hd (t : ℝ) : HasDerivAt h (h' t) t := by
    have sq := (hasDerivAt_id t).pow 2
    have calcDeriv := (sq.div_const (8 : ℝ)).sub (logistic_derivative t)
    convert calcDeriv using 1
    simp [h']
    ring
  have hdd (t : ℝ) : HasDerivAt h' (h'' t) t := by
    have div := (hasDerivAt_id t).div_const (4 : ℝ)
    exact div.sub (slope_derivative t)
  have convex : ConvexOn ℝ Set.univ h := by
    apply convexOn_of_hasDerivWithinAt2_nonneg (f' := h') (f'' := h'') convex_univ
    · exact (continuous_iff_continuousAt.mpr (fun t => (hd t).continuousAt)).continuousOn
    · exact fun t _ => (hd t).hasDerivWithinAt
    · exact fun t _ => (hdd t).hasDerivWithinAt
    · intro t _
      exact sub_nonneg.mpr (logistic_curvature_bounds t).2
  have htan := tangent_to_convex h x y (h' x) convex (hd x)
  dsimp [h,h'] at htan
  nlinarith

end Logistic


section LinearHead

variable {E Case : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

noncomputable def panelLoss (panel : Finset Case) (feature : Case → E) (w : E) : ℝ :=
  ∑ i ∈ panel, logistic ⟪feature i, w⟫_ℝ

noncomputable def panelGrad (panel : Finset Case) (feature : Case → E) (w : E) : E :=
  ∑ i ∈ panel, slopeAt ⟪feature i, w⟫_ℝ • feature i

noncomputable def panelSmoothness (panel : Finset Case) (feature : Case → E) : ℝ :=
  (∑ i ∈ panel, ‖feature i‖ ^ 2) / 4

theorem panel_loss_has_derivative (panel : Finset Case) (feature : Case → E) (w : E) :
    HasFDerivAt (panelLoss panel feature) (innerSL ℝ (panelGrad panel feature w)) w := by
  have one (i : Case) :
      HasFDerivAt (fun v => logistic ⟪feature i,v⟫_ℝ)
        (slopeAt ⟪feature i,w⟫_ℝ • innerSL ℝ (feature i)) w :=
    (logistic_derivative ⟪feature i,w⟫_ℝ).comp_hasFDerivAt w (innerSL ℝ (feature i)).hasFDerivAt
  have total := HasFDerivAt.sum (u := panel) fun i _ => one i
  convert total using 1
  · funext v
    simp only [panelLoss, Finset.sum_apply]
  · ext v
    simp only [panelGrad, innerSL_apply, sum_inner, real_inner_smul_left,
      ContinuousLinearMap.sum_apply, ContinuousLinearMap.smul_apply, smul_eq_mul]

theorem panel_supporting_model (panel : Finset Case) (feature : Case → E) :
    supportingModel (panelLoss panel feature) (panelGrad panel feature) := by
  intro w z
  simp only [panelLoss, panelGrad, sum_inner, real_inner_smul_left]
  rw [← Finset.sum_add_distrib]
  apply Finset.sum_le_sum
  intro i _
  rw [inner_sub_right]
  exact logistic_tangent_lower _ _

theorem panel_quadratic_model (panel : Finset Case) (feature : Case → E) :
    quadraticModel (panelLoss panel feature) (panelGrad panel feature) (panelSmoothness panel feature) := by
  intro w d
  have step (i : Case) :
      logistic ⟪feature i, w+d⟫_ℝ ≤ logistic ⟪feature i, w⟫_ℝ +
        slopeAt ⟪feature i,w⟫_ℝ * ⟪feature i,d⟫_ℝ + ‖feature i‖^2*‖d‖^2/8 := by
    have scalar := logistic_quadratic_upper ⟪feature i,w⟫_ℝ (⟪feature i,w⟫_ℝ+⟪feature i,d⟫_ℝ)
    rw [inner_add_right]
    have square := mul_self_le_mul_self (abs_nonneg _) (abs_real_inner_le_norm (feature i) d)
    have bound : ⟪feature i,d⟫_ℝ ^ 2 ≤ ‖feature i‖^2*‖d‖^2 := by
      rw [← sq_abs ⟪feature i,d⟫_ℝ]
      nlinarith
    nlinarith only [scalar,bound]
  calc
    panelLoss panel feature (w+d) ≤
      ∑ i ∈ panel, (logistic ⟪feature i,w⟫_ℝ +
        slopeAt ⟪feature i,w⟫_ℝ * ⟪feature i,d⟫_ℝ + ‖feature i‖^2*‖d‖^2/8) := Finset.sum_le_sum (fun i _ => step i)
    _ = _ := by
      simp only [panelLoss, panelGrad, panelSmoothness, sum_inner, real_inner_smul_left, Finset.sum_add_distrib]
      simp only [div_eq_mul_inv, ← Finset.sum_mul]
      ring

/-- A trainable vector head on a frozen finite panel satisfies the exact comparator rate. -/
theorem frozen_head_rate (panel : Finset Case) (feature : Case → E) (η : ℝ) (z : E)
    (positive : 0 < η) (small : panelSmoothness panel feature * η ≤ 1)
    (w : ℕ → E) (step : ∀ n, w (n+1) = w n + (-η) • panelGrad panel feature (w n))
    (n : ℕ) (later : 0 < n) :
    panelLoss panel feature (w n) - panelLoss panel feature z ≤ ‖w 0-z‖^2/(2*η*n) :=
  last_iterate_rate (panelLoss panel feature) (panelGrad panel feature) (panelSmoothness panel feature) η z
    positive small (panel_supporting_model panel feature) (panel_quadratic_model panel feature) w step n later


theorem logistic_positive (x : ℝ) : 0 < logistic x := by
  unfold logistic
  exact Real.log_pos (by linarith [Real.exp_pos (-x)])

theorem logistic_antitone : Antitone logistic := by
  intro a b ordered
  unfold logistic
  apply Real.log_le_log (by positivity)
  exact add_le_add_left (Real.exp_le_exp.mpr (neg_le_neg ordered)) 1

theorem logistic_upper_inverse (x : ℝ) (nonneg : 0 ≤ x) : logistic x ≤ 1/(1+x) := by
  have h := Real.log_le_sub_one_of_pos (show 0 < 1+Real.exp (-x) by positivity)
  have hlog : logistic x ≤ Real.exp (-x) := by unfold logistic; linarith
  rw [Real.exp_neg, ← one_div] at hlog
  refine hlog.trans (one_div_le_one_div_of_le (by positivity) ?_)
  simpa only [add_comm] using Real.add_one_le_exp x

/-- A separating direction allows a finite comparator with arbitrarily small logistic loss. -/
theorem separable_comparator (panel : Finset Case) (feature : Case → E) (u : E) (γ ε : ℝ)
    (gap : 0 < γ) (eps : 0 < ε) (sep : ∀ i ∈ panel, γ ≤ ⟪feature i,u⟫_ℝ) :
    ∃ z : E, panelLoss panel feature z < ε := by
  let a : ℝ := ((panel.card : ℝ)+1)/(ε*γ)
  have ha : 0 < a := by dsimp [a]; positivity
  have compare (i : Case) (hi : i∈panel) : logistic ⟪feature i,a • u⟫_ℝ ≤ 1/(1+a*γ) := by
    apply (logistic_antitone ?_).trans (logistic_upper_inverse _ (by positivity))
    rw [real_inner_smul_right]
    exact mul_le_mul_of_nonneg_left (sep i hi) ha.le
  refine ⟨a • u, ?_⟩
  calc
    panelLoss panel feature (a • u) ≤ ∑ _i ∈ panel, 1/(1+a*γ) :=
      Finset.sum_le_sum compare
    _ = (panel.card : ℝ)/(1+a*γ) := by simp [div_eq_mul_inv]
    _ < ε := by
      apply (div_lt_iff₀ (by positivity : 0 < 1+a*γ)).mpr
      have product : ε*(a*γ) = (panel.card : ℝ)+1 := by
        dsimp [a]
        field_simp [eps.ne',gap.ne']
      linarith

theorem separable_head_eventual_loss (panel : Finset Case) (feature : Case → E)
    (u : E) (γ η : ℝ) (gap : 0 < γ) (positive : 0 < η) (small : panelSmoothness panel feature*η ≤ 1)
    (sep : ∀ i ∈ panel, γ ≤ ⟪feature i,u⟫_ℝ)
    (w : ℕ → E) (step : ∀ n, w (n+1) = w n + (-η) • panelGrad panel feature (w n)) :
    ∀ ε > 0, ∃ N : ℕ, ∀ n ≥ N, panelLoss panel feature (w n) < ε := by
  intro ε eps
  obtain ⟨z,hz⟩ := separable_comparator panel feature u γ (ε/2) gap (by positivity) sep
  obtain ⟨N,hN⟩ := exists_nat_gt (‖w 0-z‖^2/(η*ε))
  refine ⟨max N 1, ?_⟩
  intro n after
  have on : 0 < n := lt_of_lt_of_le Nat.zero_lt_one ((le_max_right N 1).trans after)
  have byN : N ≤ n := (le_max_left N 1).trans after
  have cast : (N : ℝ) ≤ n := by exact_mod_cast byN
  have earlier := (div_lt_iff₀ (by positivity : 0 < η*ε)).mp (hN.trans_le cast)
  have posn : 0 < (n : ℝ) := by exact_mod_cast on
  have decrease : ‖w 0-z‖^2/(2*η*n) < ε/2 := by
    apply (div_lt_iff₀ (by positivity : 0 < 2*η*(n : ℝ))).mpr
    nlinarith only [earlier]
  have rate := frozen_head_rate panel feature η z positive small w step n on
  linarith

/-- For separable frozen representations, every signed margin eventually exceeds any fixed level. -/
theorem separable_head_eventual_margins (panel : Finset Case) (feature : Case → E)
    (u : E) (γ η : ℝ) (gap : 0 < γ) (positive : 0 < η) (small : panelSmoothness panel feature*η ≤ 1)
    (sep : ∀ i ∈ panel, γ ≤ ⟪feature i,u⟫_ℝ)
    (w : ℕ → E) (step : ∀ n, w (n+1) = w n + (-η) • panelGrad panel feature (w n)) :
    ∀ level : ℝ, ∃ N : ℕ, ∀ n ≥ N, ∀ i ∈ panel, level < ⟪feature i,w n⟫_ℝ := by
  intro level
  obtain ⟨N,result⟩ := separable_head_eventual_loss panel feature u γ η gap positive small sep w step
    (logistic level) (logistic_positive level)
  refine ⟨N, ?_⟩
  intro n large i hi
  by_contra! low
  have one : logistic ⟪feature i,w n⟫_ℝ ≤ panelLoss panel feature (w n) :=
    Finset.single_le_sum (fun j _ => (logistic_positive ⟪feature j,w n⟫_ℝ).le) hi
  exact (not_lt_of_ge ((logistic_antitone low).trans one)) (result n large)

end LinearHead


section Regularized

variable {Case E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

noncomputable def penalizedLoss (loss : E → ℝ) (ρ : ℝ) (x : E) : ℝ :=
  loss x + ρ/2*‖x‖^2

noncomputable def penalizedGrad (grad : E → E) (ρ : ℝ) (x : E) : E :=
  grad x + ρ • x

theorem quadratic_penalty_expansion (ρ : ℝ) (x d : E) :
    ρ/2*‖x+d‖^2 = ρ/2*‖x‖^2+ρ*⟪x,d⟫_ℝ+ρ/2*‖d‖^2 := by
  rw [norm_add_sq_real]
  ring

theorem ridge_preserves_support (loss : E → ℝ) (grad : E → E) (ρ : ℝ) (penalty : 0 ≤ ρ)
    (lower : supportingModel loss grad) :
    supportingModel (penalizedLoss loss ρ) (penalizedGrad grad ρ) := by
  intro x y
  have tangent := lower x y
  have h := quadratic_penalty_expansion ρ x (y-x)
  have result : x+(y-x)=y := by abel
  rw [result] at h
  unfold penalizedLoss penalizedGrad
  rw [inner_add_left, real_inner_smul_left]
  nlinarith [mul_nonneg penalty (sq_nonneg ‖y-x‖)]

theorem ridge_adds_its_curvature (loss : E → ℝ) (grad : E → E) (L ρ : ℝ)
    (upper : quadraticModel loss grad L) :
    quadraticModel (penalizedLoss loss ρ) (penalizedGrad grad ρ) (L+ρ) := by
  intro x d
  have limit := upper x d
  unfold penalizedLoss penalizedGrad
  rw [quadratic_penalty_expansion, inner_add_left, real_inner_smul_left]
  nlinarith only [limit]

theorem ridge_head_comparator_rate (panel : Finset Case) (feature : Case → E) (ρ η : ℝ) (z : E)
    (penalty : 0 ≤ ρ) (positive : 0 < η)
    (small : (panelSmoothness panel feature+ρ)*η ≤ 1)
    (w : ℕ → E) (step : ∀ n, w (n+1) = w n + (-η) • penalizedGrad (panelGrad panel feature) ρ (w n))
    (n : ℕ) (later : 0 < n) :
    penalizedLoss (panelLoss panel feature) ρ (w n) - penalizedLoss (panelLoss panel feature) ρ z
      ≤ ‖w 0-z‖^2/(2*η*n) :=
  last_iterate_rate (penalizedLoss (panelLoss panel feature) ρ) (penalizedGrad (panelGrad panel feature) ρ)
    (panelSmoothness panel feature+ρ) η z positive small
    (ridge_preserves_support _ _ ρ penalty (panel_supporting_model panel feature))
    (ridge_adds_its_curvature _ _ _ ρ (panel_quadratic_model panel feature)) w step n later

def reconstruct (panel : Finset Case) (feature : Case → E) (coefficient : Case → ℝ) : E :=
  ∑ i ∈ panel, coefficient i • feature i

/-- The Gram matrix computes all signed scores of a span-valued head. -/
theorem gram_head_scores (panel : Finset Case) (feature : Case → E) (a : Case → ℝ) (i : Case) :
    ⟪feature i,reconstruct panel feature a⟫_ℝ =
      ∑ j ∈ panel, a j*⟪feature i,feature j⟫_ℝ := by
  simp only [reconstruct, inner_sum, real_inner_smul_right]

/-- A coefficient-space update equals the primal step in the finite feature span. -/
theorem gram_ridge_step (panel : Finset Case) (feature : Case → E) (a g : Case → ℝ) (η ρ : ℝ) :
    reconstruct panel feature (fun i => (1-η*ρ)*a i-η*g i) =
      reconstruct panel feature a + (-η) • (reconstruct panel feature g + ρ • reconstruct panel feature a) := by
  let u := reconstruct panel feature a
  let v := reconstruct panel feature g
  calc
    _ = (1-η*ρ) • u - η • v := by
      simp only [u, v, reconstruct, sub_smul, mul_smul, Finset.sum_sub_distrib, Finset.smul_sum]
    _ = _ := by
      change (1-η*ρ) • u - η • v = u + (-η) • (v + ρ • u)
      have nested : (-η) • (ρ • u) = -((η*ρ) • u) := by rw [neg_smul, smul_smul]
      rw [sub_smul, one_smul, smul_add, nested, neg_smul]
      abel


theorem scaled_support (loss : E → ℝ) (grad : E → E) (a : ℝ) (nonnegative : 0 ≤ a)
    (lower : supportingModel loss grad) :
    supportingModel (fun w => a*loss w) (fun w => a • grad w) := by
  intro w z
  rw [real_inner_smul_left, ← mul_add]
  exact mul_le_mul_of_nonneg_left (lower w z) nonnegative

theorem scaled_quadratic (loss : E → ℝ) (grad : E → E) (L a : ℝ) (nonnegative : 0 ≤ a)
    (upper : quadraticModel loss grad L) :
    quadraticModel (fun w => a*loss w) (fun w => a • grad w) (a*L) := by
  intro w d
  rw [real_inner_smul_left]
  have h := mul_le_mul_of_nonneg_left (upper w d) nonnegative
  nlinarith only [h]

omit [InnerProductSpace ℝ E] in
theorem mean_curvature_le_max_norm (panel : Finset Case) (feature : Case → E) (B : ℝ)
    (nonempty : panel.Nonempty) (bounds : ∀ i ∈ panel, ‖feature i‖^2 ≤ B) :
    (panel.card : ℝ)⁻¹ * panelSmoothness panel feature ≤ B/4 := by
  have n : 0 < (panel.card : ℝ) := by exact_mod_cast nonempty.card_pos
  have sum_bound : (∑ i ∈ panel, ‖feature i‖^2) ≤ (panel.card : ℝ)*B := by
    calc
      _ ≤ ∑ _i ∈ panel, B := Finset.sum_le_sum bounds
      _ = _ := by simp
  unfold panelSmoothness
  calc
    _ ≤ (panel.card : ℝ)⁻¹*((panel.card : ℝ)*B/4) :=
      mul_le_mul_of_nonneg_left (div_le_div_of_nonneg_right sum_bound (by norm_num)) (inv_nonneg.mpr n.le)
    _ = _ := by field_simp [n.ne']

/-- The mean CE plus ridge uses the maximum feature norm to set a safe step. -/
theorem mean_ridge_head_comparator_rate (panel : Finset Case) (feature : Case → E)
    (nonempty : panel.Nonempty) (B ρ η : ℝ) (bounds : ∀ i ∈ panel, ‖feature i‖^2 ≤ B)
    (penalty : 0 ≤ ρ) (positive : 0 < η) (small : (B/4+ρ)*η ≤ 1) (w : ℕ → E) (z : E)
    (step : ∀ n, w (n+1) = w n+(-η) •
      penalizedGrad (fun x => (panel.card : ℝ)⁻¹ • panelGrad panel feature x) ρ (w n))
    (n : ℕ) (later : 0 < n) :
    penalizedLoss (fun x => (panel.card : ℝ)⁻¹*panelLoss panel feature x) ρ (w n) -
      penalizedLoss (fun x => (panel.card : ℝ)⁻¹*panelLoss panel feature x) ρ z
        ≤ ‖w 0-z‖^2/(2*η*n) := by
  let a := (panel.card : ℝ)⁻¹
  let loss := fun x => a*panelLoss panel feature x
  let grad := fun x => a • panelGrad panel feature x
  have nonneg : 0 ≤ a := inv_nonneg.mpr (by positivity)
  have lower : supportingModel loss grad :=
    scaled_support _ _ _ nonneg (panel_supporting_model panel feature)
  have d : a*panelSmoothness panel feature ≤ B/4 := mean_curvature_le_max_norm panel feature B nonempty bounds
  have upper : quadraticModel loss grad (B/4) := by
    intro x v
    have original := scaled_quadratic _ _ _ _ nonneg (panel_quadratic_model panel feature) x v
    have monotone := mul_le_mul_of_nonneg_right d (sq_nonneg ‖v‖)
    change loss (x+v) ≤ loss x + ⟪grad x,v⟫_ℝ + (B/4)/2*‖v‖^2
    change loss (x+v) ≤ loss x + ⟪grad x,v⟫_ℝ + (a*panelSmoothness panel feature)/2*‖v‖^2 at original
    nlinarith only [original,monotone]
  exact last_iterate_rate (penalizedLoss loss ρ) (penalizedGrad grad ρ) (B/4+ρ) η z
    positive small (ridge_preserves_support loss grad ρ penalty lower)
    (ridge_adds_its_curvature loss grad (B/4) ρ upper) w step n later

end Regularized

end KAM.FrozenHeadConvergence
