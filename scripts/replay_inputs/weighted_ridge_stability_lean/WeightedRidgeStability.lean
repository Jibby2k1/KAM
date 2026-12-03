import RegularRankOneRidge

namespace KAM.WeightedRidgeStability

open scoped BigOperators

variable {E V : Type*}

structure Graph (E V : Type*) where
  edges : Finset E
  left : E → V
  right : E → V
  weight : E → ℝ

variable (g : Graph E V)

noncomputable def W : ℝ := ∑ e ∈ g.edges, g.weight e

noncomputable def degree (i : V) : ℝ := by
  classical
  exact ∑ e ∈ g.edges, ((if i = g.left e then g.weight e else 0) +
    (if i = g.right e then g.weight e else 0))

noncomputable def product (x : V → ℝ) (e : E) : ℝ := x (g.left e) * x (g.right e)

noncomputable def T (x : V → ℝ) : ℝ :=
  ∑ e ∈ g.edges, g.weight e * (x (g.left e) ^ 2 + x (g.right e) ^ 2)

noncomputable def R (rho : ℝ) (x : V → ℝ) : ℝ :=
  ∑ e ∈ g.edges, g.weight e * (product g x e - (1 - rho)) ^ 2

noncomputable def S (x : V → ℝ) : ℝ :=
  ∑ e ∈ g.edges, g.weight e * (x (g.left e) - x (g.right e)) ^ 2

noncomputable def base (rho : ℝ) : ℝ := W g * (rho - rho ^ 2 / 2)

noncomputable def stock (rho : ℝ) (x : V → ℝ) : ℝ :=
  (∑ e ∈ g.edges, g.weight e * (product g x e - 1) ^ 2) / 2 + rho * T g x / 2

noncomputable def gap (rho : ℝ) (x : V → ℝ) : ℝ := R g rho x / 2 + rho * S g x / 2

noncomputable def baseline (rho : ℝ) : V → ℝ := fun _ => Real.sqrt (1 - rho)

theorem degree_incidence [Fintype V] (f : V → ℝ) :
    ∑ i, degree g i * f i = ∑ e ∈ g.edges, g.weight e * (f (g.left e) + f (g.right e)) := by
  classical
  simp only [degree, Finset.sum_mul]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro e _
  simp only [add_mul, ite_mul, zero_mul, Finset.sum_add_distrib, Finset.sum_ite_eq', Finset.mem_univ,
    if_true, mul_add]

theorem weighted_square_completion (rho : ℝ) (x : V → ℝ) :
    stock g rho x = base g rho + gap g rho x := by
  have h : (∑ e ∈ g.edges, (g.weight e * (product g x e - 1) ^ 2 +
        rho * (g.weight e * (x (g.left e) ^ 2 + x (g.right e) ^ 2)))) =
      ∑ e ∈ g.edges, (g.weight e * (product g x e - (1 - rho)) ^ 2 +
        rho * (g.weight e * (x (g.left e) - x (g.right e)) ^ 2) +
        g.weight e * (2 * rho - rho ^ 2)) := by
    apply Finset.sum_congr rfl
    intro e _
    have h := RegularRankOneRidge.edge_square_completion (x (g.left e)) (x (g.right e))
      1 rho (by norm_num)
    simp only [mul_one, one_mul] at h
    unfold product
    linear_combination g.weight e * h
  simp only [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.sum_mul] at h
  unfold stock base gap W T R S
  linear_combination h / 2

theorem baseline_attains (rho : ℝ) (hrho : rho ≤ 1) :
    stock g rho (baseline rho) = base g rho := by
  have h := Real.sq_sqrt (sub_nonneg.mpr hrho)
  rw [weighted_square_completion]
  unfold gap R S product baseline
  simp only [← pow_two, h, sub_self, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow,
    mul_zero, Finset.sum_const_zero, zero_div, add_zero]

theorem gap_nonnegative (rho : ℝ) (x : V → ℝ) (hrho : 0 ≤ rho)
    (hw : ∀ e ∈ g.edges, 0 ≤ g.weight e) : 0 ≤ gap g rho x := by
  have hR : 0 ≤ R g rho x := Finset.sum_nonneg fun e he => mul_nonneg (hw e he) (sq_nonneg _)
  have hS : 0 ≤ S g x := Finset.sum_nonneg fun e he => mul_nonneg (hw e he) (sq_nonneg _)
  unfold gap
  positivity

theorem edge_half_threshold (rho : ℝ) (x : V → ℝ) (edge : E)
    (he : edge ∈ g.edges) (hrho : 0 ≤ rho) (hhalf : rho < 1 / 2)
    (hw : ∀ e ∈ g.edges, 0 ≤ g.weight e) (minWeight : ℝ)
    (hmin : minWeight ≤ g.weight edge)
    (hgap : gap g rho x < minWeight * (1 / 2 - rho) ^ 2 / 2) :
    1 / 2 < product g x edge := by
  by_contra! h
  have hs : (1 / 2 - rho) ^ 2 ≤ (product g x edge - (1 - rho)) ^ 2 := by
    nlinarith [mul_nonneg (show 0 ≤ 1 / 2 - product g x edge by linarith)
      (show 0 ≤ 3 / 2 - 2 * rho - product g x edge by linarith)]
  have ht := le_trans (mul_le_mul_of_nonneg_right hmin (sq_nonneg _))
    (mul_le_mul_of_nonneg_left hs (hw edge he))
  have hR : g.weight edge * (product g x edge - (1 - rho)) ^ 2 ≤ R g rho x :=
    Finset.single_le_sum (f := fun e => g.weight e * (product g x e - (1 - rho)) ^ 2)
      (fun e he => mul_nonneg (hw e he) (sq_nonneg _)) he
  have hS : 0 ≤ S g x :=
    Finset.sum_nonneg fun e he => mul_nonneg (hw e he) (sq_nonneg _)
  have hpen := mul_nonneg hrho hS
  unfold gap at hgap
  linarith

noncomputable def perturbed [Fintype V] (rho : ℝ) (delta x : V → ℝ) : ℝ :=
  stock g rho x + (∑ i, delta i * x i ^ 2) / 2

noncomputable def normBudget [Fintype V] (rho eps : ℝ) (delta : V → ℝ) : ℝ :=
  2 * perturbed g rho delta (baseline rho) / (rho - eps)

noncomputable def gapBudget [Fintype V] (rho eps : ℝ) (delta : V → ℝ) : ℝ :=
  eps ^ 2 * (Real.sqrt (2 * W g) + Real.sqrt (normBudget g rho eps delta / rho)) ^ 2

theorem baseline_minimizes (rho : ℝ) (x : V → ℝ)
    (hrho : 0 ≤ rho) (hupper : rho ≤ 1) (hw : ∀ e ∈ g.edges, 0 ≤ g.weight e) :
    stock g rho (baseline rho) ≤ stock g rho x := by
  rw [baseline_attains g rho hupper, weighted_square_completion]
  exact le_add_of_nonneg_right (gap_nonnegative g rho x hrho hw)

theorem norm_budget [Fintype V] (rho eps : ℝ) (delta x : V → ℝ)
    (heps : eps < rho) (hw : ∀ e ∈ g.edges, 0 ≤ g.weight e)
    (hdelta : ∀ i, |delta i| ≤ eps * degree g i)
    (hcomparison : perturbed g rho delta x ≤ perturbed g rho delta (baseline rho)) :
    T g x ≤ normBudget g rho eps delta := by
  have hs : 0 ≤ ∑ e ∈ g.edges, g.weight e * (product g x e - 1) ^ 2 :=
    Finset.sum_nonneg fun e he => mul_nonneg (hw e he) (sq_nonneg _)
  have hpert : -(eps * T g x) ≤ ∑ i, delta i * x i ^ 2 := by
    unfold T
    rw [← degree_incidence g (fun i => x i ^ 2), Finset.mul_sum, ← Finset.sum_neg_distrib]
    exact Finset.sum_le_sum fun i _ => by
      rw [← neg_mul, ← mul_assoc]
      exact mul_le_mul_of_nonneg_right (by linarith [neg_abs_le (delta i), hdelta i]) (sq_nonneg _)
  unfold perturbed stock at hcomparison
  unfold normBudget perturbed stock
  apply (le_div_iff₀ (sub_pos.mpr heps)).2
  linarith [hcomparison]

theorem loss_comparison [Fintype V] (rho eps : ℝ) (delta x : V → ℝ)
    (hupper : rho ≤ 1)
    (hdelta : ∀ i, |delta i| ≤ eps * degree g i)
    (hcomparison : perturbed g rho delta x ≤ perturbed g rho delta (baseline rho)) :
    gap g rho x ≤ eps * (∑ i, degree g i * |x i ^ 2 - (1 - rho)|) / 2 := by
  unfold perturbed at hcomparison
  rw [baseline_attains g rho hupper, weighted_square_completion] at hcomparison
  simp only [baseline, Real.sq_sqrt (sub_nonneg.mpr hupper)] at hcomparison
  have h :
      (∑ i, delta i * (1 - rho)) - ∑ i, delta i * x i ^ 2 ≤
        eps * ∑ i, degree g i * |x i ^ 2 - (1 - rho)| := by
    rw [← Finset.sum_sub_distrib, Finset.mul_sum]
    apply Finset.sum_le_sum
    intro i _
    calc
      _ = (-delta i) * (x i ^ 2 - (1 - rho)) := by ring
      _ ≤ |(-delta i) * (x i ^ 2 - (1 - rho))| := le_abs_self _
      _ = |delta i| * |x i ^ 2 - (1 - rho)| := by rw [abs_mul, abs_neg]
      _ ≤ eps * (degree g i * |x i ^ 2 - (1 - rho)|) := by
        rw [← mul_assoc]
        exact mul_le_mul_of_nonneg_right (hdelta i) (abs_nonneg _)
  linarith

private theorem weighted_cauchy (f h : E → ℝ) (hw : ∀ e ∈ g.edges, 0 ≤ g.weight e) :
    (∑ e ∈ g.edges, g.weight e * f e * h e) ≤
      Real.sqrt (∑ e ∈ g.edges, g.weight e * f e ^ 2) *
        Real.sqrt (∑ e ∈ g.edges, g.weight e * h e ^ 2) := by
  have hprod :
      (∑ e ∈ g.edges, (Real.sqrt (g.weight e) * f e) * (Real.sqrt (g.weight e) * h e)) =
        ∑ e ∈ g.edges, g.weight e * f e * h e := by
    apply Finset.sum_congr rfl
    intro e he
    calc
      _ = Real.sqrt (g.weight e) ^ 2 * f e * h e := by ring
      _ = _ := by rw [Real.sq_sqrt (hw e he)]
  have hs (a : E → ℝ) :
      (∑ e ∈ g.edges, (Real.sqrt (g.weight e) * a e) ^ 2) =
        ∑ e ∈ g.edges, g.weight e * a e ^ 2 := by
    apply Finset.sum_congr rfl
    intro e he
    rw [mul_pow, Real.sq_sqrt (hw e he)]
  simpa only [hprod, hs] using
    (Real.sum_mul_le_sqrt_mul_sqrt g.edges (fun e => Real.sqrt (g.weight e) * f e)
      (fun e => Real.sqrt (g.weight e) * h e))

private theorem vertex_abs_bound (u v c : ℝ) :
    |u ^ 2 - c| + |v ^ 2 - c| ≤ 2 * |u * v - c| + (|u| + |v|) * |u - v| := by
  have hu : |u ^ 2 - c| ≤ |u * v - c| + |u| * |u - v| := by
    rw [show u ^ 2 - c = (u * v - c) + u * (u - v) by ring]
    simpa only [abs_mul] using abs_add_le (u * v - c) (u * (u - v))
  have hv : |v ^ 2 - c| ≤ |u * v - c| + |v| * |u - v| := by
    rw [show v ^ 2 - c = (u * v - c) + v * (v - u) by ring]
    simpa only [abs_mul, abs_sub_comm v u] using abs_add_le (u * v - c) (v * (v - u))
  rw [add_mul]
  linarith

theorem weighted_vertex_abs_bound [Fintype V] (rho : ℝ) (x : V → ℝ)
    (hrho : 0 < rho) (hw : ∀ e ∈ g.edges, 0 ≤ g.weight e) :
    (∑ i, degree g i * |x i ^ 2 - (1 - rho)|) ≤
      2 * Real.sqrt (gap g rho x) *
        (Real.sqrt (2 * W g) + Real.sqrt (T g x / rho)) := by
  let f : E → ℝ := fun e => |product g x e - (1 - rho)|
  let a : E → ℝ := fun e => |x (g.left e)| + |x (g.right e)|
  let b : E → ℝ := fun e => |x (g.left e) - x (g.right e)|
  have hedge :
      (∑ i, degree g i * |x i ^ 2 - (1 - rho)|) ≤
        2 * (∑ e ∈ g.edges, g.weight e * f e) +
          ∑ e ∈ g.edges, g.weight e * a e * b e := by
    rw [degree_incidence, Finset.mul_sum, ← Finset.sum_add_distrib]
    apply Finset.sum_le_sum
    intro e he
    rw [show 2 * (g.weight e * f e) + g.weight e * a e * b e =
      g.weight e * (2 * f e + a e * b e) by ring]
    exact mul_le_mul_of_nonneg_left
      (vertex_abs_bound (x (g.left e)) (x (g.right e)) (1 - rho)) (hw e he)
  have hca :
      (∑ e ∈ g.edges, g.weight e * f e) ≤ Real.sqrt (W g) * Real.sqrt (R g rho x) := by
    simpa only [mul_one, one_pow, sq_abs, f, W, R] using weighted_cauchy g f (fun _ => 1) hw |>.trans_eq (mul_comm _ _)
  have hcb :
      (∑ e ∈ g.edges, g.weight e * a e * b e) ≤
        Real.sqrt (∑ e ∈ g.edges, g.weight e * a e ^ 2) * Real.sqrt (S g x) := by
    simpa only [b, sq_abs, S] using weighted_cauchy g a b hw
  have ha : (∑ e ∈ g.edges, g.weight e * a e ^ 2) ≤ 2 * T g x := by
    unfold T
    rw [Finset.mul_sum]
    apply Finset.sum_le_sum
    intro e he
    rw [mul_left_comm]
    apply mul_le_mul_of_nonneg_left _ (hw e he)
    dsimp [a]
    nlinarith [sq_abs (x (g.left e)), sq_abs (x (g.right e)),
      sq_nonneg (|x (g.left e)| - |x (g.right e)|)]
  have hR : 0 ≤ R g rho x := Finset.sum_nonneg fun e he => mul_nonneg (hw e he) (sq_nonneg _)
  have hS : 0 ≤ S g x := Finset.sum_nonneg fun e he => mul_nonneg (hw e he) (sq_nonneg _)
  have hW : 0 ≤ W g := Finset.sum_nonneg hw
  have hT : 0 ≤ T g x := Finset.sum_nonneg fun e he => mul_nonneg (hw e he) (by positivity)
  have hD : 0 ≤ gap g rho x := gap_nonnegative g rho x hrho.le hw
  have hRD : R g rho x ≤ 2 * gap g rho x := by
    unfold gap
    linarith [mul_nonneg hrho.le hS]
  have hSD : S g x ≤ 2 * gap g rho x / rho := by
    apply (le_div_iff₀ hrho).2
    unfold gap
    linarith
  have hca' := hca.trans
    (mul_le_mul_of_nonneg_left (Real.sqrt_le_sqrt hRD) (Real.sqrt_nonneg _))
  have hcb' := hcb.trans (mul_le_mul (Real.sqrt_le_sqrt ha) (Real.sqrt_le_sqrt hSD)
    (Real.sqrt_nonneg _) (Real.sqrt_nonneg _))
  have hfacA : Real.sqrt (W g) * Real.sqrt (2 * gap g rho x) =
      Real.sqrt (gap g rho x) * Real.sqrt (2 * W g) := by
    rw [← Real.sqrt_mul hW, ← Real.sqrt_mul hD]
    congr 1
    ring
  have hfacB : Real.sqrt (2 * T g x) * Real.sqrt (2 * gap g rho x / rho) =
      2 * Real.sqrt (gap g rho x) * Real.sqrt (T g x / rho) := by
    rw [← Real.sqrt_mul (mul_nonneg (by norm_num) hT),
      show 2 * Real.sqrt (gap g rho x) * Real.sqrt (T g x / rho) =
        Real.sqrt (4 * (gap g rho x * (T g x / rho))) by
        rw [Real.sqrt_mul (by norm_num : (0 : ℝ) ≤ 4), Real.sqrt_mul hD,
          show Real.sqrt (4 : ℝ) = 2 by
            rw [show (4 : ℝ) = 2 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]]
        ring]
    congr 1
    ring
  rw [hfacA] at hca'
  rw [hfacB] at hcb'
  linarith

theorem square_root_stability [Fintype V] (rho eps : ℝ) (delta x : V → ℝ)
    (hrho : 0 < rho) (hupper : rho ≤ 1) (heps : 0 ≤ eps)
    (hw : ∀ e ∈ g.edges, 0 ≤ g.weight e)
    (hdelta : ∀ i, |delta i| ≤ eps * degree g i)
    (hcomparison : perturbed g rho delta x ≤ perturbed g rho delta (baseline rho)) :
    gap g rho x ≤ eps * Real.sqrt (gap g rho x) *
      (Real.sqrt (2 * W g) + Real.sqrt (T g x / rho)) := by
  have h1 := loss_comparison g rho eps delta x hupper hdelta hcomparison
  have h2 := mul_le_mul_of_nonneg_left (weighted_vertex_abs_bound g rho x hrho hw) heps
  linarith

theorem quadratic_gap_budget [Fintype V] (rho eps : ℝ) (delta x : V → ℝ)
    (heps : 0 ≤ eps) (hrho : eps < rho) (hupper : rho ≤ 1)
    (hw : ∀ e ∈ g.edges, 0 ≤ g.weight e)
    (hdelta : ∀ i, |delta i| ≤ eps * degree g i)
    (hcomparison : perturbed g rho delta x ≤ perturbed g rho delta (baseline rho)) :
    gap g rho x ≤ gapBudget g rho eps delta := by
  have hrhoPos := lt_of_le_of_lt heps hrho
  have hD := gap_nonnegative g rho x hrhoPos.le hw
  have hnorm := norm_budget g rho eps delta x hrho hw hdelta hcomparison
  let A := Real.sqrt (2 * W g) + Real.sqrt (normBudget g rho eps delta / rho)
  have hA : 0 ≤ A := add_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)
  have hst := square_root_stability g rho eps delta x hrhoPos hupper heps hw hdelta hcomparison
  have hD' : gap g rho x ≤ eps * Real.sqrt (gap g rho x) * A :=
    hst.trans (mul_le_mul_of_nonneg_left
      (add_le_add_left (Real.sqrt_le_sqrt (div_le_div_of_nonneg_right hnorm hrhoPos.le)) _)
      (mul_nonneg heps (Real.sqrt_nonneg _)))
  have hAeps : 0 ≤ eps * A := mul_nonneg heps hA
  change gap g rho x ≤ eps ^ 2 * A ^ 2
  rw [← mul_pow]
  have hroot : Real.sqrt (gap g rho x) ≤ eps * A := by
    by_cases hzero : gap g rho x = 0
    · simpa only [hzero, Real.sqrt_zero] using hAeps
    · have hpos := Real.sqrt_pos.2 (lt_of_le_of_ne hD (Ne.symm hzero))
      apply (mul_le_mul_iff_right₀ hpos).mp
      calc
        _ = gap g rho x := by rw [← pow_two, Real.sq_sqrt hD]
        _ ≤ eps * Real.sqrt (gap g rho x) * A := hD'
        _ = _ := by ring
  calc
    _ = Real.sqrt (gap g rho x) ^ 2 := (Real.sq_sqrt hD).symm
    _ ≤ _ := (sq_le_sq₀ (Real.sqrt_nonneg _) hAeps).mpr hroot

theorem perturbation_preserves_half_products [Fintype V] (rho eps : ℝ) (delta x : V → ℝ)
    (heps : 0 ≤ eps) (hrho : eps < rho) (hhalf : rho < 1 / 2)
    (hw : ∀ e ∈ g.edges, 0 ≤ g.weight e)
    (hdelta : ∀ i, |delta i| ≤ eps * degree g i)
    (hcomparison : perturbed g rho delta x ≤ perturbed g rho delta (baseline rho))
    (minWeight : ℝ) (hmin : ∀ e ∈ g.edges, minWeight ≤ g.weight e)
    (hadmit : gapBudget g rho eps delta < minWeight * (1 / 2 - rho) ^ 2 / 2) :
    ∀ e ∈ g.edges, 1 / 2 < product g x e := by
  intro e he
  apply edge_half_threshold g rho x e he (heps.trans hrho.le) hhalf hw minWeight (hmin e he)
  exact (quadratic_gap_budget g rho eps delta x heps hrho (by linarith) hw hdelta hcomparison).trans_lt hadmit

def orient (sign x : V → ℝ) : V → ℝ := fun i => sign i * x i

noncomputable def signedPerturbed [Fintype V] (rho : ℝ) (sign delta x : V → ℝ) : ℝ :=
  (∑ e ∈ g.edges, g.weight e * (product g x e - product g sign e) ^ 2) / 2 +
    rho * T g x / 2 + (∑ i, delta i * x i ^ 2) / 2

private theorem signed_rewrite [Fintype V] (rho : ℝ) (sign delta x : V → ℝ)
    (hsign : ∀ i, sign i ^ 2 = 1) :
    signedPerturbed g rho sign delta x = perturbed g rho delta (orient sign x) := by
  have hsquares : ∀ i, (orient sign x i) ^ 2 = x i ^ 2 := by
    intro i
    rw [orient, mul_pow, hsign, one_mul]
  have hdata :
      (∑ e ∈ g.edges, g.weight e * (product g x e - product g sign e) ^ 2) =
        ∑ e ∈ g.edges, g.weight e * (product g (orient sign x) e - 1) ^ 2 := by
    apply Finset.sum_congr rfl
    intro e _
    congr 1
    have hs : product g sign e ^ 2 = 1 := by
      unfold product
      rw [mul_pow, hsign, hsign, one_mul]
    have hp : product g (orient sign x) e = product g sign e * product g x e := by
      unfold product orient
      ring
    rw [hp]
    linear_combination (1 - product g x e ^ 2) * hs
  unfold signedPerturbed perturbed stock T
  simp only [hsquares, hdata]

theorem signed_degree_weighted_optimum [Fintype V] (rho : ℝ) (sign x : V → ℝ)
    (hrho : 0 ≤ rho) (hupper : rho ≤ 1) (hw : ∀ e ∈ g.edges, 0 ≤ g.weight e)
    (hsign : ∀ i, sign i ^ 2 = 1) :
    signedPerturbed g rho sign (fun _ => 0) (orient sign (baseline rho)) = base g rho ∧
      base g rho ≤ signedPerturbed g rho sign (fun _ => 0) x := by
  have horient : orient sign (orient sign (baseline rho)) = baseline rho := by
    funext i
    unfold orient
    rw [← mul_assoc, ← pow_two, hsign, one_mul]
  simp only [signed_rewrite g rho sign _ _ hsign, horient, perturbed, zero_mul,
    Finset.sum_const_zero, zero_div, add_zero]
  exact ⟨baseline_attains g rho hupper,
    (baseline_attains g rho hupper).ge.trans (baseline_minimizes g rho (orient sign x) hrho hupper hw)⟩

theorem signed_half_product_certificate [Fintype V] (rho eps : ℝ) (sign delta x : V → ℝ)
    (heps : 0 ≤ eps) (hrho : eps < rho) (hhalf : rho < 1 / 2)
    (hw : ∀ e ∈ g.edges, 0 ≤ g.weight e) (hsign : ∀ i, sign i ^ 2 = 1)
    (hdelta : ∀ i, |delta i| ≤ eps * degree g i)
    (hcomparison : signedPerturbed g rho sign delta x ≤
      signedPerturbed g rho sign delta (orient sign (baseline rho)))
    (minWeight : ℝ) (hmin : ∀ e ∈ g.edges, minWeight ≤ g.weight e)
    (hadmit : gapBudget g rho eps delta < minWeight * (1 / 2 - rho) ^ 2 / 2) :
    ∀ e ∈ g.edges, 1 / 2 < product g sign e * product g x e := by
  have horient : orient sign (orient sign (baseline rho)) = baseline rho := by
    funext i
    unfold orient
    rw [← mul_assoc, ← pow_two, hsign, one_mul]
  simp only [signed_rewrite g rho sign _ _ hsign, horient] at hcomparison
  intro e he
  have h := perturbation_preserves_half_products g rho eps delta (orient sign x)
    heps hrho hhalf hw hdelta hcomparison minWeight hmin hadmit e he
  have hp : product g (orient sign x) e = product g sign e * product g x e := by
    unfold product orient
    ring
  exact hp ▸ h

end KAM.WeightedRidgeStability
