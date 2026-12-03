import LogRidgeScalar
import Mathlib.Algebra.BigOperators.Fin

namespace KAM.LogRidgeGraph

open scoped BigOperators
open LogRidgeScalar

variable {V A : Type*}

noncomputable def feasible (edges : Finset A) (left right : A → V) : Set (V → ℝ) :=
  {z | ∀ e ∈ edges, edgeFloor ≤ z (left e)+z (right e)}

theorem feasible_convex (edges : Finset A) (left right : A → V) :
    Convex ℝ (feasible edges left right) := by
  intro z hz y hy a b ha hb hab e he
  change edgeFloor ≤ (a*z (left e)+b*y (left e))+(a*z (right e)+b*y (right e))
  have l := mul_le_mul_of_nonneg_left (hz e he) ha
  have r := mul_le_mul_of_nonneg_left (hy e he) hb
  calc
    edgeFloor = a*edgeFloor+b*edgeFloor := by rw [← add_mul,hab,one_mul]
    _ ≤ a*(z (left e)+z (right e))+b*(y (left e)+y (right e)) := add_le_add l r
    _ = _ := by ring

noncomputable def edgeContribution (edgeWeight : A → ℝ) (left right : A → V) (z : V → ℝ) (e : A) :
    ℝ := edgeWeight e*edgeLoss (z (left e)+z (right e))

theorem edge_jensen (edges : Finset A) (left right : A → V) (edgeWeight : A → ℝ)
    (weight : ∀ e ∈ edges, 0 ≤ edgeWeight e)
    (x y : V → ℝ) (hx : x ∈ feasible edges left right) (hy : y ∈ feasible edges left right)
    (a b : ℝ) (ha : 0 ≤ a) (hb : 0 ≤ b) (hab : a+b=1) (e : A) (he : e ∈ edges) :
    edgeContribution edgeWeight left right (a•x+b•y) e ≤
      a*edgeContribution edgeWeight left right x e+b*edgeContribution edgeWeight left right y e := by
  let l := x (left e)+x (right e)
  let r := y (left e)+y (right e)
  have line : (a•x+b•y) (left e)+(a•x+b•y) (right e) = a*l+b*r := by
    change (a*x (left e)+b*y (left e))+(a*x (right e)+b*y (right e)) = _
    unfold l r
    ring
  have q := edge_convex_half_line.2 (hx e he) (hy e he) ha hb hab
  have raw : edgeLoss (a*l+b*r) ≤ a*edgeLoss l+b*edgeLoss r := q
  unfold edgeContribution
  rw [line]
  calc
    _ ≤ edgeWeight e*(a*edgeLoss l+b*edgeLoss r) := mul_le_mul_of_nonneg_left raw (weight e he)
    _ = _ := by unfold l r; ring

variable [Fintype V]

noncomputable def graphLoss (edges : Finset A) (left right : A → V) (edgeWeight : A → ℝ)
    (ridge : V → ℝ) (z : V → ℝ) : ℝ :=
  (∑ e ∈ edges, edgeContribution edgeWeight left right z e)+(∑ i, vertexLoss (ridge i) (z i))

theorem graph_strict_convex (edges : Finset A) (left right : A → V) (edgeWeight : A → ℝ)
    (ridge : V → ℝ) (weight : ∀ e ∈ edges, 0 ≤ edgeWeight e) (positive : ∀ i, 0 < ridge i) :
    StrictConvexOn ℝ (feasible edges left right) (graphLoss edges left right edgeWeight ridge) := by
  classical
  refine ⟨feasible_convex edges left right, ?_⟩
  intro x hx y hy different a b ha hb hab
  have certain : ∃ i, x i ≠ y i := by
    by_contra no
    push_neg at no
    exact different (funext no)
  obtain ⟨i,hi⟩ := certain
  have hEdge :
      (∑ e ∈ edges, edgeContribution edgeWeight left right (a•x+b•y) e) ≤
        ∑ e ∈ edges, (a*edgeContribution edgeWeight left right x e+b*edgeContribution edgeWeight left right y e) :=
    Finset.sum_le_sum fun e he => edge_jensen edges left right edgeWeight weight x y hx hy a b ha.le hb.le hab e he
  have hVertex :
      (∑ j, vertexLoss (ridge j) ((a•x+b•y) j)) <
        ∑ j, (a*vertexLoss (ridge j) (x j)+b*vertexLoss (ridge j) (y j)) := by
    apply Finset.sum_lt_sum
    · intro j _
      exact (vertex_strict_convex (ridge j) (positive j)).convexOn.2
        (Set.mem_univ (x j)) (Set.mem_univ (y j)) ha.le hb.le hab
    · refine ⟨i,Finset.mem_univ i,?_⟩
      exact (vertex_strict_convex (ridge i) (positive i)).2
        (Set.mem_univ (x i)) (Set.mem_univ (y i)) hi ha hb hab
  calc
    graphLoss edges left right edgeWeight ridge (a•x+b•y) <
        (∑ e ∈ edges, (a*edgeContribution edgeWeight left right x e+b*edgeContribution edgeWeight left right y e))+
          (∑ j, (a*vertexLoss (ridge j) (x j)+b*vertexLoss (ridge j) (y j))) :=
      add_lt_add_of_le_of_lt hEdge hVertex
    _ = a•graphLoss edges left right edgeWeight ridge x+b•graphLoss edges left right edgeWeight ridge y := by
      simp only [graphLoss, smul_eq_mul, Finset.sum_add_distrib, ← Finset.mul_sum]
      ring

theorem graph_line_convex (edges : Finset A) (left right : A → V) (edgeWeight : A → ℝ)
    (ridge : V → ℝ) (weight : ∀ e ∈ edges, 0 ≤ edgeWeight e) (positive : ∀ i, 0 < ridge i)
    (x y : V → ℝ) (hx : x ∈ feasible edges left right) (hy : y ∈ feasible edges left right) :
    ConvexOn ℝ (Set.Icc (0 : ℝ) 1)
      (fun t => graphLoss edges left right edgeWeight ridge (AffineMap.lineMap x y t)) := by
  have h := (graph_strict_convex edges left right edgeWeight ridge weight positive).convexOn.comp_affineMap
    (AffineMap.lineMap x y)
  refine h.subset (fun t ht => ?_) (convex_Icc 0 1)
  change AffineMap.lineMap x y t ∈ feasible edges left right
  rw [AffineMap.lineMap_apply_module]
  exact feasible_convex edges left right hx hy (sub_nonneg.mpr ht.2) ht.1 (sub_add_cancel _ _)

theorem graph_line_strict_if_nonconstant (edges : Finset A) (left right : A → V) (edgeWeight : A → ℝ)
    (ridge : V → ℝ) (weight : ∀ e ∈ edges, 0 ≤ edgeWeight e) (positive : ∀ i, 0 < ridge i)
    (x y : V → ℝ) (hx : x ∈ feasible edges left right) (hy : y ∈ feasible edges left right) (xy : x ≠ y) :
    StrictConvexOn ℝ (Set.Icc (0 : ℝ) 1)
      (fun t => graphLoss edges left right edgeWeight ridge (AffineMap.lineMap x y t)) := by
  classical
  let line : ℝ →ᵃ[ℝ] (V → ℝ) := AffineMap.lineMap x y
  have mem (t : ℝ) (hm : t ∈ Set.Icc (0 : ℝ) 1) : line t ∈ feasible edges left right := by
    change AffineMap.lineMap x y t ∈ feasible edges left right
    rw [AffineMap.lineMap_apply_module]
    exact feasible_convex edges left right hx hy (sub_nonneg.mpr hm.2) hm.1 (sub_add_cancel _ _)
  have injective : Function.Injective line := by
    have existsDiff : ∃ i, x i ≠ y i := by
      by_contra equal
      push_neg at equal
      exact xy (funext equal)
    obtain ⟨i,diff⟩ := existsDiff
    intro p q equal
    have coord := congrFun equal i
    simp only [line,AffineMap.lineMap_apply_module',Pi.add_apply,Pi.smul_apply,Pi.sub_apply,smul_eq_mul] at coord
    have prod : (p-q)*(y i-x i)=0 := by nlinarith [coord]
    exact sub_eq_zero.mp ((mul_eq_zero.mp prod).resolve_right (sub_ne_zero.mpr diff.symm))
  refine ⟨convex_Icc _ _,?_⟩
  intro p hp q hq pq a b ha hb hab
  change graphLoss edges left right edgeWeight ridge (line (a•p+b•q)) < _
  rw [Convex.combo_affine_apply hab]
  exact (graph_strict_convex edges left right edgeWeight ridge weight positive).2
    (mem p hp) (mem q hq) (fun h => pq (injective h)) ha hb hab

def feasibleDerivative (D : Set (V → ℝ)) (f : (V → ℝ) → ℝ) (z : V → ℝ) : Prop :=
  ∀ y ∈ D, ∃ d : ℝ, 0 ≤ d ∧ HasDerivAt (fun t : ℝ => f (AffineMap.lineMap z y t)) d 0

omit [Fintype V] in
theorem directional_stationarity_minimizes (D : Set (V → ℝ)) (f : (V → ℝ) → ℝ)
    (h : ConvexOn ℝ D f) (z : V → ℝ) (hz : z ∈ D) (first : feasibleDerivative D f z) :
    IsMinOn f D z := by
  intro y hy
  obtain ⟨d,dp,hd⟩ := first y hy
  let line : ℝ →ᵃ[ℝ] (V → ℝ) := AffineMap.lineMap z y
  have cn := h.comp_affineMap line
  have zero : (0 : ℝ) ∈ line ⁻¹' D := by simpa [line] using hz
  have one : (1 : ℝ) ∈ line ⁻¹' D := by simpa [line] using hy
  have le := cn.le_slope_of_hasDerivAt zero one zero_lt_one hd
  rw [slope_def_field] at le
  simp only [line, Function.comp_apply, AffineMap.lineMap_apply_zero, AffineMap.lineMap_apply_one,
    sub_zero, div_one] at le
  exact sub_nonneg.mp (dp.trans le)

theorem zero_ambient_derivative_implies_stationarity (D : Set (V → ℝ)) (f : (V → ℝ) → ℝ)
    (z : V → ℝ) (h : HasFDerivAt f (0 : (V → ℝ) →L[ℝ] ℝ) z) : feasibleDerivative D f z := by
  intro y _
  refine ⟨0,le_rfl,?_⟩
  have parameter : HasDerivAt (fun t : ℝ => AffineMap.lineMap z y t) (y-z) 0 := by
    have k := ((hasDerivAt_id' (0 : ℝ)).smul_const (y-z)).add_const z
    simpa only [AffineMap.lineMap_apply_module',one_smul] using k
  have composed := h.comp_hasDerivAt_of_eq (0 : ℝ) parameter (AffineMap.lineMap_apply_zero z y).symm
  simpa only [Function.comp_def,ContinuousLinearMap.zero_apply] using composed

theorem graph_feasible_stationary_unique (edges : Finset A) (left right : A → V) (edgeWeight : A → ℝ)
    (ridge : V → ℝ) (weight : ∀ e ∈ edges, 0 ≤ edgeWeight e) (positive : ∀ i, 0 < ridge i)
    (z y : V → ℝ) (hz : z ∈ feasible edges left right) (hy : y ∈ feasible edges left right)
    (zs : feasibleDerivative (feasible edges left right) (graphLoss edges left right edgeWeight ridge) z)
    (ys : feasibleDerivative (feasible edges left right) (graphLoss edges left right edgeWeight ridge) y) :
    z = y := by
  have h := graph_strict_convex edges left right edgeWeight ridge weight positive
  exact h.eq_of_isMinOn (directional_stationarity_minimizes _ _ h.convexOn z hz zs)
    (directional_stationarity_minimizes _ _ h.convexOn y hy ys) hz hy

omit [Fintype V] in
theorem uniform_log_factors_in_region (edges : Finset A) (left right : A → V) (rho : ℝ)
    (cap : rho ≤ 1/2) : (fun _ : V => regularLogFactor rho) ∈ feasible edges left right := by
  intro e _
  exact uniform_factor_feasible rho cap

noncomputable def primalLoss (edges : Finset A) (left right : A → V) (edgeWeight : A → ℝ)
    (ridge : V → ℝ) (x : V → ℝ) : ℝ :=
  (∑ e ∈ edges, edgeWeight e * (x (left e)*x (right e)-1)^2/2) + ∑ i, (ridge i/2)*(x i)^2

theorem exp_chart_matches_primal (edges : Finset A) (left right : A → V) (edgeWeight : A → ℝ)
    (ridge : V → ℝ) (z : V → ℝ) :
    graphLoss edges left right edgeWeight ridge z =
      primalLoss edges left right edgeWeight ridge (fun i => Real.exp (z i)) := by
  unfold graphLoss primalLoss
  congr 1
  · apply Finset.sum_congr rfl
    intro e _
    rw [edgeContribution,edgeLoss,Real.exp_add]
    ring
  · apply Finset.sum_congr rfl
    intro i _
    unfold vertexLoss
    rw [two_mul, Real.exp_add, ← sq]

theorem regular_optimum_transfer (edges : Finset A) (left right : A → V) (edgeWeight : A → ℝ)
    (ridge : V → ℝ) (weight : ∀ e ∈ edges, 0 ≤ edgeWeight e) (positive : ∀ i, 0 < ridge i)
    (rho : ℝ) (cap : rho ≤ 1/2)
    (attains : ∀ x : V → ℝ, (∀ i, 0 < x i) →
      primalLoss edges left right edgeWeight ridge (fun _ => Real.sqrt (1-rho)) ≤
        primalLoss edges left right edgeWeight ridge x) :
    let z : V → ℝ := fun _ => regularLogFactor rho
    z ∈ feasible edges left right ∧
      IsMinOn (graphLoss edges left right edgeWeight ridge) (feasible edges left right) z ∧
      ∀ y ∈ feasible edges left right,
        IsMinOn (graphLoss edges left right edgeWeight ridge) (feasible edges left right) y → y=z := by
  let z : V → ℝ := fun _ => regularLogFactor rho
  have zmem : z ∈ feasible edges left right := uniform_log_factors_in_region edges left right rho cap
  have zscore : Real.exp (regularLogFactor rho) = Real.sqrt (1-rho) := by
    rw [regularLogFactor, Real.exp_log (Real.sqrt_pos.2 (by linarith))]
  have zmin : IsMinOn (graphLoss edges left right edgeWeight ridge) (feasible edges left right) z := by
    intro y _
    change graphLoss edges left right edgeWeight ridge z ≤ graphLoss edges left right edgeWeight ridge y
    rw [exp_chart_matches_primal, exp_chart_matches_primal]
    simpa only [z,zscore] using attains (fun j => Real.exp (y j)) (fun j => Real.exp_pos (y j))
  refine ⟨zmem,zmin,?_⟩
  intro y hy ymin
  exact (graph_strict_convex edges left right edgeWeight ridge weight positive).eq_of_isMinOn ymin zmin hy zmem

theorem one_edge_two_vertex_ray (ridge s : ℝ) :
    graphLoss (Finset.univ : Finset (Fin 1)) (fun _ => (0 : Fin 2)) (fun _ => (1 : Fin 2))
      (fun _ => 1) (fun _ => ridge) (fun _ => s/2) = oneEdgeRay ridge s := by
  simp only [graphLoss, edgeContribution, Fin.sum_univ_one, Fin.sum_univ_two,
    vertexLoss, oneEdgeRay, one_mul]
  have h : s/2+s/2=s := by ring
  have k : 2*(s/2)=s := by ring
  rw [h,k]
  ring

theorem one_edge_graph_not_globally_convex :
    ¬ ConvexOn ℝ Set.univ
      (graphLoss (Finset.univ : Finset (Fin 1)) (fun _ => (0 : Fin 2)) (fun _ => (1 : Fin 2))
        (fun _ => 1) (fun _ => (1/8))) := by
  intro h
  let along : ℝ →ᵃ[ℝ] (Fin 2 → ℝ) := AffineMap.lineMap (0 : Fin 2 → ℝ) (fun _ => (1/2 : ℝ))
  have param (s : ℝ) : along s = fun _ => s/2 := by
    funext i
    simp only [along, AffineMap.lineMap_apply_module, smul_zero, zero_add, Pi.smul_apply,smul_eq_mul]
    ring
  have eval := h.comp_affineMap along
  have equal : (graphLoss (Finset.univ : Finset (Fin 1)) (fun _ => (0 : Fin 2)) (fun _ => (1 : Fin 2))
      (fun _ => 1) (fun _ => (1/8))) ∘ along = oneEdgeRay (1/8) := by
    funext s
    rw [Function.comp_apply,param,one_edge_two_vertex_ray]
  rw [Set.preimage_univ,equal] at eval
  exact one_edge_ray_not_globally_convex eval

end KAM.LogRidgeGraph
