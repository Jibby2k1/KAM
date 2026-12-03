import LogRidgeGraph
import Mathlib.Topology.Order.Compact
import Mathlib.Tactic.FieldSimp

namespace KAM.LogRidgeSublevel

open scoped BigOperators
open LogRidgeScalar LogRidgeGraph

variable {V A : Type*} [Fintype V]

noncomputable def sublevel (edges : Finset A) (left right : A → V) (weight : A → ℝ)
    (ridge : V → ℝ) (budget : ℝ) : Set (V → ℝ) :=
  {z ∈ feasible edges left right | graphLoss edges left right weight ridge z ≤ budget}

theorem sublevel_convex (edges : Finset A) (left right : A → V) (weight : A → ℝ)
    (ridge : V → ℝ) (budget : ℝ)
    (nonnegative : ∀ e ∈ edges, 0 ≤ weight e) (positive : ∀ i, 0 < ridge i) :
    Convex ℝ (sublevel edges left right weight ridge budget) :=
  (graph_strict_convex edges left right weight ridge nonnegative positive).convexOn.convex_le budget

theorem vertex_exponential_upper (edges : Finset A) (left right : A → V) (weight : A → ℝ)
    (ridge : V → ℝ) (budget minimum : ℝ) (z : V → ℝ)
    (nonnegative : ∀ e ∈ edges, 0 ≤ weight e) (minPos : 0 < minimum)
    (ridgeBound : ∀ i, minimum ≤ ridge i)
    (hz : z ∈ sublevel edges left right weight ridge budget) (i : V) :
    Real.exp (2*z i) ≤ 2*budget/minimum := by
  have positive j : 0 < ridge j := minPos.trans_le (ridgeBound j)
  have edgeSum : 0 ≤ ∑ e ∈ edges, edgeContribution weight left right z e := by
    apply Finset.sum_nonneg
    intro e he
    unfold edgeContribution edgeLoss
    exact mul_nonneg (nonnegative e he) (div_nonneg (sq_nonneg _) (by norm_num))
  have ht : vertexLoss (ridge i) (z i) ≤ ∑ j, vertexLoss (ridge j) (z j) := by
    apply Finset.single_le_sum _ (Finset.mem_univ i)
    intro j _
    unfold vertexLoss
    exact mul_nonneg (div_nonneg (positive j).le (by norm_num)) (Real.exp_pos _).le
  have hBudget : graphLoss edges left right weight ridge z ≤ budget := hz.2
  have h : vertexLoss (ridge i) (z i) ≤ budget := ht.trans ((le_add_of_nonneg_left edgeSum).trans hBudget)
  have lower : (minimum/2)*Real.exp (2*z i) ≤ vertexLoss (ridge i) (z i) := by
    unfold vertexLoss
    exact mul_le_mul_of_nonneg_right (div_le_div_of_nonneg_right (ridgeBound i) (by norm_num))
      (Real.exp_pos _).le
  apply (le_div_iff₀ minPos).2
  have bound := lower.trans h
  linarith

omit [Fintype V] in
theorem edge_factor_squares_product (edges : Finset A) (left right : A → V) (z : V → ℝ)
    (hz : z ∈ feasible edges left right) (e : A) (he : e ∈ edges) :
    (1/4 : ℝ) ≤ Real.exp (2*z (left e))*Real.exp (2*z (right e)) := by
  have h : (1/2 : ℝ) ≤ Real.exp (z (left e)+z (right e)) := by
    rw [← edge_floor_score]
    exact Real.exp_monotone (hz e he)
  calc
    (1/4 : ℝ) = (1/2)^2 := by norm_num
    _ ≤ Real.exp (z (left e)+z (right e))^2 :=
      pow_le_pow_left₀ (by norm_num) h 2
    _ = Real.exp (2*z (left e))*Real.exp (2*z (right e)) := by
      rw [Real.exp_add, mul_pow, two_mul, two_mul, Real.exp_add, Real.exp_add]
      ring

theorem vertex_exponential_lower (edges : Finset A) (left right : A → V) (weight : A → ℝ)
    (ridge : V → ℝ) (budget minimum : ℝ) (z : V → ℝ)
    (nonnegative : ∀ e ∈ edges, 0 ≤ weight e) (minPos : 0 < minimum) (budgetPos : 0 < budget)
    (ridgeBound : ∀ i, minimum ≤ ridge i)
    (incident : ∀ i, ∃ e ∈ edges, left e=i ∨ right e=i)
    (hz : z ∈ sublevel edges left right weight ridge budget) (i : V) :
    minimum/(8*budget) ≤ Real.exp (2*z i) := by
  obtain ⟨e,he,side⟩ := incident i
  have hProd := edge_factor_squares_product edges left right z hz.1 e he
  have hProduct : (1/4 : ℝ) ≤ Real.exp (2*z i)*(2*budget/minimum) := by
    rcases side with h | h
    · rw [h] at hProd
      exact hProd.trans (mul_le_mul_of_nonneg_left
        (vertex_exponential_upper edges left right weight ridge budget minimum z nonnegative minPos ridgeBound hz (right e))
        (Real.exp_pos _).le)
    · rw [h,mul_comm] at hProd
      exact hProd.trans (mul_le_mul_of_nonneg_left
        (vertex_exponential_upper edges left right weight ridge budget minimum z nonnegative minPos ridgeBound hz (left e))
        (Real.exp_pos _).le)
  have hUpper : 0 < 2*budget/minimum := div_pos (mul_pos (by norm_num) budgetPos) minPos
  calc
    minimum/(8*budget) = (1/4)/(2*budget/minimum) := by
      field_simp [budgetPos.ne',minPos.ne']
      ring
    _ ≤ Real.exp (2*z i) := (div_le_iff₀ hUpper).2 hProduct

noncomputable def lowerLog (minimum budget : ℝ) : ℝ := Real.log (minimum/(8*budget))/2
noncomputable def upperLog (minimum budget : ℝ) : ℝ := Real.log (2*budget/minimum)/2
noncomputable def modulusVal (minimum budget : ℝ) : ℝ := minimum^2/(4*budget)

theorem lower_log_exponential (minimum budget : ℝ) (k : 0 < minimum) (b : 0 < budget) :
    Real.exp (2*lowerLog minimum budget) = minimum/(8*budget) := by
  unfold lowerLog
  have eq : 2*(Real.log (minimum/(8*budget))/2) = Real.log (minimum/(8*budget)) := by ring
  rw [eq,Real.exp_log (div_pos k (mul_pos (by norm_num) b))]

theorem upper_log_exponential (minimum budget : ℝ) (k : 0 < minimum) (b : 0 < budget) :
    Real.exp (2*upperLog minimum budget) = 2*budget/minimum := by
  unfold upperLog
  have eq : 2*(Real.log (2*budget/minimum)/2) = Real.log (2*budget/minimum) := by ring
  rw [eq,Real.exp_log (div_pos (mul_pos (by norm_num) b) k)]

theorem sublevel_inside_log_box (edges : Finset A) (left right : A → V) (weight : A → ℝ)
    (ridge : V → ℝ) (budget minimum : ℝ)
    (nonnegative : ∀ e ∈ edges, 0 ≤ weight e) (minPos : 0 < minimum) (budgetPos : 0 < budget)
    (ridgeBound : ∀ i, minimum ≤ ridge i)
    (incident : ∀ i, ∃ e ∈ edges, left e=i ∨ right e=i) :
    sublevel edges left right weight ridge budget ⊆
      Set.Icc (fun _ => lowerLog minimum budget) (fun _ => upperLog minimum budget) := by
  intro z hz
  constructor
  · intro i
    change lowerLog minimum budget ≤ z i
    have h := vertex_exponential_lower edges left right weight ridge budget minimum z
      nonnegative minPos budgetPos ridgeBound incident hz i
    rw [← lower_log_exponential minimum budget minPos budgetPos, Real.exp_le_exp] at h
    linarith
  · intro i
    change z i ≤ upperLog minimum budget
    have h := vertex_exponential_upper edges left right weight ridge budget minimum z nonnegative minPos ridgeBound hz i
    rw [← upper_log_exponential minimum budget minPos budgetPos, Real.exp_le_exp] at h
    linarith

theorem graph_loss_continuous (edges : Finset A) (left right : A → V) (weight : A → ℝ) (ridge : V → ℝ) :
    Continuous (graphLoss edges left right weight ridge) := by
  have ec : Continuous edgeLoss :=
    (show Differentiable ℝ edgeLoss from fun s => (edge_derivative s).differentiableAt).continuous
  have vc r : Continuous (vertexLoss r) :=
    (show Differentiable ℝ (vertexLoss r) from fun s => (vertex_derivative r s).differentiableAt).continuous
  unfold graphLoss
  apply Continuous.add
  · refine continuous_finset_sum _ ?_
    intro e _
    change Continuous (fun z : V → ℝ => weight e*edgeLoss (z (left e)+z (right e)))
    exact continuous_const.mul (ec.comp ((continuous_apply (left e)).add (continuous_apply (right e))))
  · exact continuous_finset_sum _ (fun i _ => (vc (ridge i)).comp (continuous_apply i))

omit [Fintype V] in
theorem feasible_closed (edges : Finset A) (left right : A → V) :
    IsClosed (feasible edges left right) := by
  have form : feasible edges left right =
      ⋂ e : {e // e ∈ edges}, {z | edgeFloor ≤ z (left e)+z (right e)} := by
    ext z
    simp [feasible]
  rw [form]
  exact isClosed_iInter (fun e => isClosed_le continuous_const
    ((continuous_apply (left e)).add (continuous_apply (right e))))

theorem sublevel_compact (edges : Finset A) (left right : A → V) (weight : A → ℝ)
    (ridge : V → ℝ) (budget minimum : ℝ)
    (nonnegative : ∀ e ∈ edges, 0 ≤ weight e) (minPos : 0 < minimum) (budgetPos : 0 < budget)
    (ridgeBound : ∀ i, minimum ≤ ridge i)
    (incident : ∀ i, ∃ e ∈ edges, left e=i ∨ right e=i) :
    IsCompact (sublevel edges left right weight ridge budget) := by
  have closed : IsClosed (sublevel edges left right weight ridge budget) :=
    (feasible_closed edges left right).inter (isClosed_le (graph_loss_continuous edges left right weight ridge) continuous_const)
  exact isCompact_Icc.of_isClosed_subset closed
    (sublevel_inside_log_box edges left right weight ridge budget minimum nonnegative minPos budgetPos ridgeBound incident)

noncomputable def reducedVertex (ridge mu s : ℝ) : ℝ := vertexLoss ridge s-(mu/2)*s^2

omit [Fintype V] in
theorem reduced_vertex_derivative (ridge mu s : ℝ) :
    HasDerivAt (reducedVertex ridge mu) (ridge*Real.exp (2*s)-mu*s) s := by
  have p := ((hasDerivAt_id' s).pow 2).const_mul (mu/2)
  convert HasDerivAt.sub (vertex_derivative ridge s) p using 1
  ring

omit [Fintype V] in
theorem reduced_vertex_second_derivative (ridge mu s : ℝ) :
    HasDerivAt (deriv (reducedVertex ridge mu)) (2*ridge*Real.exp (2*s)-mu) s := by
  have form : deriv (reducedVertex ridge mu) = (fun t => ridge*Real.exp (2*t)-mu*t) :=
    funext fun t => (reduced_vertex_derivative ridge mu t).deriv
  rw [form]
  have v : HasDerivAt (fun t => ridge*Real.exp (2*t)) (2*ridge*Real.exp (2*s)) s := by
    simpa only [show deriv (vertexLoss ridge) = (fun t => ridge*Real.exp (2*t)) from
      funext fun t => (vertex_derivative ridge t).deriv] using vertex_second_derivative ridge s
  have q : HasDerivAt (fun t => mu*t) mu s := by simpa using (hasDerivAt_id' s).const_mul mu
  exact HasDerivAt.sub v q

omit [Fintype V] in
theorem reduced_vertex_convex (ridge mu lo : ℝ) (nonnegative : 0 ≤ ridge)
    (checked : mu ≤ 2*ridge*Real.exp (2*lo)) : ConvexOn ℝ (Set.Ici lo) (reducedVertex ridge mu) := by
  apply convexOn_of_deriv2_nonneg' (convex_Ici lo)
  · have h : Differentiable ℝ (reducedVertex ridge mu) := fun s => (reduced_vertex_derivative ridge mu s).differentiableAt
    exact h.differentiableOn
  · have h : Differentiable ℝ (deriv (reducedVertex ridge mu)) :=
      fun s => (reduced_vertex_second_derivative ridge mu s).differentiableAt
    exact h.differentiableOn
  · intro s hs
    have hs' : lo ≤ s := hs
    have e := Real.exp_monotone (show 2*lo ≤ 2*s by linarith)
    change 0 ≤ deriv (deriv (reducedVertex ridge mu)) s
    rw [(reduced_vertex_second_derivative ridge mu s).deriv]
    exact sub_nonneg.mpr (checked.trans (mul_le_mul_of_nonneg_left e (mul_nonneg (by norm_num) nonnegative)))

omit [Fintype V] in
theorem vertex_strong_jensen (ridge mu lo x y a b : ℝ) (ridgeNonneg : 0 ≤ ridge)
    (bound : mu ≤ 2*ridge*Real.exp (2*lo)) (hx : lo ≤ x) (hy : lo ≤ y)
    (ha : 0 ≤ a) (hb : 0 ≤ b) (hab : a+b=1) :
    vertexLoss ridge (a*x+b*y)+(mu/2)*a*b*(x-y)^2 ≤ a*vertexLoss ridge x+b*vertexLoss ridge y := by
  have c := (reduced_vertex_convex ridge mu lo ridgeNonneg bound).2 hx hy ha hb hab
  change vertexLoss ridge (a*x+b*y)-(mu/2)*(a*x+b*y)^2 ≤
    a*(vertexLoss ridge x-(mu/2)*x^2)+b*(vertexLoss ridge y-(mu/2)*y^2) at c
  have variance : a*x^2+b*y^2-(a*x+b*y)^2 = a*b*(x-y)^2 := by
    rw [show b=1-a by linarith]
    ring
  calc
    _ = vertexLoss ridge (a*x+b*y)+(mu/2)*(a*b*(x-y)^2) := by ring
    _ = (vertexLoss ridge (a*x+b*y)-(mu/2)*(a*x+b*y)^2)+
        (a*((mu/2)*x^2)+b*((mu/2)*y^2)) := by rw [← variance]; ring
    _ ≤ (a*(vertexLoss ridge x-(mu/2)*x^2)+b*(vertexLoss ridge y-(mu/2)*y^2))+
        (a*((mu/2)*x^2)+b*((mu/2)*y^2)) := add_le_add_right c _
    _ = _ := by ring

theorem sublevel_strong_jensen (edges : Finset A) (left right : A → V) (weight : A → ℝ)
    (ridge : V → ℝ) (budget minimum : ℝ)
    (nonnegative : ∀ e ∈ edges, 0 ≤ weight e) (minPos : 0 < minimum) (budgetPos : 0 < budget)
    (ridgeBound : ∀ i, minimum ≤ ridge i) (incident : ∀ i, ∃ e ∈ edges, left e=i ∨ right e=i)
    (x y : V → ℝ) (hx : x ∈ sublevel edges left right weight ridge budget)
    (hy : y ∈ sublevel edges left right weight ridge budget)
    (a b : ℝ) (ha : 0 ≤ a) (hb : 0 ≤ b) (hab : a+b=1) :
    graphLoss edges left right weight ridge (a•x+b•y) +
      (modulusVal minimum budget/2)*a*b*(∑ i,(x i-y i)^2) ≤
    a*graphLoss edges left right weight ridge x+b*graphLoss edges left right weight ridge y := by
  let mu := modulusVal minimum budget
  let lo := lowerLog minimum budget
  have bx := (sublevel_inside_log_box edges left right weight ridge budget minimum
    nonnegative minPos budgetPos ridgeBound incident hx).1
  have by' := (sublevel_inside_log_box edges left right weight ridge budget minimum
    nonnegative minPos budgetPos ridgeBound incident hy).1
  have curvature i : mu ≤ 2*ridge i*Real.exp (2*lo) := by
    change modulusVal minimum budget ≤ 2*ridge i*Real.exp (2*lowerLog minimum budget)
    rw [lower_log_exponential minimum budget minPos budgetPos,modulusVal]
    have same : minimum^2/(4*budget)= (2*minimum)*(minimum/(8*budget)) := by ring
    rw [same]
    exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left (ridgeBound i) (by norm_num))
      (div_nonneg minPos.le (mul_nonneg (by norm_num) budgetPos.le))
  have e := Finset.sum_le_sum (fun e he => edge_jensen edges left right weight nonnegative x y hx.1 hy.1 a b ha hb hab e he)
  have v : (∑ i, (vertexLoss (ridge i) ((a•x+b•y) i)+(mu/2)*a*b*(x i-y i)^2)) ≤
      ∑ i, (a*vertexLoss (ridge i) (x i)+b*vertexLoss (ridge i) (y i)) :=
    Finset.sum_le_sum (fun i _ => vertex_strong_jensen (ridge i) mu lo (x i) (y i) a b
      (minPos.le.trans (ridgeBound i)) (curvature i) (bx i) (by' i) ha hb hab)
  calc
    _ = (∑ k ∈ edges, edgeContribution weight left right (a•x+b•y) k)+
        (∑ i, (vertexLoss (ridge i) ((a•x+b•y) i)+(mu/2)*a*b*(x i-y i)^2)) := by
      simp only [graphLoss,Finset.sum_add_distrib,←Finset.mul_sum,mu]
      ring
    _ ≤ (∑ k ∈ edges, (a*edgeContribution weight left right x k+b*edgeContribution weight left right y k))+
        (∑ i, (a*vertexLoss (ridge i) (x i)+b*vertexLoss (ridge i) (y i))) := add_le_add e v
    _ = _ := by simp only [Finset.sum_add_distrib,←Finset.mul_sum,graphLoss]; ring

omit [Fintype V] in
theorem remove_segment_fraction (c gap : ℝ) (g0 : 0 ≤ gap)
    (bound : ∀ t : ℝ, 0 < t → t ≤ 1 → (1-t)*c ≤ gap) : c ≤ gap := by
  by_contra! failure
  have cp : 0 < c := g0.trans_lt failure
  let t := (c-gap)/(2*c)
  have denom : 0 < 2*c := by linarith
  have tp : 0 < t := div_pos (sub_pos.mpr failure) denom
  have tbound : t ≤ 1 := (div_le_iff₀ denom).2 (by linarith)
  have inject := bound t tp tbound
  have eq : t*(2*c)=c-gap := div_mul_cancel₀ _ denom.ne'
  nlinarith [inject,eq]

theorem sublevel_objective_gap_controls_log_distance (edges : Finset A) (left right : A → V) (weight : A → ℝ)
    (ridge : V → ℝ) (budget minimum : ℝ)
    (nonnegative : ∀ e ∈ edges, 0 ≤ weight e) (minPos : 0 < minimum) (budgetPos : 0 < budget)
    (ridgeBound : ∀ i, minimum ≤ ridge i) (incident : ∀ i, ∃ e ∈ edges, left e=i ∨ right e=i)
    (z x : V → ℝ) (hz : z ∈ sublevel edges left right weight ridge budget)
    (hx : x ∈ sublevel edges left right weight ridge budget)
    (best : IsMinOn (graphLoss edges left right weight ridge) (sublevel edges left right weight ridge budget) z) :
    (modulusVal minimum budget/2)*(∑ i,(z i-x i)^2) ≤
      graphLoss edges left right weight ridge x-graphLoss edges left right weight ridge z := by
  let F := graphLoss edges left right weight ridge
  let c := (modulusVal minimum budget/2)*(∑ i,(z i-x i)^2)
  let gap := F x-F z
  change c ≤ gap
  refine remove_segment_fraction c gap (sub_nonneg.mpr (best hx)) ?_
  intro t tp tle
  have leftNonneg : 0 ≤ 1-t := sub_nonneg.mpr tle
  have sum : (1-t)+t=1 := sub_add_cancel _ _
  have member := sublevel_convex edges left right weight ridge budget nonnegative
    (fun i => minPos.trans_le (ridgeBound i)) hz hx leftNonneg tp.le sum
  have min := best member
  have convex := sublevel_strong_jensen edges left right weight ridge budget minimum
    nonnegative minPos budgetPos ridgeBound incident z x hz hx (1-t) t leftNonneg tp.le sum
  have shape : F z+t*((1-t)*c) ≤ (1-t)*F z+t*F x := by
    calc
      _ ≤ F ((1-t)•z+t•x)+t*((1-t)*c) := add_le_add_right min _
      _ = F ((1-t)•z+t•x)+(modulusVal minimum budget/2)*(1-t)*t*(∑ i,(z i-x i)^2) := by
        unfold c
        ring
      _ ≤ _ := convex
  have gated : t*((1-t)*c) ≤ t*gap := by
    calc
      _ = F z+t*((1-t)*c)-F z := by ring
      _ ≤ (1-t)*F z+t*F x-F z := sub_le_sub_right shape _
      _ = _ := by unfold gap; ring
  exact le_of_mul_le_mul_left gated tp

end KAM.LogRidgeSublevel
