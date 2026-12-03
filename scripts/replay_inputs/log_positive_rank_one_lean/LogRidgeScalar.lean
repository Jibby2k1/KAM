import Mathlib.Analysis.Convex.Deriv
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

namespace KAM.LogRidgeScalar

noncomputable def edgeLoss (s : ℝ) : ℝ := (Real.exp s - 1)^2/2
noncomputable def vertexLoss (ridge z : ℝ) : ℝ := (ridge/2)*Real.exp (2*z)
noncomputable def edgeFloor : ℝ := -Real.log 2

theorem edge_derivative (s : ℝ) :
    HasDerivAt edgeLoss (Real.exp s*(Real.exp s-1)) s := by
  convert (((Real.hasDerivAt_exp s).sub_const 1).pow 2).div_const 2 using 1
  ring

theorem edge_second_derivative (s : ℝ) :
    HasDerivAt (deriv edgeLoss) (Real.exp s*(2*Real.exp s-1)) s := by
  rw [show deriv edgeLoss = fun t => Real.exp t*(Real.exp t-1) from
    funext fun t => (edge_derivative t).deriv]
  convert (Real.hasDerivAt_exp s).mul ((Real.hasDerivAt_exp s).sub_const 1) using 1
  ring

theorem edge_floor_score : Real.exp edgeFloor = (1/2 : ℝ) := by
  rw [edgeFloor, Real.exp_neg, Real.exp_log (by norm_num : (0:ℝ)<2)]
  norm_num

theorem edge_curvature_nonnegative (s : ℝ) (within : edgeFloor ≤ s) :
    0 ≤ (deriv^[2] edgeLoss) s := by
  have h : (1/2 : ℝ) ≤ Real.exp s := by
    rw [← edge_floor_score]
    exact Real.exp_monotone within
  change 0 ≤ deriv (deriv edgeLoss) s
  rw [(edge_second_derivative s).deriv]
  exact mul_nonneg (Real.exp_pos s).le (by linarith)

theorem edge_curvature_negative_outside (s : ℝ) (below : s < edgeFloor) :
    (deriv^[2] edgeLoss) s < 0 := by
  have h : Real.exp s < (1/2 : ℝ) := by
    rw [← edge_floor_score]
    exact Real.exp_strictMono below
  change deriv (deriv edgeLoss) s < 0
  rw [(edge_second_derivative s).deriv]
  exact mul_neg_of_pos_of_neg (Real.exp_pos s) (by linarith)

theorem edge_convex_half_line : ConvexOn ℝ (Set.Ici edgeFloor) edgeLoss := by
  apply convexOn_of_deriv2_nonneg' (convex_Ici _)
  · have h : Differentiable ℝ edgeLoss := fun x => (edge_derivative x).differentiableAt
    exact h.differentiableOn
  · have h : Differentiable ℝ (deriv edgeLoss) := fun x => (edge_second_derivative x).differentiableAt
    exact h.differentiableOn
  · exact fun s h => edge_curvature_nonnegative s h

theorem vertex_derivative (ridge z : ℝ) :
    HasDerivAt (vertexLoss ridge) (ridge*Real.exp (2*z)) z := by
  have h := (Real.hasDerivAt_exp (2*z)).comp z ((hasDerivAt_id' z).const_mul 2)
  convert h.const_mul (ridge/2) using 1
  ring

theorem vertex_second_derivative (ridge z : ℝ) :
    HasDerivAt (deriv (vertexLoss ridge)) (2*ridge*Real.exp (2*z)) z := by
  rw [show deriv (vertexLoss ridge) = fun t => ridge*Real.exp (2*t) from
    funext fun t => (vertex_derivative ridge t).deriv]
  have h := (Real.hasDerivAt_exp (2*z)).comp z ((hasDerivAt_id' z).const_mul 2)
  convert h.const_mul ridge using 1
  ring

theorem vertex_curvature_positive (ridge z : ℝ) (positive : 0 < ridge) :
    0 < (deriv^[2] (vertexLoss ridge)) z := by
  change 0 < deriv (deriv (vertexLoss ridge)) z
  rw [(vertex_second_derivative ridge z).deriv]
  exact mul_pos (mul_pos (by norm_num) positive) (Real.exp_pos (2*z))

theorem vertex_strict_convex (ridge : ℝ) (positive : 0 < ridge) :
    StrictConvexOn ℝ Set.univ (vertexLoss ridge) := by
  apply strictConvexOn_univ_of_deriv2_pos
  · have h : Differentiable ℝ (vertexLoss ridge) := fun z => (vertex_derivative ridge z).differentiableAt
    exact h.continuous
  · exact fun z => vertex_curvature_positive ridge z positive

noncomputable def oneEdgeRay (ridge s : ℝ) : ℝ := edgeLoss s+ridge*Real.exp s

theorem one_edge_ray_derivative (ridge s : ℝ) :
    HasDerivAt (oneEdgeRay ridge) (Real.exp s*(Real.exp s-1+ridge)) s := by
  have term := (Real.hasDerivAt_exp s).const_mul ridge
  convert HasDerivAt.add (edge_derivative s) term using 1
  ring

theorem one_edge_ray_second_derivative (ridge s : ℝ) :
    HasDerivAt (deriv (oneEdgeRay ridge)) (Real.exp s*(2*Real.exp s-1+ridge)) s := by
  rw [show deriv (oneEdgeRay ridge) = fun t => Real.exp t*(Real.exp t-1+ridge) from
    funext fun t => (one_edge_ray_derivative ridge t).deriv]
  have term := ((Real.hasDerivAt_exp s).sub_const 1).add_const ridge
  convert (Real.hasDerivAt_exp s).mul term using 1
  ring

theorem positive_ridge_ray_negative_curvature_witness :
    (deriv^[2] (oneEdgeRay (1/8))) (Real.log (1/4)) = -(3/32) := by
  change deriv (deriv (oneEdgeRay (1/8))) (Real.log (1/4)) = _
  rw [(one_edge_ray_second_derivative _ _).deriv, Real.exp_log (by norm_num : 0 < (1/4:ℝ))]
  norm_num

theorem one_edge_ray_not_globally_convex : ¬ ConvexOn ℝ Set.univ (oneEdgeRay (1/8)) := by
  intro h
  have hm : Monotone (deriv (oneEdgeRay (1/8))) := by
    intro a b hab
    exact h.monotoneOn_deriv (fun s _ => (one_edge_ray_derivative _ s).differentiableAt)
      (Set.mem_univ a) (Set.mem_univ b) hab
  have nonnegative : 0 ≤ (deriv^[2] (oneEdgeRay (1/8))) (Real.log (1/4)) := hm.deriv_nonneg
  rw [positive_ridge_ray_negative_curvature_witness] at nonnegative
  norm_num at nonnegative

noncomputable def regularLogFactor (rho : ℝ) : ℝ := Real.log (Real.sqrt (1-rho))

theorem uniform_factor_edge_product (rho : ℝ) (lessOne : rho < 1) :
    Real.exp (regularLogFactor rho + regularLogFactor rho) = 1-rho := by
  have basePos : 0 < 1-rho := by linarith
  rw [Real.exp_add, regularLogFactor, Real.exp_log (Real.sqrt_pos.2 basePos), ← sq]
  exact Real.sq_sqrt basePos.le

theorem uniform_factor_feasible (rho : ℝ) (cap : rho ≤ 1/2) :
    edgeFloor ≤ regularLogFactor rho + regularLogFactor rho := by
  apply Real.exp_le_exp.mp
  rw [uniform_factor_edge_product rho (by linarith), edge_floor_score]
  linarith

end KAM.LogRidgeScalar
