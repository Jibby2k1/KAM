import LogRidgeScalar
import Mathlib.Topology.Order.LeftRightNhds

namespace KAM.LogRidgeExit

open Set Filter
open scoped Topology
open LogRidgeScalar

noncomputable def pairLoss (ridge a b : ℝ) : ℝ :=
  edgeLoss (a+b)+vertexLoss ridge a+vertexLoss ridge b

noncomputable def partialLeft (ridge a b : ℝ) : ℝ :=
  Real.exp (a+b)*(Real.exp (a+b)-1)+ridge*Real.exp (2*a)

theorem pair_loss_ray_derivative (ridge a b d e : ℝ) :
    HasDerivAt (fun t => pairLoss ridge (a+t*d) (b+t*e))
      (partialLeft ridge a b*d+partialLeft ridge b a*e) (0 : ℝ) := by
  have line (z slope : ℝ) : HasDerivAt (fun t : ℝ => z+t*slope) slope 0 := by
    simpa using ((hasDerivAt_id' (0 : ℝ)).mul_const slope).const_add z
  have left := line a d
  have right := line b e
  have ra := (vertex_derivative ridge a).comp_of_eq 0 left (by simp)
  have rb := (vertex_derivative ridge b).comp_of_eq 0 right (by simp)
  have ed := (edge_derivative (a+b)).comp_of_eq 0 (HasDerivAt.add left right) (by simp)
  have fused :=
    HasDerivAt.add (HasDerivAt.add ed ra) rb
  convert fused using 1
  unfold partialLeft
  rw [add_comm b a]
  ring

noncomputable def boundaryLeft : ℝ := Real.log 2
noncomputable def boundaryRight : ℝ := Real.log (1/4)

theorem boundary_is_feasible : boundaryLeft+boundaryRight=edgeFloor := by
  apply Real.exp_injective
  rw [Real.exp_add,edge_floor_score,boundaryLeft,boundaryRight,
    Real.exp_log (by norm_num : (0:ℝ)<2),Real.exp_log (by norm_num : (0:ℝ)<1/4)]
  norm_num

theorem boundary_partials_exact :
    partialLeft (1/8) boundaryLeft boundaryRight=1/4 ∧
    partialLeft (1/8) boundaryRight boundaryLeft= -(31/128) := by
  have swapped : boundaryRight+boundaryLeft=edgeFloor := by rw [add_comm,boundary_is_feasible]
  constructor
  · rw [partialLeft,boundary_is_feasible,edge_floor_score,two_mul,Real.exp_add,boundaryLeft,
      Real.exp_log (by norm_num : (0:ℝ)<2)]
    norm_num
  · rw [partialLeft,swapped,edge_floor_score,two_mul,Real.exp_add,boundaryRight,
      Real.exp_log (by norm_num : (0:ℝ)<1/4)]
    norm_num

theorem any_positive_plain_log_step_leaves_half_product (eta : ℝ) (positive : 0 < eta) :
    (boundaryLeft-eta*partialLeft (1/8) boundaryLeft boundaryRight)+
      (boundaryRight-eta*partialLeft (1/8) boundaryRight boundaryLeft) < edgeFloor := by
  rw [boundary_partials_exact.1,boundary_partials_exact.2]
  linarith [boundary_is_feasible]

noncomputable def boundaryPath (eta : ℝ) : ℝ :=
  pairLoss (1/8)
    (boundaryLeft-eta*partialLeft (1/8) boundaryLeft boundaryRight)
    (boundaryRight-eta*partialLeft (1/8) boundaryRight boundaryLeft)

theorem boundary_loss_directional_derivative_exact : HasDerivAt boundaryPath (-(1985/16384)) 0 := by
  have h := pair_loss_ray_derivative (1/8) boundaryLeft boundaryRight (-(1/4)) (31/128)
  rw [boundary_partials_exact.1,boundary_partials_exact.2] at h
  norm_num at h
  convert h using 1
  funext eta
  rw [boundaryPath,boundary_partials_exact.1,boundary_partials_exact.2]
  congr 1
  ring

theorem negative_derivative_decreases_to_right (f : ℝ → ℝ) (d : ℝ) (negative : d < 0)
    (hf : HasDerivAt f d 0) :
    ∃ limit > 0, ∀ eta, 0 < eta → eta < limit → f eta < f 0 := by
  have h : Tendsto (slope f 0) (𝓝[>] 0) (𝓝 d) :=
    (hasDerivWithinAt_iff_tendsto_slope' (show (0:ℝ) ∉ Ioi 0 by simp)).mp hf.hasDerivWithinAt
  have he : {eta | slope f 0 eta < 0} ∈ 𝓝[>] (0:ℝ) := h (Iio_mem_nhds negative)
  obtain ⟨limit,hp,interval⟩ := mem_nhdsGT_iff_exists_Ioo_subset.mp he
  refine ⟨limit,hp,?_⟩
  intro eta ep el
  have hneg : slope f 0 eta < 0 := interval ⟨ep,el⟩
  rw [slope_def_field,sub_zero] at hneg
  exact sub_neg.mp (by simpa only [zero_mul] using (div_lt_iff₀ ep).mp hneg)

theorem log_gradient_can_descend_and_leave :
    ∃ limit > 0, ∀ eta, 0 < eta → eta < limit → boundaryPath eta < boundaryPath 0 ∧
      (boundaryLeft-eta*partialLeft (1/8) boundaryLeft boundaryRight)+
        (boundaryRight-eta*partialLeft (1/8) boundaryRight boundaryLeft) < edgeFloor := by
  obtain ⟨limit,hp,drop⟩ := negative_derivative_decreases_to_right boundaryPath _ (by norm_num)
    boundary_loss_directional_derivative_exact
  exact ⟨limit,hp,fun eta positive within => ⟨drop eta positive within,
    any_positive_plain_log_step_leaves_half_product eta positive⟩⟩

end KAM.LogRidgeExit
