import TiedWrite
import Mathlib.Topology.Algebra.InfiniteSum.Basic

namespace KAM.HardRouteJump

variable {I V A : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]

/-- Within a fixed finite nonempty route, changes in scores give a continuous write. -/
theorem fixed_route_softmax_continuous (route : Finset I) (nonempty : route.Nonempty)
    (temperature : ℝ) (v : I → V) :
    Continuous (fun scores : I → ℝ => routeSoftmax route scores temperature v) := by
  have expContinuous (i : I) :
      Continuous (fun scores : I → ℝ => Real.exp (scores i / temperature)) := by
    have evaluated : Continuous (fun scores : I → ℝ => scores i) := continuous_apply i
    exact Real.continuous_exp.comp (evaluated.div_const temperature)
  have massContinuous :
      Continuous (fun scores : I → ℝ => ∑ i ∈ route, Real.exp (scores i / temperature)) :=
    continuous_finset_sum route (fun i _ => expContinuous i)
  have massNonzero (scores : I → ℝ) :
      (∑ i ∈ route, Real.exp (scores i / temperature)) ≠ 0 :=
    (Finset.sum_pos (fun i _ => Real.exp_pos (scores i / temperature)) nonempty).ne'
  have numeratorContinuous :
      Continuous (fun scores : I → ℝ => ∑ i ∈ route, Real.exp (scores i / temperature) • v i) :=
    continuous_finset_sum route (fun i _ => (expContinuous i).smul continuous_const)
  exact (massContinuous.inv₀ massNonzero).smul numeratorContinuous

variable [DecidableEq I]

/-- The two fixed-route branches have distinct limiting writes at the same tied scores
when the replacement values differ. Each hypothesis describes score convergence on its branch. -/
theorem tied_route_distinct_branch_limits (common : Finset I) (scores : A → I → ℝ)
    (regimeI regimeJ : Filter A) (boundary : I → ℝ) (temperature : ℝ) (v : I → V)
    (i j : I) (hi : i ∉ common) (hj : j ∉ common) (tieScore : boundary i = boundary j)
    (differentValues : v i ≠ v j)
    (approachI : Filter.Tendsto scores regimeI (nhds boundary))
    (approachJ : Filter.Tendsto scores regimeJ (nhds boundary)) :
    Filter.Tendsto (fun x => routeSoftmax (insert i common) (scores x) temperature v) regimeI
      (nhds (routeSoftmax (insert i common) boundary temperature v)) ∧
    Filter.Tendsto (fun x => routeSoftmax (insert j common) (scores x) temperature v) regimeJ
      (nhds (routeSoftmax (insert j common) boundary temperature v)) ∧
    routeSoftmax (insert i common) boundary temperature v ≠
      routeSoftmax (insert j common) boundary temperature v := by
  have continuousI := fixed_route_softmax_continuous (insert i common)
    ⟨i, Finset.mem_insert_self _ _⟩ temperature v
  have continuousJ := fixed_route_softmax_continuous (insert j common)
    ⟨j, Finset.mem_insert_self _ _⟩ temperature v
  exact ⟨continuousI.continuousAt.tendsto.comp approachI,
    continuousJ.continuousAt.tendsto.comp approachJ,
    (tied_score_route_jump_nonzero_iff common boundary temperature v i j hi hj tieScore).mpr
      differentValues⟩

end KAM.HardRouteJump
