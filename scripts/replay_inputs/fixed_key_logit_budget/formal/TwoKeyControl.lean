import VectorWitness

namespace KAM.ScoreCubeThreshold

noncomputable def twoKeyPayload (i : Bool) : ℝ := if i then 1 else 0

theorem two_key_score_budget_at_boundary :
    cubeSupport (Real.exp (Real.log 2))
      (thresholdCoefficient (logitMass (fun (_ : Bool) => 0)) twoKeyPayload (2/3)) = 0 ∧
    softmaxWrite (fun i : Bool => if i then Real.log 2 else 0) twoKeyPayload = 2/3 := by
  have exp2 : Real.exp (Real.log 2) = 2 := Real.exp_log (by norm_num)
  constructor
  · rw [signed_cube_positive_negative_formula]
    norm_num [thresholdCoefficient,logitMass,twoKeyPayload,Fintype.sum_bool,exp2]
  · norm_num [softmaxWrite,factorWrite,factorMass,logitMass,twoKeyPayload,Fintype.sum_bool,exp2]

/-- Free factors can reach beyond what a shared identical-key score can do. -/
theorem identical_key_write_stays_constant (s : ℝ) :
    softmaxWrite (fun (_ : Bool) => s) twoKeyPayload = 1/2 := by
  norm_num [softmaxWrite,factorWrite,factorMass,logitMass,twoKeyPayload,Fintype.sum_bool]
  field_simp [(Real.exp_pos s).ne']

end KAM.ScoreCubeThreshold
