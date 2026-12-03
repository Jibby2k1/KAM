import SuffixResponse
import Mathlib.Tactic.Module

namespace KAM.SuffixWriteResponse

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

noncomputable def centerShift (p n : E) : E := (1/2 : ℝ) • (p+n)
noncomputable def halfSeparation (p n : E) : E := (1/2 : ℝ) • (p-n)

theorem represented_pair_recentering (F : E → ℝ) (x p n : E) :
    let m := centerShift p n
    let d := halfSeparation p n
    (F (x+p)-F (x+n))/2 = odd F (x+m) d ∧
    (F (x+p)+F (x+n))/2-F x = bend F (x+m) d + (F (x+m)-F x) := by
  dsimp only
  have lp : x+centerShift p n+halfSeparation p n = x+p := by
    unfold centerShift halfSeparation
    module
  have ln : x+centerShift p n-halfSeparation p n = x+n := by
    unfold centerShift halfSeparation
    module
  rw [odd,bend,lp,ln]
  exact ⟨rfl,by ring⟩

theorem represented_odd_to_nominal_bound (F : E → ℝ) (x p n u : E)
    (D0 Dm : E →L[ℝ] ℝ) (L : ℝ)
    (symBound : |odd F (x+centerShift p n) (halfSeparation p n)-Dm (halfSeparation p n)| ≤
      L*‖halfSeparation p n‖^2/2)
    (anchorBound : ‖Dm-D0‖ ≤ L*‖centerShift p n‖) :
    |(F (x+p)-F (x+n))/2-D0 u| ≤ L*‖halfSeparation p n‖^2/2 +
      L*‖centerShift p n‖*‖halfSeparation p n‖ + ‖D0‖*‖halfSeparation p n-u‖ := by
  let d := halfSeparation p n
  let m := centerShift p n
  have middle : |Dm d-D0 d| ≤ L*‖m‖*‖d‖ := by
    rw [← Real.norm_eq_abs,← ContinuousLinearMap.sub_apply]
    exact ((Dm-D0).le_opNorm d).trans (mul_le_mul_of_nonneg_right anchorBound (norm_nonneg _))
  have delta : |D0 d-D0 u| ≤ ‖D0‖*‖d-u‖ := by
    rw [← Real.norm_eq_abs,← map_sub]
    exact D0.le_opNorm _
  rw [(represented_pair_recentering F x p n).1]
  change |odd F (x+m) d-D0 u| ≤ L*‖d‖^2/2 + L*‖m‖*‖d‖ + ‖D0‖*‖d-u‖
  rcases abs_le.mp symBound with ⟨s0,s1⟩
  rcases abs_le.mp middle with ⟨m0,m1⟩
  rcases abs_le.mp delta with ⟨d0,d1⟩
  exact abs_le.mpr ⟨by linarith only [s0,m0,d0],by linarith only [s1,m1,d1]⟩

end KAM.SuffixWriteResponse
