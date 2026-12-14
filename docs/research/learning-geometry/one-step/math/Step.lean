import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Data.Real.Sqrt
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

namespace CausalStep
noncomputable section

-- The two bias-corrected moments after a first gradient h and a second g.
def moment (b h g : ℝ) := (b*((1-b)*h) + (1-b)*g)/(1-b^2)

def normalized (g ε : ℝ) :=
  moment (9/10) (1/4) g / (Real.sqrt (moment (19/20) ((1/4)^2) (g^2)) + ε)

theorem stationary (ε : ℝ) :
    normalized (1/4) ε = (1/4) / (1/4 + ε) := by
  have h : moment (19/20) ((1/4)^2) ((1/4)^2) = ((1/4)^2) := by
    unfold moment
    norm_num
  have k : moment (9/10) (1/4) (1/4) = 1/4 := by unfold moment; norm_num
  unfold normalized
  rw [k, h, Real.sqrt_sq (by norm_num : (0 : ℝ) ≤ 1/4)]

theorem larger (ε : ℝ) :
    normalized (1/2) ε = (29/76) / (Real.sqrt (33/208) + ε) := by
  have h : moment (19/20) ((1/4)^2) ((1/2)^2) = 33/208 := by
    unfold moment
    norm_num
  have k : moment (9/10) (1/4) (1/2) = 29/76 := by unfold moment; norm_num
  unfold normalized
  rw [k, h]

theorem reversal (ε : ℝ) (he : 0 ≤ ε) (hs : ε ≤ 1/40) :
    normalized (1/2) ε < normalized (1/4) ε := by
  rw [larger, stationary]
  apply (div_lt_div_iff₀ (by positivity) (by positivity)).mpr
  have sq : (Real.sqrt (33/208))^2 = 33/208 := Real.sq_sqrt (by norm_num)
  have lo : (15:ℝ)/38 < Real.sqrt (33/208) := by
    by_contra! bad
    nlinarith [Real.sqrt_nonneg (33/208)]
  linarith

-- Held-out two-token conditional loss, where the incorrect logit is z.
def loss (z : ℝ) := Real.log (1 + Real.exp z)

theorem increasing : StrictMono loss := by
  intro x y h
  exact Real.log_lt_log (by positivity) (add_lt_add_left (Real.exp_lt_exp.mpr h) 1)

theorem adamFails (ε η base c : ℝ) (he : 0 ≤ ε) (hs : ε ≤ 1/40)
    (hη : 0 < η) (hc : 0 < c) :
    0 < (1/2-1/4)*c ∧
    loss (base - η*(1/2)) < loss (base - η*(1/4)) ∧
    loss (base - η*normalized (1/4) ε) < loss (base - η*normalized (1/2) ε) := by
  refine ⟨by linarith, increasing (by linarith), increasing ?_⟩
  exact sub_lt_sub_left (mul_lt_mul_of_pos_left (reversal ε he hs) hη) base

-- Decomposition of the actual update, including any clipping in g and g'.
theorem momentSplit (m m' v v' ε : ℝ) (hv : 0 < v + ε) (hv' : 0 < v' + ε) :
    m' / (v' + ε) - m / (v + ε) =
    (m'-m)/(v'+ε) - m*(v'-v)/((v+ε)*(v'+ε)) := by
  field_simp
  ring

-- A positive linearized saving p predicts the sign whenever the absolute
-- remainder bound b is smaller. No smoothness is assumed implicitly.
theorem signMargin (before after p b : ℝ)
    (h : |before-after-p| ≤ b) (margin : b < p) : after < before := by
  linarith [(abs_le.mp h).1]

-- For losses at a common baseline, block only, complement only, and both.
def interaction (a b c d : ℝ) := d-b-c+a

theorem restorationRemoval (a b c d : ℝ) :
    (a-b) - (c-d) = interaction a b c d ∧
    (a-c) - (b-d) = interaction a b c d ∧
    a-d = (a-b)+(a-c)-interaction a b c d := by
  unfold interaction
  exact ⟨by ring, by ring, by ring⟩

-- The two possible orders average to a symmetric allocation of joint saving.
theorem orderAverage (a b c d : ℝ) :
    ((a-b)+(c-d))/2 + ((a-c)+(b-d))/2 = a-d ∧
    ((a-b)+(c-d))/2 = (a-b)-interaction a b c d/2 := by
  unfold interaction
  exact ⟨by ring, by ring⟩

def quad (base p q r s t x y : ℝ) :=
  base - p*x - q*y + r*x^2/2 + s*y^2/2 + t*x*y

theorem mixed (base p q r s t x y : ℝ) :
    interaction (quad base p q r s t 0 0) (quad base p q r s t x 0)
      (quad base p q r s t 0 y) (quad base p q r s t x y) = t*x*y := by
  unfold interaction quad
  ring

-- A globally nonnegative convex quadratic gives different restoration and
-- removal signs even when both single-block edits have strictly positive savings.
theorem squareExample :
    let f := fun (x y : ℝ) => (1-x-y)^2
    0 < f 0 0 - f 1 0 ∧ f 0 1 - f 1 1 < 0 ∧ f 1 1 = f 0 0 := by
  norm_num

end
end CausalStep
#print axioms CausalStep.stationary
#print axioms CausalStep.larger
#print axioms CausalStep.reversal
#print axioms CausalStep.increasing
#print axioms CausalStep.adamFails
#print axioms CausalStep.momentSplit
#print axioms CausalStep.signMargin
#print axioms CausalStep.restorationRemoval
#print axioms CausalStep.orderAverage
#print axioms CausalStep.mixed
#print axioms CausalStep.squareExample
