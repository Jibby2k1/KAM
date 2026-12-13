import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! A discrete cubic approximation certificate for the half-step estimate. -/
namespace HalfStep
noncomputable section

def estimate (G : ℝ → ℝ) (S : ℝ) := S/2 + (G 1 + G (-1))/8
def cubic (S B C t : ℝ) := S*t + B*t^2 + C*t^3
def residual (G : ℝ → ℝ) (S B C t : ℝ) := G t - cubic S B C t
def bounded (G : ℝ → ℝ) (S B C M t : ℝ) :=
  |residual G S B C t| ≤ M*|t|^4/24

structure Samples (G : ℝ → ℝ) (S B C M : ℝ) : Prop where
  origin : G 0 = 0
  nonneg : 0 ≤ M
  half : bounded G S B C M (1/2)
  plus : bounded G S B C M 1
  minus : bounded G S B C M (-1)

variable {G : ℝ → ℝ} {S B C M K : ℝ}

theorem decomposition (G : ℝ → ℝ) (S B C : ℝ) :
    G (1/2) - estimate G S - C/8 = residual G S B C (1/2)
      - (residual G S B C 1 + residual G S B C (-1))/8 := by
  unfold estimate residual cubic
  ring

theorem remainder (h : Samples G S B C M) :
    |G (1/2) - estimate G S - C/8| ≤ 5*M/384 := by
  rw [decomposition G S B C]
  have a := abs_le.mp h.half
  have b := abs_le.mp h.plus
  have c := abs_le.mp h.minus
  norm_num [abs_of_nonneg (by norm_num : (0:ℝ) ≤ 1/2)] at a b c
  rw [abs_le]
  constructor <;> linarith [a.1,a.2,b.1,b.2,c.1,c.2]

theorem departure (h : Samples G S B C M) (hc : |C| ≤ K/6) :
    |G (1/2) - estimate G S| ≤ K/48 + 5*M/384 := by
  have ht := abs_le.mp (remainder h)
  have hb := abs_le.mp hc
  rw [abs_le]
  constructor <;> linarith [ht.1,ht.2,hb.1,hb.2]

theorem quartic (S B C D : ℝ) :
    let G := fun t => cubic S B C t + D*t^4
    G (1/2) - estimate G S - C/8 = -3*D/16 := by
  unfold estimate cubic
  ring

/-- An eighth degree polynomial whose multiplier is +1 at the half step
and -1 at the two endpoints, without leaving [-1,1] between them. -/
def factor (t : ℝ) := 1 - (32/9)*(t^2 - 1/4)^2
def exampleGain (S B C M t : ℝ) := cubic S B C t + (M*t^4/24)*factor t

theorem factor_bound {t : ℝ} (ht : |t| ≤ 1) : |factor t| ≤ 1 := by
  have h := abs_le.mp ht
  have h1 : t^2 ≤ 1 := by nlinarith [mul_nonneg (sub_nonneg.mpr h.2) (sub_nonneg.mpr h.1)]
  have h2 : (t^2-1/4)^2 ≤ 9/16 := by
    nlinarith [mul_nonneg (sub_nonneg.mpr h1) (add_nonneg (sq_nonneg t) (by norm_num : (0:ℝ) ≤ 1/2))]
  rw [abs_le]
  unfold factor
  constructor <;> linarith [sq_nonneg (t^2-1/4)]

theorem example_bound (S B C : ℝ) (hm : 0 ≤ M) {t : ℝ} (ht : |t| ≤ 1) :
    bounded (exampleGain S B C M) S B C M t := by
  unfold bounded residual exampleGain
  rw [add_sub_cancel_left, abs_mul]
  have h : 0 ≤ M*t^4/24 := by positivity
  rw [abs_of_nonneg h, ← abs_pow, abs_of_nonneg (by positivity : 0 ≤ t^4)]
  exact mul_le_of_le_one_right h (factor_bound ht)

theorem example_samples (S B C : ℝ) (hm : 0 ≤ M) :
    Samples (exampleGain S B C M) S B C M := by
  refine ⟨?_,hm,example_bound S B C hm (by rw [abs_le]; norm_num),example_bound S B C hm (by norm_num),
    example_bound S B C hm (by norm_num)⟩
  norm_num [exampleGain,cubic]

theorem example_error (S B C M : ℝ) :
    let G := exampleGain S B C M
    G (1/2) - estimate G S - C/8 = 5*M/384 := by
  dsimp only [estimate,exampleGain,cubic,factor]
  ring

theorem sharp (S B : ℝ) (hk : 0 ≤ K) (hm : 0 ≤ M) :
    ∃ G, Samples G S B (K/6) M ∧ |K/6| ≤ K/6 ∧
      |G (1/2) - estimate G S - (K/6)/8| = 5*M/384 ∧
      |G (1/2) - estimate G S| = K/48 + 5*M/384 := by
  let G := exampleGain S B (K/6) M
  have h : G (1/2) - estimate G S - (K/6)/8 = 5*M/384 := example_error S B (K/6) M
  refine ⟨G,example_samples _ _ _ hm,(abs_of_nonneg (by positivity)).le,?_,?_⟩
  · rw [h, abs_of_nonneg (by positivity : 0 ≤ 5*M/384)]
  · have he : G (1/2) - estimate G S = K/48 + 5*M/384 := by linarith
    rw [he, abs_of_nonneg (by positivity : 0 ≤ K/48 + 5*M/384)]

end
end HalfStep
#print axioms HalfStep.decomposition
#print axioms HalfStep.remainder
#print axioms HalfStep.departure
#print axioms HalfStep.quartic
#print axioms HalfStep.factor_bound
#print axioms HalfStep.example_bound
#print axioms HalfStep.example_samples
#print axioms HalfStep.example_error
#print axioms HalfStep.sharp
