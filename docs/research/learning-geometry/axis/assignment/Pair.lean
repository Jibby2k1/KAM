import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith

open Real
noncomputable section
namespace PairChoice
variable {X T K D : Type*} (s : X → T → ℝ) (i j : X) (a b : T)

def margin := s i a + s j b - s i b - s j a
def mass := exp (s i a) * exp (s j b)
def probability := mass s i j a b / (mass s i j a b + mass s i j b a)

theorem cancel (r : X → ℝ) (u : T → ℝ) (k : X → K) (L : K → T → ℝ)
    (h : k i = k j) :
    margin (fun x t => s x t + r x + u t + L (k x) t) i j a b =
      margin s i j a b := by
  dsimp only [margin]
  rw [h]
  ring

theorem readout [Fintype D] (h : X → D → ℝ) (w : T → D → ℝ) (u : T → ℝ) :
    margin (fun x t => (∑ d, h x d * w t d) + u t) i j a b =
      ∑ d, (h i d - h j d) * (w a d - w b d) := by
  simp only [margin, sub_mul, mul_sub, Finset.sum_sub_distrib]
  ring

theorem ratio :
    exp (-margin s i j a b) = mass s i j b a / mass s i j a b := by
  unfold margin mass
  rw [← exp_add, ← exp_add, ← exp_sub]
  congr 1
  ring

theorem logistic :
    probability s i j a b = (1 + exp (-margin s i j a b))⁻¹ := by
  have hn : mass s i j a b ≠ 0 :=
    (mul_pos (exp_pos _) (exp_pos _)).ne'
  rw [ratio, ← div_self hn, ← add_div, inv_div, probability]

theorem normalized (Z : X → ℝ) (hz : ∀ x, 0 < Z x) :
    let p := fun x t => exp (s x t) / Z x
    p i a * p j b / (p i a * p j b + p i b * p j a) = probability s i j a b := by
  dsimp only [probability, mass]
  have hi := (hz i).ne'
  have hj := (hz j).ne'
  field_simp

theorem log_loss :
    -log (probability s i j a b) / log 2 = log (1 + exp (-margin s i j a b)) / log 2 := by
  rw [logistic, log_inv, neg_neg]

theorem rank :
    probability s i j a b > probability s i j b a ↔ margin s i j a b > 0 := by
  have ha : 0 < mass s i j a b := mul_pos (exp_pos _) (exp_pos _)
  have hb : 0 < mass s i j b a := mul_pos (exp_pos _) (exp_pos _)
  unfold probability
  rw [add_comm (mass s i j b a), gt_iff_lt, div_lt_div_iff_of_pos_right (add_pos ha hb)]
  unfold mass margin
  rw [← exp_add, ← exp_add, exp_lt_exp]
  constructor <;> intro h <;> linarith

theorem equal_token :
    margin s i j a a = 0 ∧ probability s i j a a = 1 / 2 := by
  have h : margin s i j a a = 0 := by unfold margin; ring
  exact ⟨h, by rw [logistic, h, neg_zero, exp_zero, one_add_one_eq_two, one_div]⟩

theorem equal_prefix :
    margin s i i a b = 0 ∧ probability s i i a b = 1 / 2 := by
  have h : margin s i i a b = 0 := by unfold margin; ring
  exact ⟨h, by rw [logistic, h, neg_zero, exp_zero, one_add_one_eq_two, one_div]⟩

end PairChoice
#print axioms PairChoice.cancel
#print axioms PairChoice.readout
#print axioms PairChoice.ratio
#print axioms PairChoice.logistic
#print axioms PairChoice.normalized
#print axioms PairChoice.log_loss
#print axioms PairChoice.rank
#print axioms PairChoice.equal_token
#print axioms PairChoice.equal_prefix
