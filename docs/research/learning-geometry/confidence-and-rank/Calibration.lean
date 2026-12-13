import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

/-! Vocabulary temperature and the local predictive Fisher metric. -/
namespace Calibration
noncomputable section
open Finset
variable {I : Type*} [Fintype I]

/-- Flatten context × vocabulary. Center each vector within each context first. -/
def dot (p x y : I → ℝ) : ℝ := ∑ i, p i * x i * y i
def residual (x z : I → ℝ) (a : ℝ) := fun i => x i - a * z i
def loss (p x z : I → ℝ) (a : ℝ) := dot p (residual x z a) (residual x z a)
def alpha (p x z : I → ℝ) := dot p x z / dot p z z

variable (p x z : I → ℝ)
theorem expand (a : ℝ) :
    loss p x z a = dot p x x - 2*a*dot p x z + a^2*dot p z z := by
  unfold loss residual dot
  rw [mul_sum, mul_sum, ← sum_sub_distrib, ← sum_add_distrib]
  apply sum_congr rfl
  intros
  ring

theorem nonnegative (hp : ∀ i, 0 ≤ p i) : 0 ≤ dot p x x := by
  apply sum_nonneg
  intro i _
  rw [mul_assoc, ← sq]
  exact mul_nonneg (hp i) (sq_nonneg _)

theorem degenerate (hp : ∀ i, 0 ≤ p i) (h : dot p z z = 0) (a : ℝ) :
    loss p x z a = dot p x x := by
  have h0 : ∀ i ∈ univ, p i * z i * z i = 0 := by
    apply (sum_eq_zero_iff_of_nonneg _).mp h
    intro i _
    rw [mul_assoc, ← sq]
    exact mul_nonneg (hp i) (sq_nonneg _)
  have h1 : dot p x z = 0 := by
    apply sum_eq_zero
    intro i hi
    rcases mul_eq_zero.mp (h0 i hi) with h2 | h2
    · rw [mul_right_comm, h2, zero_mul]
    · rw [h2, mul_zero]
  rw [expand, h, h1]
  ring

variable (hz : 0 < dot p z z)
include hz

theorem orthogonal : dot p (residual x z (alpha p x z)) z = 0 := by
  have h : dot p (residual x z (alpha p x z)) z =
      dot p x z - alpha p x z * dot p z z := by
    unfold dot residual
    rw [mul_sum, ← sum_sub_distrib]
    apply sum_congr rfl
    intros
    ring
  rw [h, alpha, div_mul_cancel₀ _ hz.ne', sub_self]

theorem square_completion (a : ℝ) :
    loss p x z a = loss p x z (alpha p x z) + dot p z z * (a-alpha p x z)^2 := by
  rw [expand, expand]
  unfold alpha
  have h := hz.ne'
  field_simp
  ring

theorem pythagoras :
    dot p x x = loss p x z (alpha p x z) + dot p z z * (alpha p x z)^2 := by
  have h := square_completion p x z hz 0
  rw [expand] at h
  simpa using h

theorem minimum (a : ℝ) :
    loss p x z (alpha p x z) ≤ loss p x z a := by
  rw [square_completion p x z hz a]
  exact le_add_of_nonneg_right (mul_nonneg hz.le (sq_nonneg _))

theorem unique (a : ℝ) :
    loss p x z a = loss p x z (alpha p x z) ↔ a = alpha p x z := by
  rw [square_completion p x z hz a, add_eq_left, mul_eq_zero, sq_eq_zero_iff, sub_eq_zero]
  simp [hz.ne']

omit hz
theorem scale_order (s : ℝ) (hs : 0 < s) (a b : ℝ) : s*a < s*b ↔ a < b := by
  constructor
  · intro h
    by_contra! hc
    exact (not_le.mpr h) (mul_le_mul_of_nonneg_left hc hs.le)
  · exact fun h => mul_lt_mul_of_pos_left h hs

theorem scale_tie (s : ℝ) (hs : 0 < s) (a b : ℝ) : s*a = s*b ↔ a = b :=
  mul_right_inj' hs.ne'

def rank (y : I → ℝ) (i : I) := 1 + (univ.filter (fun j => y i < y j)).card

theorem rank_scale (s : ℝ) (hs : 0 < s) (i : I) :
    rank (fun j => s*z j) i = rank z i := by
  simp [rank,scale_order s hs]

theorem projection_rank (a : ℝ) (ha : 0 < 1+a) (i : I) :
    rank (fun j => (1+a)*z j) i = rank z i :=
  rank_scale z _ ha i

theorem compensated_rank (a : ℝ) (ha : 0 < 1+a) (i : I) :
    rank (fun j => z j / (1+a)) i = rank z i := by
  simpa only [div_eq_mul_inv,mul_comm] using rank_scale z _ (inv_pos.mpr ha) i

theorem subtract_rank (a : ℝ) (ha : a < 1) (i : I) :
    rank (fun j => (1-a)*z j) i = rank z i :=
  rank_scale z _ (sub_pos.mpr ha) i

/-- Exact finite correction for an additive logit displacement d. -/
theorem compensated_difference (v d a : ℝ) (h : 0 < 1+a) :
    (v+d)/(1+a)-v = (d-a*v)/(1+a) := by
  have h0 := h.ne'
  field_simp
  ring

/-- Binary softmax NLL as a function of true-minus-false logit margin. -/
def binaryNLL (m : ℝ) := Real.log (1 + Real.exp (-m))
theorem decreasing : StrictAnti binaryNLL := by
  intro m n h
  exact Real.log_lt_log (add_pos zero_lt_one (Real.exp_pos _))
    (add_lt_add_left (Real.exp_lt_exp.mpr (neg_lt_neg h)) _)

theorem sharper_correct (s m : ℝ) (hs : 1 < s) (hm : 0 < m) :
    binaryNLL (s*m) < binaryNLL m := by
  apply decreasing
  nlinarith

theorem sharper_wrong (s m : ℝ) (hs : 1 < s) (hm : m < 0) :
    binaryNLL m < binaryNLL (s*m) := by
  apply decreasing
  nlinarith

end
end Calibration
#print axioms Calibration.expand
#print axioms Calibration.nonnegative
#print axioms Calibration.degenerate
#print axioms Calibration.orthogonal
#print axioms Calibration.square_completion
#print axioms Calibration.pythagoras
#print axioms Calibration.minimum
#print axioms Calibration.unique
#print axioms Calibration.scale_order
#print axioms Calibration.scale_tie
#print axioms Calibration.rank_scale
#print axioms Calibration.projection_rank
#print axioms Calibration.compensated_rank
#print axioms Calibration.subtract_rank
#print axioms Calibration.compensated_difference
#print axioms Calibration.decreasing
#print axioms Calibration.sharper_correct
#print axioms Calibration.sharper_wrong
