import GibbsRow
import Mathlib.Analysis.SpecialFunctions.Log.Deriv

open Real Finset Coupled
noncomputable section
namespace ScoreCorrection
variable {V : Type*} [Fintype V] {p : V → ℝ}

def logits (p d : V → ℝ) := fun v => log (p v) + d v
def updated (p d : V → ℝ) := soft (logits p d)
def price (p d : V → ℝ) := kl p (updated p d)
def saving (p : V → ℝ) (y : V) (d : V → ℝ) := log (updated p d y) - log (p y)

variable [Nonempty V]

theorem price_formula (hs : ∑ v, p v = 1) (d : V → ℝ) :
    price p d = log (normalizer (logits p d)) - weighted p d := by
  rw [row_identity hs]
  simp only [price, updated, entropy, sum_neg_distrib, weighted, logits, mul_add,
    sum_add_distrib]
  ring

theorem price_nonneg (hp : ∀ v, 0 < p v) (hs : ∑ v, p v = 1) (d : V → ℝ) :
    0 ≤ price p d := kl_nonneg (fun v => (hp v).le) hs _

theorem saving_formula (p d : V → ℝ) (y : V) :
    saving p y d = d y - log (normalizer (logits p d)) := by
  rw [saving, updated, soft_log]
  unfold logits
  ring

theorem price_zero (hp : ∀ v, 0 < p v) (hs : ∑ v, p v = 1) (d : V → ℝ) :
    price p d = 0 ↔ ∃ c : ℝ, ∀ v, d v = c := by
  rw [price, updated, kl_zero (fun v => (hp v).le) hs]
  constructor
  · intro he
    refine ⟨log (normalizer (logits p d)), fun v => ?_⟩
    have ht := congrArg log (congrFun he v)
    rw [soft_log, logits] at ht
    linarith
  · rintro ⟨c, hc⟩
    funext v
    have hn : normalizer (logits p d) = exp c := by
      simp only [normalizer, logits, hc, exp_add, exp_log (hp _), ← sum_mul, hs, one_mul]
    rw [soft, hn, logits, hc, exp_add, exp_log (hp v)]
    exact (mul_div_cancel_right₀ _ (exp_pos _).ne').symm

variable [DecidableEq V]
def residual (p : V → ℝ) (y : V) (v : V) := (if v = y then 1 else 0) - p v
def alignment (p : V → ℝ) (y : V) (d : V → ℝ) := weighted (residual p y) d

omit [Nonempty V] in
theorem residual_sum (hs : ∑ v, p v = 1) (y : V) : ∑ v, residual p y v = 0 := by
  simp [residual, sum_sub_distrib, hs]

omit [Nonempty V] in
theorem alignment_formula (p d : V → ℝ) (y : V) :
    alignment p y d = d y - weighted p d := by
  simp [alignment, weighted, residual, sub_mul, ite_mul, sum_sub_distrib]

theorem finite_saving (hs : ∑ v, p v = 1) (y : V) (d : V → ℝ) :
    saving p y d = alignment p y d - price p d := by
  rw [alignment_formula, saving_formula, price_formula hs]
  ring

theorem wins_iff (hs : ∑ v, p v = 1) (y : V) (d : V → ℝ) :
    0 < saving p y d ↔ price p d < alignment p y d := by
  rw [finite_saving hs, sub_pos]

theorem initial_derivative (hp : ∀ v, 0 < p v) (hs : ∑ v, p v = 1)
    (y : V) (d : V → ℝ) :
    HasDerivAt (fun a => saving p y (fun v => a * d v)) (alignment p y d) 0 := by
  let Z := fun a : ℝ => normalizer (logits p (fun v => a * d v))
  have hn : Z 0 = 1 := by
    simp only [Z, normalizer, logits, zero_mul, add_zero, exp_log (hp _), hs]
  have he (v : V) : HasDerivAt (fun a : ℝ => exp (log (p v) + a * d v))
      (p v * d v) 0 := by
    simpa only [one_mul, zero_mul, add_zero, exp_log (hp v)] using
      (((hasDerivAt_id' (0 : ℝ)).mul_const (d v)).const_add (log (p v))).exp
  have hz : HasDerivAt Z (weighted p d) 0 :=
    HasDerivAt.fun_sum (u := univ) (fun v _ => he v)
  simp only [saving_formula, alignment_formula]
  refine (((hasDerivAt_id' (0 : ℝ)).mul_const (d y)).sub
    (hz.log (by rw [hn]; exact one_ne_zero))).congr_deriv ?_
  rw [hn, div_one, one_mul]

end ScoreCorrection
#print axioms ScoreCorrection.price_formula
#print axioms ScoreCorrection.price_nonneg
#print axioms ScoreCorrection.saving_formula
#print axioms ScoreCorrection.price_zero
#print axioms ScoreCorrection.residual_sum
#print axioms ScoreCorrection.alignment_formula
#print axioms ScoreCorrection.finite_saving
#print axioms ScoreCorrection.wins_iff
#print axioms ScoreCorrection.initial_derivative
