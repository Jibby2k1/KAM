import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

/-!
For a strictly positive count prior p on a finite vocabulary, add an arbitrary
residual f to log p and renormalize. Include any temperature or gate in f.
For one observed token the saving in nats equals centered residual minus
KL(prior || tilted). Improvement requires its multiplier to beat the prior
average multiplier. These are identities for fixed predictions only.
-/
open Finset Real
namespace Tilt
noncomputable section
variable {ι : Type}
structure Prior (ι : Type) where
  vocab : Finset ι
  p : ι → ℝ
  pos : ∀ i ∈ vocab, 0 < p i
  unit : ∑ i ∈ vocab, p i = 1

variable (P : Prior ι) (f : ι → ℝ)

def Z := ∑ i ∈ P.vocab, P.p i * exp (f i)
def q (y : ι) := P.p y * exp (f y) / Z P f
def mean := ∑ i ∈ P.vocab, P.p i * f i
def cost := log (Z P f) - mean P f
def saving (y : ι) := -log (P.p y) - (-log (q P f y))

theorem positive : 0 < Z P f := by
  have h : P.vocab.Nonempty := by
    by_contra hn
    have he := P.unit
    rw [not_nonempty_iff_eq_empty.mp hn,sum_empty] at he
    norm_num at he
  exact sum_pos (fun i hi => mul_pos (P.pos i hi) (exp_pos _)) h

theorem probability {y : ι} (hy : y ∈ P.vocab) : 0 < q P f y :=
  div_pos (mul_pos (P.pos y hy) (exp_pos _)) (positive P f)

theorem normalized : ∑ i ∈ P.vocab, q P f i = 1 := by
  unfold q
  simp only [div_eq_mul_inv,← sum_mul]
  exact mul_inv_cancel₀ (positive P f).ne'

theorem logit {y : ι} (hy : y ∈ P.vocab) :
    log (q P f y) = log (P.p y) + f y - log (Z P f) := by
  unfold q
  rw [log_div (mul_pos (P.pos y hy) (exp_pos _)).ne' (positive P f).ne',
    log_mul (P.pos y hy).ne' (exp_pos _).ne',log_exp]

theorem decomposition {y : ι} (hy : y ∈ P.vocab) :
    saving P f y = (f y - mean P f) - cost P f := by
  unfold saving cost
  rw [logit P f hy]
  ring

theorem improves_iff {y : ι} (hy : y ∈ P.vocab) :
    0 < saving P f y ↔ Z P f < exp (f y) := by
  rw [decomposition P f hy]
  unfold cost
  rw [← exp_log (positive P f), log_exp,exp_lt_exp]
  constructor <;> intro h <;> linarith

theorem cost_eq_kl :
    cost P f = ∑ i ∈ P.vocab, P.p i * log (P.p i / q P f i) := by
  calc
    _ = ∑ i ∈ P.vocab, (P.p i * log (Z P f) - P.p i * f i) := by
      rw [sum_sub_distrib,← sum_mul,P.unit,one_mul]
      rfl
    _ = _ := by
      refine sum_congr rfl fun i hi => ?_
      rw [log_div (P.pos i hi).ne' (probability P f hi).ne',logit P f hi]
      ring

theorem cost_nonnegative : 0 ≤ cost P f := by
  rw [cost_eq_kl]
  calc
    0 = ∑ i ∈ P.vocab, (P.p i-q P f i) := by
      rw [sum_sub_distrib,P.unit,normalized,sub_self]
    _ ≤ _ := by
      refine sum_le_sum fun i hi => ?_
      have hp := P.pos i hi
      have hq := probability P f hi
      have h := mul_le_mul_of_nonneg_left (log_le_sub_one_of_pos (div_pos hq hp)) hp.le
      rw [log_div hq.ne' hp.ne',mul_sub (P.p i) (q P f i/P.p i),mul_div_cancel₀ _ hp.ne'] at h
      rw [log_div hp.ne' hq.ne']
      linarith

theorem other_law (d : ι → ℝ) (hd : ∑ i ∈ P.vocab, d i = 1) :
    ∑ i ∈ P.vocab, d i * saving P f i =
      (∑ i ∈ P.vocab, (d i-P.p i)*f i) - cost P f := by
  calc
    _ = ∑ i ∈ P.vocab, (d i*f i - d i*(mean P f + cost P f)) := by
      refine sum_congr rfl fun i hi => ?_
      rw [decomposition P f hi]
      ring
    _ = _ := by
      rw [sum_sub_distrib,← sum_mul,hd]
      simp only [sub_mul,sum_sub_distrib]
      unfold mean
      ring
end
end Tilt
#print axioms Tilt.positive
#print axioms Tilt.probability
#print axioms Tilt.normalized
#print axioms Tilt.logit
#print axioms Tilt.decomposition
#print axioms Tilt.improves_iff
#print axioms Tilt.cost_eq_kl
#print axioms Tilt.cost_nonnegative
#print axioms Tilt.other_law
