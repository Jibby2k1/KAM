import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

noncomputable section
namespace Smoothing
open Finset
variable {V : Type*}

def mix (p t : V → ℝ) (a : ℝ) (i : V) := (1-a)*p i + a*t i

section Risk
variable [Fintype V]
def loss (p q : V → ℝ) := ∑ i, p i * (-Real.log (q i))
def full (p : V → ℝ) := (∀ i, 0 < p i) ∧ ∑ i, p i = 1

theorem weighted_loss (p t q : V → ℝ) (a : ℝ) :
    (1-a)*loss p q + a*loss t q = loss (mix p t a) q := by
  simp only [loss, mix, mul_sum, ← sum_add_distrib]
  exact sum_congr rfl fun _ _ => by ring

theorem mix_full {p t : V → ℝ} {a : ℝ}
    (hp : ∀ i, 0 ≤ p i) (hs : ∑ i, p i = 1) (ht : full t)
    (ha : 0 < a) (hb : a ≤ 1) : full (mix p t a) := by
  refine ⟨fun i => add_pos_of_nonneg_of_pos
    (mul_nonneg (sub_nonneg.mpr hb) (hp i)) (mul_pos ha (ht.1 i)), ?_⟩
  simp only [mix, sum_add_distrib, ← mul_sum, hs, ht.2]
  ring

/-- Discrete log-score propriety using the same tangent inequality as EntropyGap. -/
theorem proper {p q : V → ℝ} (hp : full p) (hq : full q) :
    loss p p ≤ loss p q ∧ (loss p p = loss p q ↔ p = q) := by
  let d := fun i => p i * (Real.log (p i) - Real.log (q i)) + (q i - p i)
  have bound (i : V) (_ : i ∈ univ) : 0 ≤ d i := by
    have l := mul_le_mul_of_nonneg_left
      (Real.log_le_sub_one_of_pos (div_pos (hq.1 i) (hp.1 i))) (hp.1 i).le
    rw [Real.log_div (hq.1 i).ne' (hp.1 i).ne', mul_sub (p i) (q i / p i),
      mul_div_cancel₀ _ (hp.1 i).ne'] at l
    unfold d
    linarith
  have gap : loss p q - loss p p = ∑ i, d i := by
    unfold d loss
    rw [sum_add_distrib, sum_sub_distrib (f := q), hq.2, hp.2, sub_self, add_zero,
      ← sum_sub_distrib]
    exact sum_congr rfl fun _ _ => by ring
  refine ⟨sub_nonneg.mp (gap.symm ▸ sum_nonneg bound), ⟨?_, by rintro rfl; rfl⟩⟩
  intro eq
  rw [eq, sub_self] at gap
  funext i
  have z := (sum_eq_zero_iff_of_nonneg bound).mp gap.symm i (mem_univ i)
  unfold d at z
  by_contra ne
  have l := mul_lt_mul_of_pos_left
    (Real.log_lt_sub_one_of_pos (div_pos (hq.1 i) (hp.1 i))
      (fun e => ne ((div_eq_one_iff_eq (hp.1 i).ne').mp e).symm)) (hp.1 i)
  rw [Real.log_div (hq.1 i).ne' (hp.1 i).ne', mul_sub (p i) (q i / p i),
    mul_div_cancel₀ _ (hp.1 i).ne'] at l
  linarith

/-- Under positive smoothing by a full-support teacher, the ideal predictor
is unique among all full-support probability distributions. -/
theorem optimum {p t q : V → ℝ} {a : ℝ}
    (hp : ∀ i, 0 ≤ p i) (hs : ∑ i, p i = 1) (ht : full t)
    (ha : 0 < a) (hb : a ≤ 1) (hq : full q) :
    (∀ z, full z → (1-a)*loss p q + a*loss t q ≤ (1-a)*loss p z + a*loss t z)
      ↔ q = mix p t a := by
  have hm := mix_full hp hs ht ha hb
  simp only [weighted_loss]
  constructor
  · intro h
    exact ((proper hm hq).2.mp (le_antisymm (proper hm hq).1 (h _ hm))).symm
  · rintro rfl z hz
    exact (proper hm hz).1
end Risk

variable {p t : V → ℝ} {a : ℝ} {i j : V}

theorem gap (p t : V → ℝ) (a : ℝ) (i j : V) :
    mix p t a i - mix p t a j = (1-a)*(p i-p j) - a*(t j-t i) := by
  unfold mix
  ring

theorem crossover :
    mix p t a i < mix p t a j ↔ (1-a)*(p i-p j) < a*(t j-t i) := by
  rw [← sub_neg, gap, sub_neg]

theorem boundary :
    mix p t a i = mix p t a j ↔ (1-a)*(p i-p j) = a*(t j-t i) := by
  rw [← sub_eq_zero, gap, sub_eq_zero]

/-- The opposing teacher gap must exceed nine times the native gap at weight 0.1. -/
theorem tenth :
    mix p t (1/10) i < mix p t (1/10) j ↔ 9*(p i-p j) < t j-t i := by
  rw [crossover]
  constructor <;> intro h <;> linarith

theorem tie_break (h : p i = p j) (ha : 0 < a) :
    mix p t a i < mix p t a j ↔ t i < t j := by
  simp only [mix, h, add_lt_add_iff_left, (show StrictMono (fun x : ℝ => a * x) from fun _ _ k => mul_lt_mul_of_pos_left k ha).lt_iff_lt]

theorem protected_gap (hp : 1/9 < p i-p j) (ht : t j-t i ≤ 1) :
    mix p t (1/10) j < mix p t (1/10) i := by
  rw [tenth]
  linarith

/-- A fitted predictor with absolute error at most e on both entries preserves
the order if the ideal smoothed gap exceeds twice this error. -/
theorem protected_fit {q : V → ℝ} {e : ℝ}
    (hi : |q i - mix p t a i| ≤ e) (hj : |q j - mix p t a j| ≤ e)
    (h : a*(t j-t i) + 2*e < (1-a)*(p i-p j)) : q j < q i := by
  linarith [(abs_le.mp hi).1, (abs_le.mp hj).2, gap p t a i j]

/-- For a fitted distribution, crossing a native pair under uniform smoothing
certifies a minimum pointwise error on at least one member of the pair. -/
theorem necessary_error {q : V → ℝ} (c : ℝ) (h : q i ≤ q j) :
    (1-a)*(p i-p j)/2 ≤ max |q i - mix p (fun _ => c) a i| |q j - mix p (fun _ => c) a j| := by
  by_contra! hbad
  apply h.not_gt
  apply protected_fit (p := p) (t := fun _ => c) (a := a) (e := max |q i - mix p (fun _ => c) a i| |q j - mix p (fun _ => c) a j|) (le_max_left _ _) (le_max_right _ _)
  simp only [sub_self, mul_zero, zero_add]
  linarith

section Order
variable [LinearOrder V]
def ahead (p : V → ℝ) (i j : V) := p j < p i ∨ p j = p i ∧ i < j

theorem teacher_wins :
    ahead (mix p t a) j i ↔
      (1-a)*(p i-p j) < a*(t j-t i) ∨
      (1-a)*(p i-p j) = a*(t j-t i) ∧ j < i := by
  rw [ahead, crossover, boundary]

theorem uniform_order (c : ℝ) (ha : a < 1) :
    ahead (mix p (fun _ => c) a) i j ↔ ahead p i j := by
  have h := sub_pos.mpr ha
  simp only [ahead, mix, add_lt_add_iff_right, add_left_inj, (show StrictMono (fun x : ℝ => (1-a) * x) from fun _ _ k => mul_lt_mul_of_pos_left k h).lt_iff_lt,
    mul_right_inj' h.ne']

variable [Fintype V]
def rank (p : V → ℝ) (i : V) : ℕ := by
  classical
  exact 1 + (univ.filter (fun j => ahead p j i)).card

theorem uniform_rank (c : ℝ) (ha : a < 1) :
    rank (mix p (fun _ => c) a) i = rank p i := by
  classical
  unfold rank
  congr 2
  ext j
  simp only [mem_filter, uniform_order c ha]
end Order

end Smoothing
#print axioms Smoothing.weighted_loss
#print axioms Smoothing.mix_full
#print axioms Smoothing.proper
#print axioms Smoothing.optimum
#print axioms Smoothing.gap
#print axioms Smoothing.crossover
#print axioms Smoothing.boundary
#print axioms Smoothing.tenth
#print axioms Smoothing.tie_break
#print axioms Smoothing.protected_gap
#print axioms Smoothing.protected_fit
#print axioms Smoothing.necessary_error
#print axioms Smoothing.teacher_wins
#print axioms Smoothing.uniform_order
#print axioms Smoothing.uniform_rank
