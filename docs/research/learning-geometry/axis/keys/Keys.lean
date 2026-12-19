import Shift
import Mathlib.Analysis.Calculus.Deriv.Basic

open Finset
noncomputable section
namespace KeyShift
variable {D I J V : Type*} [Fintype D]

/-- Scale four is the usual square root of the head dimension in this study. -/
def score (q k : D → ℝ) := (∑ d, q d * k d) / 4
def logits (q : D → ℝ) (k : I → D → ℝ) := fun i => score q (k i)
def translated (k : I → D → ℝ) (b : D → ℝ) := fun i d => k i d + b d

theorem key_shift (q b : D → ℝ) (k : I → D → ℝ) :
    logits q (translated k b) = shift (logits q k) (score q b) := by
  funext i
  simp only [logits, score, translated, shift, mul_add, sum_add_distrib, add_div]

abbrev Rule (I : Type*) := Finset I → (I → ℝ) → I → ℝ
def stable (r : Rule I) :=
  ∀ (s : Finset I), s.Nonempty → ∀ (z : I → ℝ) (c : ℝ), r s (shift z c) = r s z

section
variable [DecidableEq I]

theorem dot_stable : stable (I := I) prob :=
  fun s _ z c => shift_prob s z c

theorem projected_stable (ε a : ℝ) :
    stable (I := I) (fun s => projected s ε a) :=
  fun s hs z c => projected_shift s hs z c ε a

theorem dot_head (s : Finset I) (q b : D → ℝ) (k : I → D → ℝ) :
    prob s (logits q (translated k b)) = prob s (logits q k) := by
  rw [key_shift, shift_prob]

theorem centered_head (s : Finset I) (hs : s.Nonempty) (q b : D → ℝ) (k : I → D → ℝ) :
    centered s (logits q (translated k b)) = centered s (logits q k) := by
  rw [key_shift, shift_centered s hs]

theorem projected_head (s : Finset I) (hs : s.Nonempty) (q b : D → ℝ)
    (k : I → D → ℝ) (ε a : ℝ) :
    projected s ε a (logits q (translated k b)) = projected s ε a (logits q k) := by
  rw [key_shift, projected_shift s hs]

/-- An additive value bias propagates through averaging. -/
theorem value_bias (s : Finset I) (hs : s.Nonempty) (z v : I → ℝ) (b : ℝ) :
    moment s z (shift v b) = moment s z v + b := by
  simp only [moment, shift, mul_add, sum_add_distrib, ← sum_mul, sum_prob s hs, one_mul]

end

def attention (r : Rule I) (mask : J → Finset I) (q : J → D → ℝ) (k : I → D → ℝ) :=
  fun j => r (mask j) (logits (q j) k)
def readout (mask : J → Finset I) (v : I → V → ℝ) (w : J → I → ℝ) :=
  fun j t => ∑ i ∈ mask j, w j i * v i t

theorem all_queries (r : Rule I) (hr : stable r)
    (mask : J → Finset I) (hm : ∀ j, (mask j).Nonempty)
    (q : J → D → ℝ) (k : I → D → ℝ) (b : D → ℝ) :
    attention r mask q (translated k b) = attention r mask q k := by
  funext j
  unfold attention
  rw [key_shift, hr _ (hm j)]

theorem all_values (r : Rule I) (hr : stable r)
    (mask : J → Finset I) (hm : ∀ j, (mask j).Nonempty)
    (q : J → D → ℝ) (k : I → D → ℝ) (v : I → V → ℝ) (b : D → ℝ) :
    readout mask v (attention r mask q (translated k b)) =
    readout mask v (attention r mask q k) := by
  rw [all_queries r hr mask hm]

/-- The objective can contain arbitrary downstream operations on the attention weights,
    provided the translated keys have no other path to the objective. -/
theorem constant_loss (r : Rule I) (hr : stable r)
    (mask : J → Finset I) (hm : ∀ j, (mask j).Nonempty)
    (q : J → D → ℝ) (k : I → D → ℝ) (loss : (J → I → ℝ) → ℝ) :
    (fun b => loss (attention r mask q (translated k b))) =
    (fun _ => loss (attention r mask q k)) := by
  funext b
  rw [all_queries r hr mask hm]

theorem bias_derivative (r : Rule I) (hr : stable r)
    (mask : J → Finset I) (hm : ∀ j, (mask j).Nonempty)
    (q : J → D → ℝ) (k : I → D → ℝ) (loss : (J → I → ℝ) → ℝ) (b : D → ℝ) :
    HasFDerivAt (𝕜 := ℝ)
      (fun a => loss (attention r mask q (translated k a))) 0 b := by
  rw [constant_loss r hr mask hm]
  exact hasFDerivAt_const _ _

end KeyShift
#print axioms KeyShift.key_shift
#print axioms KeyShift.dot_stable
#print axioms KeyShift.projected_stable
#print axioms KeyShift.dot_head
#print axioms KeyShift.centered_head
#print axioms KeyShift.projected_head
#print axioms KeyShift.value_bias
#print axioms KeyShift.all_queries
#print axioms KeyShift.all_values
#print axioms KeyShift.constant_loss
#print axioms KeyShift.bias_derivative
