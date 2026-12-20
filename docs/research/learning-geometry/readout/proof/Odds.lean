import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp

noncomputable section
namespace Frozen
open Finset

variable {C V : Type} [Fintype V] [Nonempty V]

def partition (z : V → ℝ) := ∑ v, Real.exp (z v)
def prob (z : V → ℝ) (v : V) := Real.exp (z v) / partition z

theorem partition_pos (z : V → ℝ) : 0 < partition z :=
  sum_pos (fun v _ => Real.exp_pos (z v)) univ_nonempty

theorem prob_pos (z : V → ℝ) (v : V) : 0 < prob z v :=
  div_pos (Real.exp_pos _) (partition_pos _)

theorem log_prob (z : V → ℝ) (v : V) :
    Real.log (prob z v) = z v - Real.log (partition z) := by
  rw [prob, Real.log_div (Real.exp_pos _).ne' (partition_pos _).ne', Real.log_exp]

theorem log_odds (z : V → ℝ) (u v : V) :
    Real.log (prob z u / prob z v) = z u - z v := by
  rw [Real.log_div (prob_pos _ _).ne' (prob_pos _ _).ne', log_prob, log_prob]
  ring

theorem softmax_equal (x y : V → ℝ) :
    prob x = prob y ↔ ∀ u v, x u - x v = y u - y v := by
  constructor
  · intro h u v
    rw [← log_odds, ← log_odds y, h]
  intro h
  obtain ⟨r⟩ := ‹Nonempty V›
  have hs (v : V) : Real.exp (x v) = Real.exp (x r - y r) * Real.exp (y v) := by
    rw [← Real.exp_add]
    congr 1
    linarith [h v r]
  have hp : partition x = Real.exp (x r - y r) * partition y := by
    unfold partition
    rw [mul_sum]
    apply sum_congr rfl
    exact fun v _ => hs v
  funext v
  rw [prob, prob, hp, hs, mul_div_mul_left _ _ (Real.exp_pos _).ne']

variable (z a : C → V → ℝ) (t : ℝ) (b : V → ℝ)
omit [Fintype V] [Nonempty V] in
def gap (x : C) (u v : V) := z x u - z x v

def edit (x : C) (v : V) := t * a x v + b v

def diff (x : C) (v : V) := z x v - t * a x v

theorem repair_iff :
    (∀ x, prob (z x) = prob (edit a t b x)) ↔
    ∀ x u v, gap (diff z a t) x u v = b u - b v := by
  simp only [softmax_equal, gap, diff, edit]
  constructor <;> intro h x u v <;> linarith [h x u v]

theorem repairable_iff (x₀ : C) :
    (∃ d : V → ℝ, ∀ x, prob (z x) = prob (edit a t d x)) ↔
    ∀ x u v, gap z x u v - gap z x₀ u v =
      t * (gap a x u v - gap a x₀ u v) := by
  simp only [repair_iff, gap, diff]
  constructor
  · rintro ⟨d,h⟩ x u v
    linarith [h x u v, h x₀ u v]
  intro h
  refine ⟨fun v => z x₀ v - t * a x₀ v, ?_⟩
  intro x u v
  linarith [h x u v]

#print axioms partition_pos
#print axioms prob_pos
#print axioms log_prob
#print axioms log_odds
#print axioms softmax_equal
#print axioms repair_iff
#print axioms repairable_iff

end Frozen
