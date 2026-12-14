import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

namespace Moments
noncomputable section

def blend (b u v : ℝ) := b * u + (1 - b) * v

theorem first (b m g c : ℝ) :
    blend b (c*m) (c*g) = c * blend b m g := by unfold blend; ring

theorem second (b v g c : ℝ) :
    blend b (c^2*v) ((c*g)^2) = c^2 * blend b v (g^2) := by unfold blend; ring

def trace (b : ℝ) (g : ℕ → ℝ) : ℕ → ℝ
  | 0 => 0
  | n+1 => blend b (trace b g n) (g n)

theorem everyFirst (b c : ℝ) (g : ℕ → ℝ) (n : ℕ) :
    trace b (fun t => c*g t) n = c * trace b g n := by
  induction n with
  | zero => simp [trace]
  | succ n ih => rw [trace, ih, trace, first]

theorem everySecond (b c : ℝ) (g : ℕ → ℝ) (n : ℕ) :
    trace b (fun t => (c*g t)^2) n = c^2 * trace b (fun t => (g t)^2) n := by
  induction n with
  | zero => simp [trace]
  | succ n ih => rw [trace, ih, trace, second]

theorem denominator (c m r e : ℝ) (hc : 0 < c) (hr : 0 < r) (he : 0 ≤ e) :
    c*m / (c*r+e) = m / (r+e/c) := by
  have h := add_pos_of_pos_of_nonneg (mul_pos hc hr) he
  have h' := add_pos_of_pos_of_nonneg hr (div_nonneg he hc.le)
  field_simp

variable {ι : Type} [Fintype ι]

def project (c w : ι → ℝ) := ∑ i, c i * w i

theorem commonStep (c w : ι → ℝ) (d a : ℝ) :
    project c (fun i => d * w i - a) = d * project c w - (∑ i, c i) * a := by
  unfold project
  rw [Finset.mul_sum, Finset.sum_mul, ← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro i _
  ring

theorem projectedAdam (c w : ι → ℝ) (hc : ∀ i, 0 < c i)
    (m r d a : ℝ) (hr : 0 < r) :
    project c (fun i => d*w i - a*(c i*m/(c i*r))) =
      d*project c w - (∑ i, c i) * (a*(m/r)) := by
  rw [← commonStep]
  congr 1
  funext i
  have h := denominator (c i) m r 0 (hc i) hr (le_refl _)
  simp only [add_zero, zero_div] at h
  rw [h]

end
end Moments
#print axioms Moments.first
#print axioms Moments.second
#print axioms Moments.everyFirst
#print axioms Moments.everySecond
#print axioms Moments.denominator
#print axioms Moments.commonStep
#print axioms Moments.projectedAdam
