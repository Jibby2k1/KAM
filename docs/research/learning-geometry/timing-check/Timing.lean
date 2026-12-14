import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

namespace Timing
noncomputable section

def contrast (a b c d : ℝ) := (a + d - b - c) / 2

def advantage (w u v a b c d : ℝ) :=
  w * ((u - b) - (u - a)) + (1 - w) * ((v - c) - (v - d))

variable (u v a b c d r s x y w : ℝ)

theorem matched :
    advantage (1 / 2) u v a b c d = contrast a b c d := by
  unfold advantage contrast
  ring

theorem shifts :
    advantage w u v (a + r + x) (b + r + y) (c + s + x) (d + s + y) =
    advantage w u v a b c d + (2 * w - 1) * (x - y) := by
  unfold advantage
  ring

theorem balanced :
    contrast (a + r + x) (b + r + y) (c + s + x) (d + s + y) =
    contrast a b c d := by
  unfold contrast
  ring

theorem uniqueWeight :
    (∀ i j : ℝ, advantage w u v (a + i) (b + j) (c + i) (d + j) =
      advantage w u v a b c d) ↔ w = 1 / 2 := by
  constructor
  · intro h
    have t := h 1 0
    unfold advantage at t
    linarith
  · rintro rfl i j
    unfold advantage
    ring

theorem interaction :
    contrast (a + r * x) (b + r * y) (c + s * x) (d + s * y) =
    contrast a b c d + (r - s) * (x - y) / 2 := by
  unfold contrast
  ring

theorem diagonalCost (t : ℝ) :
    contrast (a + t) b c (d + t) = contrast a b c d + t := by
  unfold contrast
  ring

theorem additiveIff :
    contrast a b c d = 0 ↔
    ∃ i j k l : ℝ, a = i + k ∧ b = i + l ∧ c = j + k ∧ d = j + l := by
  constructor
  · intro h
    unfold contrast at h
    exact ⟨a, c, 0, b - a, by ring, by ring, by ring, by linarith⟩
  · rintro ⟨i, j, k, l, rfl, rfl, rfl, rfl⟩
    unfold contrast
    ring

theorem commonWeight :
    contrast (w * a + r) (w * b + s) (w * c + x) (w * d + y) =
    w * contrast a b c d + contrast r s x y := by
  unfold contrast
  ring

end
end Timing
#print axioms Timing.matched
#print axioms Timing.shifts
#print axioms Timing.balanced
#print axioms Timing.uniqueWeight
#print axioms Timing.interaction
#print axioms Timing.diagonalCost
#print axioms Timing.additiveIff
#print axioms Timing.commonWeight
