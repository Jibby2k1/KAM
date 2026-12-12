import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
namespace RadialBackward
noncomputable def score (q k : ℝ) := q*k - (1/2:ℝ)*k^2
noncomputable def freezeCost (q k x : ℝ) := q*x - (1/2:ℝ)*k^2

theorem sameValue (q k : ℝ) : score q k = freezeCost q k k := rfl

theorem live (q k h : ℝ) :
    score q (k+h) - score q k = (q-k)*h - (1/2:ℝ)*h^2 := by
  unfold score
  ring

theorem frozen (q k h : ℝ) :
    freezeCost q k (k+h) - freezeCost q k k = q*h := by
  unfold freezeCost
  ring

theorem central (q k h : ℝ) :
    score q (k+h) - score q (k-h) = 2*h*(q-k) := by
  unfold score
  ring

theorem underSignal (q k g : ℝ) :
    g * (q-k) - g*q = -(g*k) := by ring

theorem sharedShift (q k c : ℝ) : score (q+c) (k+c) - score q k = c*q + (1/2:ℝ)*c^2 := by
  unfold score
  ring
end RadialBackward
#print axioms RadialBackward.sameValue
#print axioms RadialBackward.live
#print axioms RadialBackward.frozen
#print axioms RadialBackward.underSignal
#print axioms RadialBackward.sharedShift

#print axioms RadialBackward.central

namespace RadialBackward
/-- With equal coordinate variances and independent Gaussian fourth moments,
    the centered norm penalty adds half the dot-score variance.
    The assumptions are numerical moment identities. -/
theorem variance (s u v w d c : ℝ) (dot : d = s*s)
    (cost : c = (3*s*s - s*s)/4) (orth : u = 0)
    (difference : v = d+c-2*u) (scale : w = (3/2:ℝ)*d) :
    v = w := by
  rw [difference, scale, cost, dot, orth]
  ring

/-- A temperature cannot reproduce the gap of two keys at both a query
    and its negative unless the key costs match. -/
theorem opposite (a b u v t : ℝ)
    (plus : t*(a-b) = (a-u)-(b-v))
    (minus : t*(-a- -b) = (-a-u)-(-b-v)) : u = v := by
  have h : t*(-a- -b) = -(t*(a-b)) := by ring
  linarith

/-- Averaging the score gaps recovers only the difference of key costs. -/
theorem recover (a b u v : ℝ) :
    (((a-u)-(b-v)) + ((-a-u)-(-b-v))) / 2 = v-u := by ring
end RadialBackward
#print axioms RadialBackward.variance
#print axioms RadialBackward.opposite
#print axioms RadialBackward.recover
