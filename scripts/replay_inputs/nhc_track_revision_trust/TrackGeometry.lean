import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace TrackGeometry

def dot (x y : ℝ × ℝ × ℝ) : ℝ :=
  x.1 * y.1 + x.2.1 * y.2.1 + x.2.2 * y.2.2

def chordSquared (x y : ℝ × ℝ × ℝ) : ℝ :=
  (x.1 - y.1)^2 + (x.2.1 - y.2.1)^2 + (x.2.2 - y.2.2)^2

theorem chord_identity (x y : ℝ × ℝ × ℝ) :
    chordSquared x y = dot x x + dot y y - 2 * dot x y := by
  unfold chordSquared dot
  ring

theorem chord_ranking (a b forecastTarget : ℝ × ℝ × ℝ)
    (equalNorm : dot a a = dot b b) :
    chordSquared a forecastTarget < chordSquared b forecastTarget ↔
      dot b forecastTarget < dot a forecastTarget := by
  rw [chord_identity, chord_identity, equalNorm]
  constructor <;> intro h <;> linarith

end TrackGeometry
#print axioms TrackGeometry.chord_identity
#print axioms TrackGeometry.chord_ranking
