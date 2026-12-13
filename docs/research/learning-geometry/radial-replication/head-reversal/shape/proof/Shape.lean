import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Tactic.Ring

namespace Chord
noncomputable section

def even (p m : ℝ) := (p+m)/2
def odd (p m s : ℝ) := (p-m)/2-s

theorem endpoints (p m s : ℝ) :
    p = s + odd p m s + even p m ∧ m = -s - odd p m s + even p m := by
  unfold odd even
  constructor <;> ring

def estimate (s p m t : ℝ) := s*t + even p m*t^2

theorem quadratic (s c t : ℝ) :
    estimate s (s+c) (-s+c) t = s*t + c*t^2 := by
  unfold estimate even
  ring

/-- A quartic can be invisible at all calibration points. -/
def hidden (k t : ℝ) := k*(t*t - t*t*(t*t))

theorem aliasing (k : ℝ) :
    hidden k 0 = 0 ∧ hidden k 1 = 0 ∧ hidden k (-1) = 0 ∧
    HasDerivAt (hidden k) 0 0 ∧ hidden k (1/2) = 3*k/16 := by
  have h := hasDerivAt_id' (0 : ℝ)
  have h2 := h.mul h
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · unfold hidden
    ring
  · unfold hidden
    ring
  · unfold hidden
    ring
  · simpa [hidden] using ((h2.sub (h2.mul h2)).const_mul k)
  · unfold hidden
    ring

def orient (x : ℝ) := if x < 0 then (-1 : ℝ) else 1

theorem signedAbs (a : ℝ) : orient a * a = |a| := by
  unfold orient
  split
  · rename_i h
    rw [abs_of_neg h, neg_one_mul]
  · rename_i h
    rw [abs_of_nonneg (le_of_not_gt h), one_mul]

def credit (a b x y : ℝ) :=
  orient a*x + orient b*y - orient (a+b)*(x+y)

theorem additive (a b s t o u e v : ℝ) (ha : a=s+o+e) (hb : b=t+u+v) :
    credit a b s t + credit a b o u + credit a b e v =
    |a| + |b| - |a+b| := by
  rw [← signedAbs a, ← signedAbs b, ← signedAbs (a+b)]
  unfold credit
  rw [ha,hb]
  ring

def allocation (base first second both : ℝ) :=
  ((first-base)+(both-second))/2

theorem orderAverage (a b c d : ℝ) :
    allocation a b c d + allocation a c b d = d-a := by
  unfold allocation
  ring

end
end Chord
#print axioms Chord.endpoints
#print axioms Chord.quadratic
#print axioms Chord.aliasing
#print axioms Chord.signedAbs
#print axioms Chord.additive
#print axioms Chord.orderAverage
