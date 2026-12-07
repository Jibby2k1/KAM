import Mathlib.Data.Real.Basic
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

namespace RankOneReadout

def score {ι : Type*} (s : ι → ι → ℝ) (a b : ι → ℝ) (i j : ι) : ℝ :=
  s i j + a i * b j

/-- The cycle residual is twice the signed area of the factor coordinates. -/
theorem cycle_area {ι : Type*} (s : ι → ι → ℝ) (a b : ι → ℝ) (i j k : ι)
    (symmetric : ∀ x y, s x y = s y x) :
    (score s a b i j - score s a b j i) +
      (score s a b j k - score s a b k j) +
      (score s a b k i - score s a b i k) =
    (a i - a k) * (b j - b k) - (a j - a k) * (b i - b k) := by
  simp only [score, ← symmetric i j, ← symmetric j k, ← symmetric k i]
  ring

def orthonormalGram (i j : Fin 3) : ℝ := if i.val = j.val then 1 else 0
def queryFactor (i : Fin 3) : ℝ := if i.val = 1 then 1 else -1
def targetFactor (i : Fin 3) : ℝ := i.val

/-- One outer product added to the Gram scores realizes three strict preferences.
With one-hot inputs, queryFactor is realized by a single output direction. -/
theorem rank_one_strict_cycle :
    score orthonormalGram queryFactor targetFactor 0 2 <
      score orthonormalGram queryFactor targetFactor 0 1 ∧
    score orthonormalGram queryFactor targetFactor 1 0 <
      score orthonormalGram queryFactor targetFactor 1 2 ∧
    score orthonormalGram queryFactor targetFactor 2 1 <
      score orthonormalGram queryFactor targetFactor 2 0 := by
  norm_num [score, orthonormalGram, queryFactor, targetFactor]

#print axioms cycle_area
#print axioms rank_one_strict_cycle

end RankOneReadout
