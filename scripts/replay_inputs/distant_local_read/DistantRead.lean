import Mathlib.Data.Real.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace DistantRead

def lexicalRead (localMass cached cacheWeight : ℝ) : ℝ :=
  (1-cacheWeight)*localMass + cacheWeight*cached

/-- With a fixed cache budget, allocating a fraction of the cache to earlier
records changes the chosen coordinate only via the difference in their masses. -/
theorem reserve_delta (localMass old distant g a : ℝ) :
    lexicalRead localMass ((1-a)*old + a*distant) g -
      lexicalRead localMass old g = (g*a)*(distant-old) := by
  unfold lexicalRead
  ring

theorem improves_iff (localMass old distant g a : ℝ)
    (hg : 0 < g) (ha : 0 < a) :
    lexicalRead localMass old g <
      lexicalRead localMass ((1-a)*old + a*distant) g ↔ old < distant := by
  have hd := reserve_delta localMass old distant g a
  have positive : 0 < g*a := mul_pos hg ha
  rw [← sub_pos, hd]
  constructor
  · intro h
    by_contra hn
    have hnon := mul_nonpos_of_nonneg_of_nonpos positive.le (sub_nonpos.mpr (le_of_not_gt hn))
    exact (not_lt_of_ge hnon) h
  · intro h
    exact mul_pos positive (sub_pos.mpr h)

/-- Editing other output labels has zero effect if the gold mass is unchanged. -/
theorem sham_gold_invariance (localMass original sham g : ℝ) (unchanged : original = sham) :
    lexicalRead localMass original g = lexicalRead localMass sham g := by
  rw [unchanged]

/-- A fixed active cache on an unsupported label pays exactly the log of
its reserved mass, regardless of how its incorrect records are reweighted. -/
theorem unsupported_log_cost (p g : ℝ) (hp : 0 < p) (hg : g < 1) :
    Real.log p - Real.log (lexicalRead p 0 g) = -Real.log (1-g) := by
  have positive : 0 < 1-g := sub_pos.mpr hg
  unfold lexicalRead
  rw [mul_zero, add_zero, Real.log_mul positive.ne' hp.ne']
  ring

/-- A nonnegative cache mass cannot do worse than the unsupported label. -/
theorem active_log_gain_floor (p c g : ℝ) (hp : 0 < p) (hc : 0 ≤ c)
    (hg0 : 0 ≤ g) (hg1 : g < 1) :
    Real.log (1-g) ≤ Real.log (lexicalRead p c g) - Real.log p := by
  have part : 0 < (1-g)*p := mul_pos (sub_pos.mpr hg1) hp
  have lower : (1-g)*p ≤ lexicalRead p c g := by
    unfold lexicalRead
    exact le_add_of_nonneg_right (mul_nonneg hg0 hc)
  have h := Real.log_le_log part lower
  rw [Real.log_mul (sub_pos.mpr hg1).ne' hp.ne'] at h
  linarith

end DistantRead

#print axioms DistantRead.reserve_delta
#print axioms DistantRead.improves_iff
#print axioms DistantRead.sham_gold_invariance

#print axioms DistantRead.unsupported_log_cost
#print axioms DistantRead.active_log_gain_floor
