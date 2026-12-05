import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring

namespace FrontEndSwap

noncomputable def rawEffect (clean raw front both : ℝ) : ℝ :=
  ((raw - clean) + (both - front)) / 2

noncomputable def frontEffect (clean raw front both : ℝ) : ℝ :=
  ((front - clean) + (both - raw)) / 2

theorem effect_sum (clean raw front both : ℝ) :
    rawEffect clean raw front both + frontEffect clean raw front both = both - clean := by
  unfold rawEffect frontEffect
  ring

theorem interaction_is_increment_change (clean raw front both : ℝ) :
    both - raw - front + clean =
      (both - raw) - (front - clean) := by
  ring

theorem front_increment_from_total (clean raw front both : ℝ) :
    both - raw = frontEffect clean raw front both +
      (both - raw - front + clean) / 2 := by
  unfold frontEffect
  ring

theorem restricted_restore_no_effect {I V Y : Type*} (inRegion : I → Prop)
    [DecidablePred inRegion] (edited donor : I → V) (predict : (I → V) → Y)
    (agree : ∀ i, inRegion i → donor i = edited i) :
    predict (fun i => if inRegion i then donor i else edited i) = predict edited := by
  congr 1
  funext i
  by_cases h : inRegion i
  · simp [h, agree i h]
  · simp [h]

end FrontEndSwap

#print axioms FrontEndSwap.effect_sum
#print axioms FrontEndSwap.interaction_is_increment_change
#print axioms FrontEndSwap.front_increment_from_total
#print axioms FrontEndSwap.restricted_restore_no_effect
