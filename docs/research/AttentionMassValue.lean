import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace KAM.AttentionMassValue

/-- Factor the union attention output into the mass on its older records
and the normalized reads within each disjoint block, coordinatewise. -/
theorem split_read (oldMass recentMass oldRead recentRead : ℝ)
    (nonzeroTotal : oldMass + recentMass ≠ 0) :
    (oldMass * oldRead + recentMass * recentRead) / (oldMass + recentMass) =
      (oldMass / (oldMass + recentMass)) * oldRead +
      (1 - oldMass / (oldMass + recentMass)) * recentRead := by
  field_simp [nonzeroTotal]
  ring

/-- For one fixed query and recent read, the crossed replacement has
an exact interaction between the mass and older-read changes. -/
theorem crossed_interaction (approxMass exactMass approxRead exactRead recentRead : ℝ) :
    let combine := fun mass older => mass * older + (1 - mass) * recentRead
    combine exactMass exactRead - combine exactMass approxRead -
      combine approxMass exactRead + combine approxMass approxRead =
        (exactMass - approxMass) * (exactRead - approxRead) := by
  dsimp
  ring

/-- Separating routing and value errors in squared error requires their cross term. -/
theorem squared_error_split (routing value : ℝ) :
    (routing + value)^2 = routing^2 + value^2 + 2 * routing * value := by
  ring

/-- Holding mass and recent read fixed scales every coordinate of
an older-read intervention by the older mass. -/
theorem fixed_mass_attenuation (mass readA readB recentRead : ℝ) :
    (mass * readB + (1 - mass) * recentRead) -
        (mass * readA + (1 - mass) * recentRead) = mass * (readB - readA) := by
  ring

/-- Exact real arithmetic: replacing centered score deviations by
zero cannot increase the cluster's unnormalized attention mass.
Multiplying by the exponential of the common mean gives the claim
in the original logit coordinates. -/
theorem count_weight_lower_bound {ι : Type*} (group : Finset ι) (deviation : ι → ℝ)
    (centered : ∑ i ∈ group, deviation i = 0) :
    (group.card : ℝ) ≤ ∑ i ∈ group, Real.exp (deviation i) := by
  have bound : (∑ i ∈ group, (deviation i + 1)) ≤
      ∑ i ∈ group, Real.exp (deviation i) :=
    Finset.sum_le_sum fun i _ => Real.add_one_le_exp (deviation i)
  simpa [Finset.sum_add_distrib, centered] using bound

end KAM.AttentionMassValue

#print axioms KAM.AttentionMassValue.split_read
#print axioms KAM.AttentionMassValue.crossed_interaction
#print axioms KAM.AttentionMassValue.squared_error_split

#print axioms KAM.AttentionMassValue.fixed_mass_attenuation

#print axioms KAM.AttentionMassValue.count_weight_lower_bound
