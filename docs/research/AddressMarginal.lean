import Mathlib.Data.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

namespace AddressMarginal

/-- If the older-position branch has total mass exactly one, its
redistribution leaves total predictive mass unchanged. -/
theorem conserve_branch_mass (base branch sum : ℝ) (hs : sum = 1) :
    base + branch * sum = base + branch := by rw [hs, mul_one]

/-- The absolute change to a token's predictive probability depends
only on the copy branch's change for that token and fixed branch mass. -/
theorem branch_delta (base branch before after : ℝ) :
    (base + branch * after) - (base + branch * before) =
      branch * (after-before) := by ring

/-- Splitting one continuation into two addresses leaves the
marginalized prediction invariant when their total weight is fixed. -/
theorem duplicate_marginal (base branch left right : ℝ) :
    base+branch*(left+right) = base+branch*left+branch*right := by ring

/-- When no eligible position emits the target, a fixed-mass address
tilt cannot change that target's probability. -/
theorem unavailable_target (base branch q r : ℝ) (hq : q = 0) (hr : r = 0) :
    base+branch*q = base+branch*r := by rw [hq, hr]

/-- The signed log-likelihood residual is responsibility times the
difference between the global and target-conditional address weight. -/
theorem responsibility_residual (copy mass addr hit total : ℝ)
    (hcopy : copy ≠ 0) (htotal : total ≠ 0) :
    (mass * copy / total) * (addr - hit / copy) =
      mass * (copy * addr - hit) / total := by
  field_simp [hcopy, htotal]

end AddressMarginal

#print axioms AddressMarginal.conserve_branch_mass
#print axioms AddressMarginal.branch_delta
#print axioms AddressMarginal.duplicate_marginal
#print axioms AddressMarginal.unavailable_target

#print axioms AddressMarginal.responsibility_residual
