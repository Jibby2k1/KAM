import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp

namespace EnsembleLineage

-- The inputs are the two family means and raw second moments in a fixed direction.
theorem two_family_scatter (a b aa bb : ℝ) :
    (aa + bb) / 2 - ((a+b)/2)^2
      = ((aa-a^2)+(bb-b^2))/2 + (a-b)^2/4 := by
  ring

-- Replicating every member of a family preserves its normalized moment.
theorem family_replication (sum size factor : ℝ) (hn : size ≠ 0) (hk : factor ≠ 0) :
    (factor*sum)/(factor*size) = sum/size := by
  field_simp [hn, hk]

-- Taking copies of one lineage moves an origin-blind pooled mean.
theorem pooled_replication_shift (a b k : ℝ) (hk : k+1 ≠ 0) :
    (k*a+b)/(k+1) - (a+b)/2 = (k-1)*(a-b)/(2*(k+1)) := by
  field_simp [hk]
  ring

end EnsembleLineage

#print axioms EnsembleLineage.two_family_scatter
#print axioms EnsembleLineage.family_replication
#print axioms EnsembleLineage.pooled_replication_shift
