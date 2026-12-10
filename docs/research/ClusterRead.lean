import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace KAM.ClusterRead

/-- A global record weight factors into its cluster probability and
its probability within that cluster. The totals are common to all
records and strictly positive for a nonempty softmax cluster. -/
theorem factor_record_weight (recordWeight clusterWeight totalWeight : ℝ)
    (nonzeroCluster : clusterWeight ≠ 0) :
    (clusterWeight / totalWeight) * (recordWeight / clusterWeight) =
      recordWeight / totalWeight := by
  by_cases h : totalWeight = 0
  · simp [h]
  · field_simp [h, nonzeroCluster]

/-- At a fixed query, crossing routing and within-cluster values
gives a bilinear interaction in the groupwise changes. -/
theorem crossed_read_interaction {ι : Type*} (groups : Finset ι)
    (packedRoute exactRoute packedValue exactValue : ι → ℝ) :
    (∑ i ∈ groups, exactRoute i * exactValue i) -
      (∑ i ∈ groups, exactRoute i * packedValue i) -
      (∑ i ∈ groups, packedRoute i * exactValue i) +
      (∑ i ∈ groups, packedRoute i * packedValue i) =
      ∑ i ∈ groups, (exactRoute i - packedRoute i) * (exactValue i - packedValue i) := by
  simp only [← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro i _
  ring

end KAM.ClusterRead

#print axioms KAM.ClusterRead.factor_record_weight
#print axioms KAM.ClusterRead.crossed_read_interaction
