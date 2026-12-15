import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Abel
namespace Transport
variable {E : Type} [AddCommGroup E] (P : E →+ E)
def edit (r d : E) := P r + (d - P d)
theorem identity (r : E) : edit P r r = r := by
  unfold edit
  abel
theorem preserved (r d : E) (h : ∀ x, P (P x) = P x) : P (edit P r d) = P r := by
  unfold edit
  rw [map_add, map_sub, h r, h d, sub_self, add_zero]
theorem affine (r d a : E) (ha : P a = a) : edit P r (d+a) = edit P r d := by
  unfold edit
  rw [map_add, ha]
  abel
theorem recovered (r d : E) (h : ∀ x, P (P x) = P x) : edit P (edit P r d) r = r := by
  unfold edit
  rw [map_add, map_sub, h r, h d]
  abel
end Transport
#print axioms Transport.identity
#print axioms Transport.preserved
#print axioms Transport.affine
#print axioms Transport.recovered
