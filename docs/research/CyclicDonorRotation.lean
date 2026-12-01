import Mathlib.Algebra.BigOperators.Group.Finset.Defs
import Mathlib.Data.Fintype.EquivFin

/-!
### Donor assignment in a context-matched bucket

Each retained source document occupies one consecutive block of positions.
When its block has at most `shift` entries and the bucket contains at least
`2 * shift` entries, rotating by `shift` never assigns an entry from its own
block. The rotation is a permutation and preserves recipient-independent
sums over donated metadata. Recipient-specific weights can change the
weighted mass assigned to a route.
-/
namespace KAM.CyclicDonorRotation

open scoped BigOperators

def rotate {n shift : ℕ} (valid : shift ≤ n) (i : Fin n) : Fin n :=
  ⟨if i.val + shift < n then i.val + shift else i.val + shift - n, by
    have hi := i.isLt
    split <;> omega⟩

/-- The cyclic donor map assigns each original entry exactly once. -/
theorem rotate_bijective {n shift : ℕ} (valid : shift ≤ n) :
    Function.Bijective (rotate valid) := by
  apply Finite.injective_iff_bijective.mp
  intro i j same
  have hi := i.isLt
  have hj := j.isLt
  have vals := congrArg Fin.val same
  apply Fin.ext
  unfold rotate at vals
  dsimp only at vals
  split at vals <;> split at vals <;> omega

/-- If every source group occupies a block of at most `shift` positions,
rotation by `shift` assigns a different group to every position. -/
theorem donor_from_another_group {G : Type*} {n shift : ℕ} (group : Fin n → G)
    (positive : 0 < shift) (balanced : 2 * shift ≤ n)
    (within : ∀ i j : Fin n, group i = group j → i.val < j.val + shift ∧ j.val < i.val + shift)
    (i : Fin n) : group (rotate (show shift ≤ n by omega) i) ≠ group i := by
  intro same
  have tight := within (rotate (show shift ≤ n by omega) i) i same
  unfold rotate at tight
  dsimp only at tight
  have hi := i.isLt
  split at tight <;> omega

/-- Reassignment preserves the unweighted count for every route predicate,
and more generally every additive sum attached only to the donated entry. -/
theorem rotation_preserves_entry_sum {M : Type*} [AddCommMonoid M] {n shift : ℕ}
    (valid : shift ≤ n) (weight : Fin n → M) :
    (∑ i, weight (rotate valid i)) = ∑ i, weight i := by
  exact (Equiv.ofBijective _ (rotate_bijective valid)).sum_comp weight

end KAM.CyclicDonorRotation
