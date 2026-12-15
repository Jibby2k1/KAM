import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Abel
import Mathlib.Tactic.Ring
namespace Frame
variable {E F : Type} [AddCommGroup E] [AddCommGroup F]
variable (V V₀ : E →+ F) (W : F →+ E) (φ : F → F) (q : E) (b μ : F)
def bend := q + W (φ (V q + b) - μ)
theorem transport (A : E ≃+ E) (h : ∀ x, V₀ (A x) = V x) :
    bend V₀ (A.toAddMonoidHom.comp W) φ (A q) b μ = A (bend V W φ q b μ) := by
  unfold bend
  rw [h, map_add]
  rfl
theorem score (A : E ≃+ E) (h : ∀ x, V₀ (A x) = V x) (k : E →+ ℝ) :
    (k.comp A.symm.toAddMonoidHom) (bend V₀ (A.toAddMonoidHom.comp W) φ (A q) b μ) =
    k (bend V W φ q b μ) := by
  rw [transport V V₀ W φ q b μ A h]
  change k (A.symm (A _)) = _
  rw [A.symm_apply_apply]
theorem fixed (A : E ≃+ E) (D R : F ≃+ F) (b₀ μ₀ : F)
    (h : ∀ x, V₀ (A x) = D (V x))
    (p : ∀ y, φ (D y) = R (φ y))
    (t : E) (ht : t = A (W (R.symm μ₀ - μ))) (hb : V₀ t + b₀ = D b) :
    bend V₀ (A.toAddMonoidHom.comp (W.comp R.symm.toAddMonoidHom)) φ
      (A q + t) b₀ μ₀ = A (bend V W φ q b μ) := by
  unfold bend
  rw [map_add V₀, add_assoc (V₀ (A q)), h, hb, ← map_add D, p]
  change A q + t + A (W (R.symm (R (φ (V q + b)) - μ₀))) = _
  rw [map_sub R.symm, R.symm_apply_apply, ht]
  simp only [map_add, map_sub]
  abel
theorem absScale (d x : ℝ) : |d*x| = |d| * |x| := abs_mul d x
theorem existsFrame (L M : E ≃+ F) :
    ∃ A : E ≃+ E, ∀ x, M (A x) = L x := by
  refine ⟨L.trans M.symm, ?_⟩
  intro x
  exact M.apply_symm_apply (L x)
end Frame
#print axioms Frame.existsFrame
#print axioms Frame.transport
#print axioms Frame.score
#print axioms Frame.fixed
#print axioms Frame.absScale
