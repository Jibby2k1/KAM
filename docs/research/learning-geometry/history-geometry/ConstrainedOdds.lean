import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.Module.LinearMap.Basic
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! A single nonzero response functional and an exact linear solve.
No finite-sample or floating-point assumptions are implicit. -/
namespace ConstrainedOdds
noncomputable section
variable {V : Type*} [AddCommGroup V] [Module ℝ V]
abbrev Form (V : Type*) [AddCommGroup V] [Module ℝ V] := V →ₗ[ℝ] V →ₗ[ℝ] ℝ

def Symm (A : Form V) := ∀ x y, A x y = A y x
def Pos (A : Form V) := ∀ x : V, x ≠ 0 → 0 < A x x
def Nonneg (A : Form V) := ∀ x : V, 0 ≤ A x x
def unit (m : V →ₗ[ℝ] ℝ) (w : V) := (m w)⁻¹ • w

variable {A C R : Form V} {m : V →ₗ[ℝ] ℝ} {w x g : V} {r : ℝ}

theorem positiveDenominator (pa : Pos A) (nm : m ≠ 0) (hw : A w = m) :
    0 < m w := by
  have hn : w ≠ 0 := by
    intro h
    apply nm
    rw [← hw, h, map_zero]
  have h := pa w hn
  rw [hw] at h
  exact h

theorem feasible (d : 0 < m w) : m (unit m w) = 1 := by
  rw [unit, map_smul, smul_eq_mul, inv_mul_cancel₀ d.ne']

theorem stationarity (hw : A w = m) (y : V) :
    A (unit m w) y = (m w)⁻¹ * m y := by
  rw [unit, map_smul, LinearMap.smul_apply, smul_eq_mul, hw]

theorem minimumValue (hw : A w = m) (d : 0 < m w) :
    A (unit m w) (unit m w) = (m w)⁻¹ := by
  rw [stationarity hw, feasible d, mul_one]

theorem orthogonal (hw : A w = m) (hx : m x = 0) :
    A (unit m w) x = 0 := by
  rw [stationarity hw, hx, mul_zero]

theorem residualIdentity (sa : Symm A) (x q : V) :
    A x x - A q q = A (x-q) (x-q) + 2 * A q (x-q) := by
  simp only [map_sub, LinearMap.sub_apply, sa x q]
  ring

theorem excess (sa : Symm A) (hw : A w = m) (d : 0 < m w) (hx : m x = 1) :
    A x x - A (unit m w) (unit m w) =
      A (x - unit m w) (x - unit m w) := by
  rw [residualIdentity sa, orthogonal hw (show m (x-unit m w) = 0 by
    rw [map_sub, hx, feasible d, sub_self]), mul_zero, add_zero]

theorem optimizer (sa : Symm A) (pa : Pos A) (nm : m ≠ 0) (hw : A w = m) :
    m (unit m w) = 1 ∧
    ∀ y, m y = 1 → A (unit m w) (unit m w) ≤ A y y ∧
      (A y y = A (unit m w) (unit m w) ↔ y = unit m w) := by
  have d := positiveDenominator pa nm hw
  refine ⟨feasible d, ?_⟩
  intro y hy
  by_cases h : y = unit m w
  · subst y
    exact ⟨le_rfl, iff_of_true rfl rfl⟩
  · have hlt : A (unit m w) (unit m w) < A y y := by
      apply sub_pos.mp
      rw [excess sa hw d hy]
      exact pa _ (sub_ne_zero.mpr h)
    exact ⟨hlt.le, iff_of_false hlt.ne' h⟩

theorem ridgeEval (C R : Form V) (r : ℝ) (x y : V) :
    (C + r • R) x y = C x y + r * R x y := by
  rw [LinearMap.add_apply, LinearMap.smul_apply, LinearMap.add_apply,
    LinearMap.smul_apply, smul_eq_mul]

theorem ridgeSymmetry (sc : Symm C) (sr : Symm R) (r : ℝ) :
    Symm (C + r • R) := by
  intro a b
  rw [ridgeEval, ridgeEval, sc a b, sr a b]

theorem ridgePositive (nc : Nonneg C) (pr : Pos R) (hr : 0 < r) :
    Pos (C + r • R) := by
  intro y hn
  rw [ridgeEval]
  exact add_pos_of_nonneg_of_pos (nc y) (mul_pos hr (pr y hn))

theorem ridgeDistance (sc : Symm C) (sr : Symm R) (nc : Nonneg C)
    (hw : (C + r • R) w = m) (d : 0 < m w) (hx : m x = 1) :
    r * R (x-unit m w) (x-unit m w) ≤
      (C + r • R) x x - (C + r • R) (unit m w) (unit m w) := by
  rw [excess (ridgeSymmetry sc sr r) hw d hx, ridgeEval]
  exact le_add_of_nonneg_left (nc _)

/-- G is the normalized solution for the reference metric R.
The regularized direction improves the unpenalized cost relative to this G. -/
theorem unpenalizedGap (sc : Symm C) (sr : Symm R)
    (hw : (C + r • R) w = m) (hg : R g = m)
    (d : 0 < m w) (e : 0 < m g) :
    C (unit m g) (unit m g) - C (unit m w) (unit m w) =
    C (unit m g-unit m w) (unit m g-unit m w) +
      2*r * R (unit m g-unit m w) (unit m g-unit m w) := by
  have a := excess (ridgeSymmetry sc sr r) hw d (feasible e)
  have b := excess sr hg e (feasible d)
  have flip : R (unit m w-unit m g) (unit m w-unit m g) =
      R (unit m g-unit m w) (unit m g-unit m w) := by
    simp only [map_sub, LinearMap.sub_apply]
    ring
  rw [flip] at b
  simp only [ridgeEval] at a
  linarith only [a, congrArg (fun z : ℝ => r*z) b]

theorem strictImprovement (sc : Symm C) (sr : Symm R) (nc : Nonneg C)
    (pr : Pos R) (hr : 0 < r) (nm : m ≠ 0)
    (hw : (C + r • R) w = m) (hg : R g = m)
    (hne : unit m g ≠ unit m w) :
    C (unit m w) (unit m w) < C (unit m g) (unit m g) := by
  have d := positiveDenominator (ridgePositive nc pr hr) nm hw
  have e := positiveDenominator pr nm hg
  apply sub_pos.mp
  rw [unpenalizedGap sc sr hw hg d e]
  exact add_pos_of_nonneg_of_pos (nc _) (mul_pos (mul_pos two_pos hr) (pr _ (sub_ne_zero.mpr hne)))

/-- A finite weighted sum of squared centered row responses is nonnegative.
The equation supplies the bridge from an application-specific form C. -/
theorem covarianceNonneg {ι : Type*} (s : Finset ι)
    (weight : ι → ℝ) (f : ι → V →ₗ[ℝ] ℝ)
    (hw : ∀ i ∈ s, 0 ≤ weight i)
    (repr : ∀ a b, C a b = ∑ i ∈ s, weight i * (f i a * f i b)) :
    Nonneg C := by
  intro a
  rw [repr]
  exact Finset.sum_nonneg (fun i hi => mul_nonneg (hw i hi) (mul_self_nonneg _))

theorem covarianceSymm {ι : Type*} (s : Finset ι)
    (weight : ι → ℝ) (f : ι → V →ₗ[ℝ] ℝ)
    (repr : ∀ a b, C a b = ∑ i ∈ s, weight i * (f i a * f i b)) :
    Symm C := by
  intro a b
  rw [repr, repr]
  exact Finset.sum_congr rfl (fun _ _ => by rw [mul_comm (f _ a) (f _ b)])

/-- One sufficient condition for transferring a strict comparison of two
fixed vectors. The bounds are hypotheses, not generalization guarantees. -/
theorem fixedVectorTransfer {T : Form V} {q : V} {ε₁ ε₂ : ℝ}
    (hg : C g g - T g g ≤ ε₁) (hq : T q q - C q q ≤ ε₂)
    (margin : ε₁ + ε₂ < C g g - C q q) :
    T q q < T g g := by
  linarith
end
end ConstrainedOdds
#print axioms ConstrainedOdds.positiveDenominator
#print axioms ConstrainedOdds.feasible
#print axioms ConstrainedOdds.stationarity
#print axioms ConstrainedOdds.minimumValue
#print axioms ConstrainedOdds.orthogonal
#print axioms ConstrainedOdds.residualIdentity
#print axioms ConstrainedOdds.excess
#print axioms ConstrainedOdds.optimizer
#print axioms ConstrainedOdds.ridgeEval
#print axioms ConstrainedOdds.ridgeSymmetry
#print axioms ConstrainedOdds.ridgePositive
#print axioms ConstrainedOdds.ridgeDistance
#print axioms ConstrainedOdds.unpenalizedGap
#print axioms ConstrainedOdds.strictImprovement
#print axioms ConstrainedOdds.covarianceNonneg
#print axioms ConstrainedOdds.covarianceSymm
#print axioms ConstrainedOdds.fixedVectorTransfer
