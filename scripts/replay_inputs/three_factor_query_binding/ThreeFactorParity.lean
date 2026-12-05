import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace KAM.ThreeFactorParity

/-- Opposite labels on a reflected input pair require its gold-oriented odd term
to be positive, regardless of the even term. -/
theorem reflected_pair_requires_positive_odd (odd even : ℝ)
    (h : 0 < odd + even ∧ -odd + even < 0) : 0 < odd := by
  linarith only [h.1, h.2]

/-- Four product-positive signs form a tetrahedron about the origin. Add the
nuisance with either sign twice to keep the four points' arithmetic mean zero. -/
theorem positive_parity_representatives_balance (a b c n : ℝ) :
    (a+b+c+n) + (a-b-c+n) + (-a+b-c-n) + (-a-b+c-n) = 0 := by
  ring

theorem fixed_key_linear_odd_cannot_complete (a b c n e₁ e₂ e₃ e₄ : ℝ)
    (h₁ : 0 < (a+b+c+n)+e₁ ∧ -(a+b+c+n)+e₁ < 0)
    (h₂ : 0 < (a-b-c+n)+e₂ ∧ -(a-b-c+n)+e₂ < 0)
    (h₃ : 0 < (-a+b-c-n)+e₃ ∧ -(-a+b-c-n)+e₃ < 0)
    (h₄ : 0 < (-a-b+c-n)+e₄ ∧ -(-a-b+c-n)+e₄ < 0) : False := by
  have hBalance := positive_parity_representatives_balance a b c n
  linarith only [reflected_pair_requires_positive_odd _ _ h₁,
    reflected_pair_requires_positive_odd _ _ h₂, reflected_pair_requires_positive_odd _ _ h₃,
    reflected_pair_requires_positive_odd _ _ h₄, hBalance]

/-- Signed features of reflected opposite-label examples. This is twice the
label correlation of the selected four positive representatives for one hidden feature. -/
noncomputable def signedFeature (a e : ℝ) := (a+e) - (-a+e)

theorem linear_plus_even_zero_label_moment (a b c n e₁ e₂ e₃ e₄ : ℝ) :
    signedFeature (a+b+c+n) e₁ + signedFeature (a-b-c+n) e₂ +
    signedFeature (-a+b-c-n) e₃ + signedFeature (-a-b+c-n) e₄ = 0 := by
  unfold signedFeature
  ring

/-- A nonzero fixed shift forms an odd part from an even function. -/
theorem antisymmetric_even_shift (E : ℝ → ℝ) (even : ∀ x, E (-x) = E x) (a t : ℝ) :
    E (-a+t) - E (-a-t) = -(E (a+t) - E (a-t)) := by
  rw [show -a+t = -(a-t) by ring, show -a-t = -(a+t) by ring, even, even]
  ring

theorem colocated_cubic_witness (u v w : ℝ) :
    ((u+v+w)^3 - (u+v-w)^3 - (u-v+w)^3 + (u-v-w)^3) / 24 = u*v*w := by
  ring

theorem split_quadratic_witness (u v w : ℝ) :
    (((u+v)^2 - (u-v)^2) / 4) * w = u*v*w := by
  ring

end KAM.ThreeFactorParity

#print axioms KAM.ThreeFactorParity.reflected_pair_requires_positive_odd
#print axioms KAM.ThreeFactorParity.positive_parity_representatives_balance
#print axioms KAM.ThreeFactorParity.fixed_key_linear_odd_cannot_complete
#print axioms KAM.ThreeFactorParity.linear_plus_even_zero_label_moment
#print axioms KAM.ThreeFactorParity.antisymmetric_even_shift
#print axioms KAM.ThreeFactorParity.colocated_cubic_witness
#print axioms KAM.ThreeFactorParity.split_quadratic_witness
