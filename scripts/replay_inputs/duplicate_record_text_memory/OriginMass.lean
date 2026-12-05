import Mathlib.Data.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

namespace OriginMass

-- a is the original mass of one observed record.  r is all other mass.
noncomputable def read (a r v u : ℝ) : ℝ := (a*v+r*u)/(a+r)

theorem flat_clone_shift (a r v u k : ℝ) (h : a+r ≠ 0) (h' : k*a+r ≠ 0) :
    read (k*a) r v u - read a r v u
      = (k-1)*a*r*(v-u)/((k*a+r)*(a+r)) := by
  unfold read
  field_simp [h, h']
  ring

theorem group_mass (a k : ℝ) (hk : k ≠ 0) :
    k*a/k = a := by
  field_simp [hk]

theorem exact_identity_clone_invariant (a r v u k : ℝ) (hk : k ≠ 0) :
    read (k*a/k) r v u = read a r v u := by
  rw [group_mass a k hk]

-- Copied instances of one value alter no read when all admitted values coincide.
theorem value_unanimity (a r v : ℝ) (h : a+r ≠ 0) : read a r v v = v := by
  unfold read
  apply (div_eq_iff h).2
  ring

end OriginMass

#print axioms OriginMass.flat_clone_shift
#print axioms OriginMass.group_mass
#print axioms OriginMass.exact_identity_clone_invariant
#print axioms OriginMass.value_unanimity
