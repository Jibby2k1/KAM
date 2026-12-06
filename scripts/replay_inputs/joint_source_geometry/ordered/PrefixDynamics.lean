import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.Ring.Abs
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

namespace PrefixDynamics

noncomputable def update (a t x : ℝ) : ℝ := a*x+t

/-- Histories under identical future inputs lose a factor of |a| in state
separation per update. -/
theorem contraction_ratio (a t x y : ℝ) :
    |update a t x - update a t y| = |a| * |x-y| := by
  have h : update a t x - update a t y = a*(x-y) := by unfold update; ring
  rw [h,abs_mul]

/-- When the incoming embedding stays constant, the normalized state
update has this unique equilibrium for any non-unit persistence. -/
theorem equilibrium (a t x : ℝ) (ha : a ≠ 1) :
    update a t x = x ↔ x = t/(1-a) := by
  have hd : 1-a ≠ 0 := sub_ne_zero.mpr (Ne.symm ha)
  constructor
  · intro h
    apply (eq_div_iff hd).mpr
    unfold update at h
    linarith
  · intro h
    have hx := (eq_div_iff hd).mp h
    unfold update
    linarith

/-- An isolated difference decays exponentially under identical later inputs. -/
theorem shared_future {a : ℝ} (inputs : List ℝ) (x y : ℝ) :
    |inputs.foldl (fun s t => update a t s) x - inputs.foldl (fun s t => update a t s) y|
      = |a| ^ inputs.length * |x-y| := by
  induction inputs generalizing x y with
  | nil => simp
  | cons t ts ih =>
      simp only [List.foldl_cons,List.length_cons,ih,contraction_ratio,pow_succ]
      ring

end PrefixDynamics

#print axioms PrefixDynamics.contraction_ratio
#print axioms PrefixDynamics.equilibrium
#print axioms PrefixDynamics.shared_future
