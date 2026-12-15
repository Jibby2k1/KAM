import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
open Real
namespace Responsibility
noncomputable def weight (g x : ℝ) := exp (-x) / (exp (-x) + g)
noncomputable def loss (g x : ℝ) := -log ((exp (-x) + g)/2)
theorem slope {g : ℝ} (hg : 0 < g) (x : ℝ) :
    HasDerivAt (loss g) (weight g x) x := by
  have h : 0 < exp (-x) + g := add_pos (exp_pos _) hg
  have k : (exp (-x) + g)/2 ≠ 0 := (half_pos h).ne'
  have e : HasDerivAt (fun v : ℝ => exp (-v)) (exp (-x) * (-1)) x := (hasDerivAt_id' x).neg.exp
  unfold loss weight
  convert (((e.add_const g).div_const 2).log k).neg using 1
  field_simp
theorem curvature {g : ℝ} (hg : 0 < g) (x : ℝ) :
    HasDerivAt (weight g) (-(weight g x * (1-weight g x))) x := by
  have h : 0 < exp (-x) + g := add_pos (exp_pos _) hg
  have e : HasDerivAt (fun v : ℝ => exp (-v)) (exp (-x) * (-1)) x := (hasDerivAt_id' x).neg.exp
  unfold weight
  convert e.div (e.add_const g) h.ne' using 1
  field_simp
  all_goals ring
theorem bounded {g : ℝ} (hg : 0 < g) (x : ℝ) :
    0 < weight g x ∧ weight g x < 1 := by
  have h := exp_pos (-x)
  unfold weight
  exact ⟨div_pos h (add_pos h hg), (div_lt_one (add_pos h hg)).mpr (by linarith)⟩
theorem suppress {g x : ℝ} (hg : 0 < g) :
    weight g x < 1/2 ↔ exp (-x) < g := by
  have h : 0 < exp (-x) + g := add_pos (exp_pos _) hg
  unfold weight
  rw [div_lt_iff₀ h]
  constructor <;> intro hh <;> linarith
theorem chain {g x d : ℝ} (hg : 0 < g) {f : ℝ → ℝ} (hf : HasDerivAt f d x) :
    HasDerivAt (fun y => loss g (f y)) (weight g (f x) * d) x :=
  (slope hg (f x)).comp x hf
end Responsibility
#print axioms Responsibility.slope
#print axioms Responsibility.curvature
#print axioms Responsibility.bounded
#print axioms Responsibility.suppress
#print axioms Responsibility.chain
