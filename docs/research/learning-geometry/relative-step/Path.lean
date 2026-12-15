import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
namespace Motion
variable {V : Type} [NormedAddCommGroup V] [NormedSpace ℝ V]
-- A zero gradient gives zero data motion by real division in Lean.
noncomputable def step (decay rate : ℝ) (x g : V) :=
  decay • x - (rate * ‖x‖ / ‖g‖) • g

theorem coefficient (a b r p q : ℝ) (hb : 0 < b) :
    (r * (a*p) / (b*q)) * b = a*(r*p/q) := by
  by_cases h : q = 0
  · simp [h]
  field_simp

-- The gradient can include any positive global clipping multiplier.
theorem rotate (T : V →ₗ[ℝ] V) (iso : ∀ x, ‖T x‖ = ‖x‖)
    (a b decay rate : ℝ) (ha : 0 < a) (hb : 0 < b) (x g : V) :
    step decay rate (a • T x) (b • T g) = a • T (step decay rate x g) := by
  unfold step
  rw [norm_smul, norm_smul, iso, iso, Real.norm_eq_abs, Real.norm_eq_abs,
    abs_of_pos ha, abs_of_pos hb, map_sub, map_smul, map_smul,
    smul_sub, smul_smul, smul_smul, smul_smul, smul_smul,
    coefficient a b rate _ _ hb, mul_comm decay a]

theorem trajectory (T : V →ₗ[ℝ] V) (iso : ∀ x, ‖T x‖ = ‖x‖)
    (a : ℝ) (ha : 0 < a) (b decay rate : ℕ → ℝ) (hb : ∀ n, 0 < b n)
    (x y g h : ℕ → V) (init : y 0 = a • T (x 0))
    (grad : ∀ n, y n = a • T (x n) → h n = b n • T (g n))
    (sx : ∀ n, x (n+1) = step (decay n) (rate n) (x n) (g n))
    (sy : ∀ n, y (n+1) = step (decay n) (rate n) (y n) (h n)) :
    ∀ n, y n = a • T (x n) := by
  intro n
  induction n with
  | zero => exact init
  | succ n ih =>
    rw [sy, sx, grad n ih, ih, rotate T iso a (b n) _ _ ha (hb n)]
#print axioms coefficient
#print axioms rotate
#print axioms trajectory
end Motion
