import Mathlib.Analysis.SpecificLimits.Basic
import Mathlib.LinearAlgebra.BilinearMap
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
The fitted EM Jacobian J satisfies C (J v) w = M v w for all v and w.
Here C is penalized complete curvature, M missing curvature and H = C − M.
The results concern this linearization and supplied real generalized modes.
-/
namespace MixtureSpectrum
open Filter Topology
noncomputable section

variable {V : Type*} [AddCommGroup V] [Module ℝ V]
variable {C M H : LinearMap.BilinForm ℝ V} {v w : V} {a b : ℝ}

/-- The weak form of M v = a C v, tested against every direction. -/
def Mode (C M : LinearMap.BilinForm ℝ V) (v : V) (a : ℝ) : Prop :=
  v ≠ 0 ∧ ∀ u, M v u = a * C v u

/-- Hypotheses at a stationary point with positive definite observed Hessian. -/
structure LocalInfo (C M H : LinearMap.BilinForm ℝ V) : Prop where
  complete_pos : ∀ x, x ≠ 0 → 0 < C x x
  missing_nonneg : ∀ x, 0 ≤ M x x
  observed_pos : ∀ x, x ≠ 0 → 0 < H x x
  split : ∀ x y, C x y = M x y + H x y

theorem rayleigh (info : LocalInfo C M H) (h : Mode C M v a) :
    M v v / C v v = a ∧ H v v / C v v = 1 - a := by
  have hc := (info.complete_pos v h.1).ne'
  constructor
  · exact (div_eq_iff hc).mpr (h.2 v)
  · apply (div_eq_iff hc).mpr
    rw [sub_mul, one_mul, ← h.2 v]
    exact eq_sub_of_add_eq' (info.split v v).symm

theorem contracts (info : LocalInfo C M H) (h : Mode C M v a) :
    0 ≤ a ∧ a < 1 := by
  have hc := info.complete_pos v h.1
  obtain ⟨hm, hh⟩ := rayleigh info h
  constructor
  · exact hm ▸ div_nonneg (info.missing_nonneg v) hc.le
  · have hp := div_pos (info.observed_pos v h.1) hc
    exact sub_pos.mp (hh ▸ hp)

theorem powers_vanish (info : LocalInfo C M H) (h : Mode C M v a) :
    Tendsto (fun n : ℕ => a ^ n) atTop (𝓝 0) :=
  tendsto_pow_atTop_nhds_zero_of_lt_one (contracts info h).1 (contracts info h).2

theorem distinct_orthogonal (cs : ∀ x y, C x y = C y x)
    (ms : ∀ x y, M x y = M y x)
    (hv : Mode C M v a) (hw : Mode C M w b) (hne : a ≠ b) :
    C v w = 0 := by
  have e : (a - b) * C v w = 0 := by
    rw [sub_mul, ← hv.2 w, ms v w, hw.2 v, cs w v, sub_self]
  exact (mul_eq_zero.mp e).resolve_left (sub_ne_zero.mpr hne)

variable {J : V →ₗ[ℝ] V}

theorem jacobian_mode (info : LocalInfo C M H)
    (eqn : ∀ x y, C (J x) y = M x y) (h : Mode C M v a) :
    J v = a • v := by
  by_contra hne
  let d := J v - a • v
  have hp : 0 < C d d := info.complete_pos d (sub_ne_zero.mpr hne)
  have hz : C d d = 0 := by
    change C (J v - a • v) d = 0
    rw [map_sub C (J v) (a • v), map_smul C a v, LinearMap.sub_apply,
        LinearMap.smul_apply, smul_eq_mul,
        eqn, h.2 d, sub_self]
  exact hp.ne' hz

theorem iterate_mode (info : LocalInfo C M H)
    (eqn : ∀ x y, C (J x) y = M x y) (h : Mode C M v a) (n : ℕ) :
    J^[n] v = (a ^ n) • v := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [Function.iterate_succ_apply', ih, map_smul, jacobian_mode info eqn h,
        smul_smul, pow_succ]

theorem energy_vanishes (info : LocalInfo C M H)
    (eqn : ∀ x y, C (J x) y = M x y) (h : Mode C M v a) :
    Tendsto (fun n : ℕ => C (J^[n] v) (J^[n] v)) atTop (𝓝 0) := by
  have hp := powers_vanish info h
  have ht := hp.mul (hp.mul (tendsto_const_nhds (x := C v v)))
  simpa only [iterate_mode info eqn h, map_smul, LinearMap.smul_apply,
    smul_eq_mul, zero_mul] using ht

#print axioms rayleigh
#print axioms contracts
#print axioms powers_vanish
#print axioms distinct_orthogonal
#print axioms jacobian_mode
#print axioms iterate_mode
#print axioms energy_vanishes
end
end MixtureSpectrum
