import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.Normed.Module.Basic
import Mathlib.Tactic.Module
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Plain attention, one row in one head, before output projection. -/
namespace Distant
noncomputable section
open Real

variable {I J E : Type*} [Fintype I] [Fintype J] [NormedAddCommGroup E] [NormedSpace ℝ E]
def mass (w : I → ℝ) := ∑ i, w i
def pool (w : I → ℝ) (v : I → E) := ∑ i, w i • v i
def conditional (w : I → ℝ) (v : I → E) := (mass w)⁻¹ • pool w v
def row (a : I → ℝ) (x : I → E) (b : J → ℝ) (v : J → E) := pool a x + pool b v

/-- The actual additive edit is exactly replacement with the same remote weights. -/
theorem exchange (a : I → ℝ) (x : I → E) (b : J → ℝ) (v d : J → E) :
    row a x b v + pool b (fun j => d j - v j) = row a x b d := by
  simp only [row, pool, smul_sub, Finset.sum_sub_distrib]
  module

theorem displacement (a : I → ℝ) (x : I → E) (b : J → ℝ) (v d : J → E) :
    row a x b d - row a x b v = pool b (fun j => d j - v j) := by
  rw [← exchange a x b v d, add_sub_cancel_left]

theorem exchange_bound (a : I → ℝ) (x : I → E) {b : J → ℝ} (hb : ∀ j, 0 ≤ b j)
    (v d : J → E) {R : ℝ} (hr : ∀ j, ‖d j - v j‖ ≤ R) :
    ‖row a x b d - row a x b v‖ ≤ mass b * R := by
  rw [displacement, pool, mass, Finset.sum_mul]
  refine le_trans (norm_sum_le _ _) (Finset.sum_le_sum ?_)
  intro j _
  rw [norm_smul, Real.norm_of_nonneg (hb j)]
  exact mul_le_mul_of_nonneg_left (hr j) (hb j)

theorem uniform_shift (a : I → ℝ) (x : I → E) (b : J → ℝ) (v : J → E) (z : E) :
    row a x b (fun j => v j + z) - row a x b v = mass b • z := by
  rw [displacement]
  simp only [add_sub_cancel_left, pool, mass, Finset.sum_smul]

theorem sharp_bound (a : I → ℝ) (x : I → E) (b : J → ℝ) (v : J → E)
    (hb : 0 ≤ mass b) (z : E) :
    ‖row a x b (fun j => v j + z) - row a x b v‖ = mass b * ‖z‖ := by
  rw [uniform_shift, norm_smul, Real.norm_of_nonneg hb]

theorem mass_pos {w : I → ℝ} [Nonempty I] (hw : ∀ i, 0 < w i) : 0 < mass w :=
  Finset.sum_pos (fun i _ => hw i) Finset.univ_nonempty

theorem renormalized (w : I → ℝ) (v : I → E) :
    conditional w v = pool (fun i => w i / mass w) v := by
  simp only [conditional, pool, Finset.smul_sum, smul_smul, div_eq_mul_inv,
    mul_comm (mass w)⁻¹]

/-- Normalizing the retained portion of a softmax equals a fresh softmax over that portion. -/
theorem softmax_restrict (s : I → ℝ) {Z : ℝ} (hz : 0 < Z) (i : I) :
    (exp (s i) / Z) / mass (fun j => exp (s j) / Z) =
      exp (s i) / ∑ j, exp (s j) := by
  unfold mass
  simp only [div_eq_mul_inv _ Z, ← Finset.sum_mul]
  exact mul_div_mul_right _ _ (inv_ne_zero hz.ne')

theorem reconstruct {w : I → ℝ} (hw : 0 < mass w) (v : I → E) :
    mass w • conditional w v = pool w v := by
  rw [conditional, smul_smul, mul_inv_cancel₀ hw.ne', one_smul]

theorem exchange_norm (a : I → ℝ) (x : I → E) {b : J → ℝ} (hb : 0 < mass b)
    (v d : J → E) :
    ‖row a x b d - row a x b v‖ = mass b * ‖conditional b d - conditional b v‖ := by
  rw [row, row, add_sub_add_left_eq_sub, ← reconstruct hb d, ← reconstruct hb v,
      ← smul_sub, norm_smul, Real.norm_of_nonneg hb.le]

theorem suppression {a : I → ℝ} (x : I → E) {b : J → ℝ} (v : J → E)
    (ha : 0 < mass a) (hb : 0 < mass b) (hn : mass a + mass b = 1) :
    row a x b v - conditional a x = mass b • (conditional b v - conditional a x) := by
  rw [row, ← reconstruct ha x, ← reconstruct hb v, smul_sub]
  rw [show mass a = 1 - mass b by linarith]
  module

theorem suppression_norm {a : I → ℝ} (x : I → E) {b : J → ℝ} (v : J → E)
    (ha : 0 < mass a) (hb : 0 < mass b) (hn : mass a + mass b = 1) :
    ‖row a x b v - conditional a x‖ = mass b * ‖conditional b v - conditional a x‖ := by
  rw [suppression x v ha hb hn, norm_smul, Real.norm_of_nonneg hb.le]

theorem no_remote [IsEmpty J] {a : I → ℝ} (x : I → E) (b : J → ℝ) (v : J → E)
    (ha : mass a = 1) : row a x b v = conditional a x := by
  simp [row, conditional, ha, pool]

/-! Two paired prefixes. Each has three local keys and one remote key.
    Labels are ±1 and the decoder's binary logit difference is its scalar input. -/
def localWeight (_ : Fin 3) : ℝ := 1/6
def farWeight (_ : Unit) : ℝ := 1/2
def recent (y : ℝ) (_ : Fin 3) := 2*y
def remote (y : ℝ) (_ : Unit) := y
def nll (y z : ℝ) := log (1 + exp (-(y*z)))

theorem example_mass :
    mass localWeight = 1/2 ∧ mass farWeight = 1/2 := by
  norm_num [localWeight, farWeight, mass]

theorem example_rows (y : ℝ) :
    row localWeight (recent y) farWeight (remote y) = 3*y/2 ∧
    row localWeight (recent y) farWeight (remote (-y)) = y/2 ∧
    conditional localWeight (recent y) = 2*y := by
  rw [conditional, example_mass.1]
  norm_num [row, pool, localWeight, farWeight, recent, remote]
  constructor
  · ring
  constructor <;> ring

theorem margin {y z w : ℝ} (h : y*w < y*z) : nll y z < nll y w := by
  apply log_lt_log (add_pos zero_lt_one (exp_pos _))
  exact add_lt_add_left (exp_lt_exp.mpr (neg_lt_neg h)) _

theorem opposite_effects {y : ℝ} (hy : y^2 = 1) :
    let own := row localWeight (recent y) farWeight (remote y)
    let exchanged := own + pool farWeight (fun j => remote (-y) j - remote y j)
    let suppressed := conditional localWeight (recent y)
    nll y suppressed < nll y own ∧ nll y own < nll y exchanged := by
  dsimp only
  rw [exchange, (example_rows y).1, (example_rows y).2.1, (example_rows y).2.2]
  constructor <;> apply margin <;> nlinarith

end
end Distant
#print axioms Distant.exchange
#print axioms Distant.displacement
#print axioms Distant.exchange_bound
#print axioms Distant.uniform_shift
#print axioms Distant.sharp_bound
#print axioms Distant.mass_pos
#print axioms Distant.renormalized
#print axioms Distant.softmax_restrict
#print axioms Distant.reconstruct
#print axioms Distant.exchange_norm
#print axioms Distant.suppression
#print axioms Distant.suppression_norm
#print axioms Distant.no_remote
#print axioms Distant.example_mass
#print axioms Distant.example_rows
#print axioms Distant.margin
#print axioms Distant.opposite_effects
