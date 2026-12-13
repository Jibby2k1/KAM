import Mathlib.Analysis.Normed.Operator.NormedSpace
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Module
import Mathlib.Tactic.FieldSimp

/-! Reciprocal state edits in a common real normed space. Each state may be a whole sequence. -/
namespace Reciprocal
noncomputable section
variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

def step (Q : E →L[ℝ] E) := Q - ContinuousLinearMap.id ℝ E
def change (F : E → ℝ) (Q : E →L[ℝ] E) (x : E) := F (Q x) - F x
def remainder (F : E → ℝ) (g : E →L[ℝ] ℝ) (Q : E →L[ℝ] E) (x : E) :=
  change F Q x - g (step Q x)
def defect (Q R : E →L[ℝ] E) (x : E) := R (Q x) - x

theorem step_apply (Q : E →L[ℝ] E) (x : E) : step Q x = Q x - x := by
  rfl

/-- If R is the inverse of Q at x, the two displacements sum to a second-order term. -/
theorem inverse_identity (Q R : E →L[ℝ] E) (x : E) (inv : R (Q x) = x) :
    step Q x + step R x = - step R (step Q x) := by
  simp only [step_apply, map_sub, inv]
  module

theorem inverse_bound (Q R : E →L[ℝ] E) (x : E) (inv : R (Q x) = x) :
    ‖step Q x + step R x‖ ≤ ‖step R‖ * (‖step Q‖ * ‖x‖) := by
  rw [inverse_identity Q R x inv, norm_neg]
  exact ((step R).le_opNorm _).trans
    (mul_le_mul_of_nonneg_left ((step Q).le_opNorm x) (norm_nonneg _))

/-- Exact identity, including the possible inverse defect of a numerical map. -/
theorem decompose (F G : E → ℝ) (g h : E →L[ℝ] ℝ) (Q R : E →L[ℝ] E) (x y : E) :
    change F Q x + change G R y =
      (g-h) (step Q x) + h (step R (y - Q x)) + h (defect Q R x) +
      remainder F g Q x + remainder G h R y := by
  simp only [remainder, ContinuousLinearMap.sub_apply, step_apply, defect, map_sub]
  ring

theorem abs_eval (g : E →L[ℝ] ℝ) (x : E) : |g x| ≤ ‖g‖ * ‖x‖ := by
  rw [← Real.norm_eq_abs]
  exact g.le_opNorm x

theorem abs_five (a b c d e : ℝ) :
    |a+b+c+d+e| ≤ |a|+|b|+|c|+|d|+|e| := by
  linarith [abs_add_le a b, abs_add_le (a+b) c, abs_add_le (a+b+c) d,
    abs_add_le (a+b+c+d) e]

theorem residual_bound (F G : E → ℝ) (g h : E →L[ℝ] ℝ) (Q R : E →L[ℝ] E) (x y : E) :
    |change F Q x + change G R y| ≤
      ‖g-h‖ * ‖step Q x‖ + ‖h‖ * (‖step R‖ * ‖y - Q x‖) + ‖h‖ * ‖defect Q R x‖ +
      |remainder F g Q x| + |remainder G h R y| := by
  rw [decompose F G g h]
  refine (abs_five _ _ _ _ _).trans ?_
  have mid := (abs_eval h (step R (y - Q x))).trans
    (mul_le_mul_of_nonneg_left ((step R).le_opNorm _) (norm_nonneg _))
  exact add_le_add (add_le_add (add_le_add (add_le_add (abs_eval _ _) mid)
    (abs_eval _ _)) le_rfl) le_rfl

theorem residual_triangle (Q : E →L[ℝ] E) (x y : E) :
    ‖y - Q x‖ ≤ ‖y-x‖ + ‖step Q x‖ := by
  rw [show y - Q x = (y-x) - step Q x by rw [step_apply]; module]
  exact norm_sub_le _ _

def budget (g h : E →L[ℝ] ℝ) (x y : E) (ε K L : ℝ) :=
  ε * (‖g-h‖ * ‖x‖ + ‖h‖ * ‖y-x‖) +
  ε^2 * (‖h‖ * ‖x‖ + K * ‖x‖^2 + L * ‖y‖^2)

theorem quadratic_bound (F G : E → ℝ) (g h : E →L[ℝ] ℝ) (Q R : E →L[ℝ] E) (x y : E)
    {ε K L : ℝ} (inv : R (Q x) = x) (dq : ‖step Q‖ ≤ ε) (dr : ‖step R‖ ≤ ε)
    (hk : 0 ≤ K) (hl : 0 ≤ L)
    (rf : |remainder F g Q x| ≤ K * ‖step Q x‖^2)
    (rg : |remainder G h R y| ≤ L * ‖step R y‖^2) :
    |change F Q x + change G R y| ≤ budget g h x y ε K L := by
  have hx := ((step Q).le_opNorm x).trans (mul_le_mul_of_nonneg_right dq (norm_nonneg _))
  have hy := ((step R).le_opNorm y).trans (mul_le_mul_of_nonneg_right dr (norm_nonneg _))
  have h1 := mul_le_mul_of_nonneg_left hx (norm_nonneg (g-h))
  have h2 := mul_le_mul_of_nonneg_left
    (mul_le_mul dr ((residual_triangle Q x y).trans (add_le_add le_rfl hx))
      (norm_nonneg _) ((norm_nonneg _).trans dr)) (norm_nonneg h)
  have h3 := rf.trans (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (norm_nonneg _) hx 2) hk)
  have h4 := rg.trans (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (norm_nonneg _) hy 2) hl)
  have e := residual_bound F G g h Q R x y
  rw [defect, inv, sub_self, norm_zero, mul_zero, add_zero] at e
  refine e.trans ((add_le_add (add_le_add (add_le_add h1 h2) h3) h4).trans (le_of_eq ?_))
  unfold budget
  ring

/-- Equal states and a common first derivative eliminate the term linear in ε. -/
theorem matched (F G : E → ℝ) (g : E →L[ℝ] ℝ) (Q R : E →L[ℝ] E) (x : E)
    {ε K L : ℝ} (inv : R (Q x) = x) (dq : ‖step Q‖ ≤ ε) (dr : ‖step R‖ ≤ ε)
    (hk : 0 ≤ K) (hl : 0 ≤ L)
    (rf : |remainder F g Q x| ≤ K * ‖step Q x‖^2)
    (rg : |remainder G g R x| ≤ L * ‖step R x‖^2) :
    |change F Q x + change G R x| ≤ ε^2 * (‖g‖ * ‖x‖ + (K+L) * ‖x‖^2) := by
  refine (quadratic_bound F G g g Q R x x inv dq dr hk hl rf rg).trans (le_of_eq ?_)
  simp only [budget, sub_self, norm_zero]
  ring

theorem opposite_iff (a b : ℝ) : a*b < 0 ↔ |a+b| < |a-b| := by
  have first := sq_abs (a+b)
  have second := sq_abs (a-b)
  constructor
  · intro h
    by_contra! hc
    nlinarith [pow_le_pow_left₀ (abs_nonneg _) hc 2]
  · intro h
    nlinarith [mul_pos (sub_pos.mpr h) (add_pos_of_nonneg_of_pos (abs_nonneg (a+b))
      ((abs_nonneg _).trans_lt h))]

theorem dominant {a b u : ℝ} (h : |a+b| ≤ u) (large : u < |a|) : a*b < 0 := by
  have left := abs_le.mp h
  rcases lt_or_ge a 0 with ha | ha
  · rw [abs_of_neg ha] at large
    exact mul_neg_of_neg_of_pos ha (by linarith [left.1])
  · rw [abs_of_nonneg ha] at large
    exact mul_neg_of_pos_of_neg (by linarith [(abs_nonneg _).trans h]) (by linarith [left.2])

section Sample
variable {I : Type*} [Fintype I]

def aggregate (w f : I → ℝ) := ∑ i, w i * f i

theorem sample_bound (w a b u : I → ℝ) (hw : ∀ i, 0 ≤ w i)
    (h : ∀ i, |a i + b i| ≤ u i) :
    |aggregate w a + aggregate w b| ≤ aggregate w u := by
  unfold aggregate
  rw [← Finset.sum_add_distrib]
  refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum ?_)
  intro i _
  rw [← mul_add, abs_mul, abs_of_nonneg (hw i)]
  exact mul_le_mul_of_nonneg_left (h i) (hw i)

theorem sample_opposite (w a b u : I → ℝ) (hw : ∀ i, 0 ≤ w i)
    (h : ∀ i, |a i + b i| ≤ u i)
    (margin : aggregate w u < |aggregate w a - aggregate w b|) :
    aggregate w a * aggregate w b < 0 :=
  (opposite_iff _ _).mpr ((sample_bound w a b u hw h).trans_lt margin)

end Sample

/-! Opposite signs are not automatic, even for arbitrarily small orthogonal edits. -/
def turn (u v : ℝ) (p : ℝ × ℝ) := (u*p.1 - v*p.2, v*p.1 + u*p.2)
def sqLen (p : ℝ × ℝ) := p.1^2 + p.2^2
def readout (p : ℝ × ℝ) := p.2^2

theorem orthogonal {u v : ℝ} (h : u^2+v^2 = 1) (p : ℝ × ℝ) :
    sqLen (turn u v p) = sqLen p ∧ turn u (-v) (turn u v p) = p := by
  rcases p with ⟨x,y⟩
  constructor
  · dsimp [sqLen, turn]
    nlinarith only [congrArg (fun t => t*(x^2+y^2)) h]
  · apply Prod.ext
    · dsimp [turn]
      nlinarith only [congrArg (fun t => t*x) h]
    · dsimp [turn]
      nlinarith only [congrArg (fun t => t*y) h]

theorem edit_size (u v : ℝ) (p : ℝ × ℝ) :
    sqLen (turn u v p - p) = ((u-1)^2 + v^2) * sqLen p := by
  simp only [turn, sqLen, Prod.fst_sub, Prod.snd_sub]
  ring

theorem same_sign {δ : ℝ} (hd : 0 < δ) :
    ∃ u v : ℝ, u^2+v^2 = 1 ∧ (u-1)^2+v^2 < δ^2 ∧
      readout (1,0) < readout (turn u v (1,0)) ∧
      readout (1,0) < readout (turn u (-v) (1,0)) := by
  let t := δ/4
  have ht : 0 < t := by unfold t; linarith
  have den : 0 < 1+t^2 := by nlinarith
  let u := (1-t^2)/(1+t^2)
  let v := 2*t/(1+t^2)
  have hv : 0 < v := div_pos (by linarith) den
  have unit : u^2+v^2 = 1 := by
    unfold u v
    field_simp
    ring
  refine ⟨u, v, unit, ?_, ?_, ?_⟩
  · have e : (u-1)^2+v^2 = 4*t^2/(1+t^2) := by
      unfold u v
      field_simp
      ring
    rw [e, div_lt_iff₀ den]
    unfold t
    nlinarith [sq_nonneg (δ^2)]
  · simpa [readout, turn] using sq_pos_of_pos hv
  · simpa [readout, turn] using sq_pos_of_pos hv

end
end Reciprocal
#print axioms Reciprocal.step_apply
#print axioms Reciprocal.inverse_identity
#print axioms Reciprocal.inverse_bound
#print axioms Reciprocal.decompose
#print axioms Reciprocal.abs_eval
#print axioms Reciprocal.abs_five
#print axioms Reciprocal.residual_bound
#print axioms Reciprocal.residual_triangle
#print axioms Reciprocal.quadratic_bound
#print axioms Reciprocal.matched
#print axioms Reciprocal.opposite_iff
#print axioms Reciprocal.dominant
#print axioms Reciprocal.sample_bound
#print axioms Reciprocal.sample_opposite
#print axioms Reciprocal.orthogonal
#print axioms Reciprocal.edit_size
#print axioms Reciprocal.same_sign
