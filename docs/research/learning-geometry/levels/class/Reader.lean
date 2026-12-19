import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp

noncomputable section
namespace Paired
open Real Finset
variable {V H : Type} [AddCommGroup V] [Module ℝ V]

/-- The input includes a constant coordinate. Free linear forms include the intercept. -/
structure Reader (V H : Type) [AddCommGroup V] [Module ℝ V] where
  W : H → V →ₗ[ℝ] ℝ
  a : H → ℝ
  b : H → ℝ

def unit (f : ℝ → ℝ) (a b z : ℝ) := a*z + tanh b * f z
def hinge (x : ℝ) := max x 0

def toHinge (m : Reader V H) : Reader V H where
  W i := (2 : ℝ) • m.W i
  a i := (m.a i - tanh (m.b i))/2
  b := m.b

def toSpline (m : Reader V H) : Reader V H where
  W i := ((1 : ℝ)/2) • m.W i
  a i := 2 * m.a i + tanh (m.b i)
  b := m.b

theorem bounded (t : ℝ) : |tanh t| < 1 := by
  have hp := exp_pos t
  have hn := exp_pos (-t)
  have hs : 0 < (exp t + exp (-t)) / 2 := by linarith
  rw [tanh_eq_sinh_div_cosh, sinh_eq, cosh_eq, abs_lt, lt_div_iff₀ hs, div_lt_iff₀ hs]
  constructor <;> linarith

theorem scalar_identity (a b z : ℝ) :
    unit hinge ((a-tanh b)/2) b (2*z) = unit abs a b z := by
  unfold unit hinge
  rcases le_total 0 z with h|h
  · rw [abs_of_nonneg h, max_eq_left (by linarith)]
    ring
  · rw [abs_of_nonpos h, max_eq_right (by linarith)]
    ring

theorem spline_inverse (m : Reader V H) : toSpline (toHinge m) = m := by
  cases m with
  | mk W a b =>
    simp only [toSpline, toHinge, Reader.mk.injEq, and_true]
    constructor
    · funext i
      rw [smul_smul, show (1:ℝ)/2*2 = 1 by norm_num, one_smul]
    · funext i
      ring

theorem hinge_inverse (m : Reader V H) : toHinge (toSpline m) = m := by
  cases m with
  | mk W a b =>
    simp only [toSpline, toHinge, Reader.mk.injEq, and_true]
    constructor
    · funext i
      rw [smul_smul, show (2:ℝ)*(1/2) = 1 by norm_num, one_smul]
    · funext i
      ring

variable [Fintype H]
def score (f : ℝ → ℝ) (m : Reader V H) (x : V) :=
  (∑ i, unit f (m.a i) (m.b i) (m.W i x)) / sqrt (Fintype.card H : ℝ)

theorem hinge_matches (m : Reader V H) :
    score hinge (toHinge m) = score abs m := by
  funext x
  simp only [score, toHinge, LinearMap.smul_apply, smul_eq_mul, scalar_identity]

theorem spline_matches (m : Reader V H) :
    score abs (toSpline m) = score hinge m := by
  rw [← hinge_matches, hinge_inverse]

theorem equal_classes (V H : Type) [AddCommGroup V] [Module ℝ V] [Fintype H] :
    Set.range (score abs : Reader V H → V → ℝ) =
    Set.range (score hinge : Reader V H → V → ℝ) := by
  ext f
  constructor
  · rintro ⟨m,rfl⟩
    exact ⟨toHinge m, hinge_matches m⟩
  · rintro ⟨m,rfl⟩
    exact ⟨toSpline m, spline_matches m⟩

def paired (g : V → ℝ) (h u : ℝ → V) (a s : ℝ) :=
  g (h a + u s) - g (h a - u s)

def blind (D : ℝ → ℝ → ℝ) := ∀ s, D 1 s = D (-1) s

omit [Module ℝ V] in
theorem affine_cancel (L : V →+ ℝ) (c : ℝ) (h u : ℝ → V) (a s : ℝ) :
    paired (fun x => L x + c) h u a s = 2 * L (u s) := by
  simp only [paired, map_add, map_sub]
  ring

theorem reader_cancel (m : Reader V H) (h u : ℝ → V) (a s : ℝ) :
    paired (score id m) h u a s = 2 * score id m (u s) := by
  simp only [paired, score, ← sub_div, ← sum_sub_distrib, ← mul_div_assoc, Finset.mul_sum]
  congr 1
  apply sum_congr rfl
  intro i _
  simp only [unit, id, map_add, map_sub]
  ring

theorem linear_blind (m : Reader V H) (h u : ℝ → V) :
    blind (paired (score id m) h u) := by
  intro s
  rw [reader_cancel, reader_cancel]

#print axioms bounded
#print axioms scalar_identity
#print axioms spline_inverse
#print axioms hinge_inverse
#print axioms hinge_matches
#print axioms spline_matches
#print axioms equal_classes
#print axioms affine_cancel
#print axioms reader_cancel
#print axioms linear_blind

end Paired
