import Mathlib.Data.Real.Sqrt
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Abel

namespace Angle
noncomputable section
variable {ι : Type} [Fintype ι]

def len (u : ι → ℝ) : ℝ := Real.sqrt (∑ i, u i ^ 2)
def dot (u v : ι → ℝ) : ℝ := ∑ i, u i * v i
def cosine (u v : ι → ℝ) : ℝ := dot u v / (len u * len v)
def lo (x t g d r : ℝ) := max (max |t-g| (x-d-r)) (max (d-x-r) (r-x-d))
def hi (x t g d r : ℝ) := min (t+g) (x+d+r)
def polar (t g z : ℝ) := (z^2 - t^2 - g^2) / (2*t*g)

theorem nonneg (u : ι → ℝ) : 0 ≤ len u := Real.sqrt_nonneg _

theorem square (u : ι → ℝ) : len u ^ 2 = ∑ i, u i ^ 2 :=
  Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)

theorem dotBound (u v : ι → ℝ) : dot u v ≤ len u * len v := by
  apply le_trans (le_abs_self _)
  apply (sq_le_sq₀ (abs_nonneg _) (mul_nonneg (nonneg u) (nonneg v))).mp
  rw [sq_abs, mul_pow, square, square]
  exact Finset.sum_mul_sq_le_sq_mul_sq Finset.univ u v

theorem expand (u v : ι → ℝ) :
    len (u+v)^2 = len u^2 + len v^2 + 2 * dot u v := by
  unfold dot
  rw [square, square, square, Finset.mul_sum, ← Finset.sum_add_distrib,
    ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro i _
  simp only [Pi.add_apply]
  ring

theorem triangle (u v : ι → ℝ) : len (u+v) ≤ len u + len v := by
  apply (sq_le_sq₀ (nonneg _) (add_nonneg (nonneg u) (nonneg v))).mp
  rw [expand]
  nlinarith [dotBound u v]

theorem negLen (u : ι → ℝ) : len (-u) = len u := by simp [len]

theorem tri3 (u v w : ι → ℝ) : len (u+v+w) ≤ len u + len v + len w := by
  linarith [triangle (u+v) w, triangle u v]

theorem lengths (X T G D R : ι → ℝ) (hx : X=T+G+D+R) :
    lo (len X) (len T) (len G) (len D) (len R) ≤ len (T+G) ∧
    len (T+G) ≤ hi (len X) (len T) (len G) (len D) (len R) := by
  have a := triangle (T+G) (-G)
  have b := triangle (T+G) (-T)
  have c := tri3 (T+G) D R
  have d := tri3 X (-(T+G)) (-R)
  have e := tri3 X (-(T+G)) (-D)
  have f := tri3 X (-D) (-R)
  rw [show T+G+ -G = T by abel, negLen] at a
  rw [show T+G+ -T = G by abel, negLen] at b
  rw [← hx] at c
  rw [show X+ -(T+G)+ -R = D by rw [hx]; abel, negLen, negLen] at d
  rw [show X+ -(T+G)+ -D = R by rw [hx]; abel, negLen, negLen] at e
  rw [show X+ -D+ -R = T+G by rw [hx]; abel, negLen, negLen] at f
  unfold lo hi
  refine ⟨max_le (max_le (abs_le.mpr ⟨?_, ?_⟩) ?_) (max_le ?_ ?_), le_min (triangle T G) f⟩ <;> linarith

theorem polarization (u v : ι → ℝ) : cosine u v = polar (len u) (len v) (len (u+v)) := by
  unfold cosine polar
  rw [expand, show len u^2 + len v^2 + 2*dot u v - len u^2 - len v^2 = 2*dot u v by ring,
    mul_assoc, mul_div_mul_left _ _ (by norm_num : (2 : ℝ) ≠ 0)]

theorem mono (t g a b : ℝ) (ht : 0 < t) (hg : 0 < g) (ha : 0 ≤ a) (h : a ≤ b) :
    polar t g a ≤ polar t g b := by
  apply div_le_div_of_nonneg_right _ (le_of_lt (mul_pos (mul_pos (by norm_num) ht) hg))
  linarith [(sq_le_sq₀ ha (ha.trans h)).mpr h]

theorem bounds (X T G D R : ι → ℝ) (hx : X=T+G+D+R)
    (ht : 0 < len T) (hg : 0 < len G) :
    polar (len T) (len G) (lo (len X) (len T) (len G) (len D) (len R)) ≤ cosine T G ∧
    cosine T G ≤ polar (len T) (len G) (hi (len X) (len T) (len G) (len D) (len R)) := by
  have h := lengths X T G D R hx
  rw [polarization]
  refine ⟨mono _ _ _ _ ht hg ?_ h.1, mono _ _ _ _ ht hg (nonneg _) h.2⟩
  exact le_trans (abs_nonneg _) (le_trans (le_max_left _ _) (le_max_left _ _))

theorem belowHalf (X T G D R : ι → ℝ) (hx : X=T+G+D+R)
    (ht : 0 < len T) (hg : 0 < len G)
    (h : (len X + len D + len R)^2 < len T^2 + len G^2 - len T * len G) :
    cosine T G < -(1 : ℝ)/2 := by
  have hsum := (lengths X T G D R hx).2
  have hub := le_trans hsum (min_le_right _ _)
  have hs := (sq_le_sq₀ (nonneg _) ((nonneg _).trans hub)).mpr hub
  rw [expand] at hs
  unfold cosine
  rw [div_lt_iff₀ (mul_pos ht hg)]
  linarith
end
end Angle
#print axioms Angle.nonneg
#print axioms Angle.square
#print axioms Angle.dotBound
#print axioms Angle.expand
#print axioms Angle.triangle
#print axioms Angle.negLen
#print axioms Angle.tri3
#print axioms Angle.lengths
#print axioms Angle.polarization
#print axioms Angle.mono
#print axioms Angle.bounds
#print axioms Angle.belowHalf
