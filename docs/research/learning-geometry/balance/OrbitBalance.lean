import Mathlib.Data.Real.Sqrt
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/- The canonical representative for reciprocal positive rescalings.
   The third input is fixed throughout and can be treated as a parameter. -/
namespace OrbitBalance
noncomputable section

def coord (x y : ℝ) := (x / |x|) * Real.sqrt |x*y|
def bal (x y : ℝ) := (coord x y, coord y x)

theorem zero_axis (x : ℝ) : bal x 0 = (0,0) ∧ bal 0 x = (0,0) := by
  simp [bal, coord]

theorem magnitude (x y : ℝ) : |coord x y| = Real.sqrt |x*y| := by
  by_cases hx : x = 0
  · simp [hx, coord]
  unfold coord
  rw [abs_mul, abs_div, abs_abs, abs_of_nonneg (Real.sqrt_nonneg _),
      div_self (abs_ne_zero.mpr hx), one_mul]

theorem preserves (x y : ℝ) : (bal x y).1 * (bal x y).2 = x*y := by
  change coord x y * coord y x = x*y
  unfold coord
  rw [mul_comm y x, mul_mul_mul_comm, ← sq, Real.sq_sqrt (abs_nonneg _),
      div_mul_div_comm, ← abs_mul]
  by_cases h : x*y = 0
  · simp [h]
  exact div_mul_cancel₀ _ (abs_ne_zero.mpr h)

theorem reciprocal (x y : ℝ) {t : ℝ} (ht : 0 < t) :
    bal (t*x) (y/t) = bal x y := by
  have p : t*x*(y/t) = x*y := by field_simp
  have q : y/t*(t*x) = y*x := by field_simp
  have a : t*x / |t*x| = x / |x| := by
    rw [abs_mul, abs_of_pos ht, mul_div_mul_left _ _ ht.ne']
  have b : (y/t) / |y/t| = y / |y| := by
    rw [abs_div, abs_of_pos ht, div_div_div_cancel_right₀ ht.ne']
  unfold bal coord
  rw [a,b,p,q]

theorem on_orbit (x y : ℝ) (hx : x ≠ 0) (hy : y ≠ 0) :
    ∃ t : ℝ, 0 < t ∧ bal x y = (t*x, y/t) := by
  let t := Real.sqrt |x*y| / |x|
  have ht : 0 < t := div_pos (Real.sqrt_pos.mpr (abs_pos.mpr (mul_ne_zero hx hy)))
    (abs_pos.mpr hx)
  have fst : (bal x y).1 = t*x := by
    change x / |x| * Real.sqrt |x*y| = t*x
    unfold t
    ring
  refine ⟨t,ht,Prod.ext fst ?_⟩
  have p := preserves x y
  rw [fst] at p
  apply mul_left_cancel₀ (mul_ne_zero ht.ne' hx)
  rw [p]
  field_simp

theorem same_orbit (x y u v : ℝ) (hx : x ≠ 0) (hy : y ≠ 0) (hu : u ≠ 0) (hv : v ≠ 0) :
    bal x y = bal u v ↔ ∃ t : ℝ, 0 < t ∧ u=t*x ∧ v=y/t := by
  constructor
  · intro h
    obtain ⟨a,ha,h1⟩ := on_orbit x y hx hy
    obtain ⟨b,hb,h2⟩ := on_orbit u v hu hv
    rw [h1,h2,Prod.mk.injEq] at h
    refine ⟨a/b,div_pos ha hb,?_,?_⟩
    · field_simp
      linarith [h.1]
    · have e := (div_eq_div_iff ha.ne' hb.ne').mp h.2
      field_simp
      linarith
  · rintro ⟨c,hc,rfl,rfl⟩
    exact (reciprocal x y hc).symm

theorem idempotent (x y : ℝ) : bal (bal x y).1 (bal x y).2 = bal x y := by
  by_cases hx : x = 0
  · rw [hx,(zero_axis y).2]
    exact (zero_axis 0).1
  by_cases hy : y = 0
  · rw [hy,(zero_axis x).1]
    exact (zero_axis 0).1
  obtain ⟨t,ht,e⟩ := on_orbit x y hx hy
  conv_lhs => rw [e]
  exact reciprocal x y ht

theorem linear_tradeoff (g : ℝ × ℝ → ℝ) (x y s : ℝ) {t : ℝ} (ht : 0 < t) :
    ((t-1)*x)^2 / 4 ≤
      ((g (bal x y) - (x+s))^2 + (g (bal (t*x) (y/t)) - (t*x+s))^2)/2 := by
  rw [reciprocal x y ht]
  nlinarith [sq_nonneg (2*g (bal x y) - (1+t)*x - 2*s)]

/- At any fixed third coordinate a quadratic in two inputs has this form. -/
def quad (a b c d e f x y : ℝ) := a + b*x + c*y + d*x^2 + e*y^2 + f*x*y
def contrast (q : ℝ → ℝ → ℝ) (x y : ℝ) :=
  (q x y - q x (-y) - q (-x) y + q (-x) (-y))/4

theorem quadratic_contrast (a b c d e f x y : ℝ) :
    contrast (quad a b c d e f) x y = f*x*y := by
  unfold contrast quad
  ring

theorem ratio_invariant (a b c d e f x y t : ℝ) (ht : t ≠ 0) :
    contrast (quad a b c d e f) (t*x) (y/t) = contrast (quad a b c d e f) x y := by
  rw [quadratic_contrast, quadratic_contrast]
  field_simp

theorem contrast_can_miss_drift (d x y : ℝ) :
    quad 0 0 0 d 0 1 (4*x) (y/4) - quad 0 0 0 d 0 1 x y = 15*d*x^2 := by
  unfold quad
  ring

#print axioms zero_axis
#print axioms magnitude
#print axioms preserves
#print axioms reciprocal
#print axioms on_orbit
#print axioms same_orbit
#print axioms idempotent
#print axioms linear_tradeoff
#print axioms quadratic_contrast
#print axioms ratio_invariant
#print axioms contrast_can_miss_drift
end
end OrbitBalance
