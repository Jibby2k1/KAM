import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Data.Real.Sqrt
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

/- Coordinate dependence of suppressing diagonal terms.
   Terms depending only on the fixed third input are folded into the constant. -/
namespace DiagonalTrap
noncomputable section

def u (x y : ℝ) := (x+y) / Real.sqrt 2
def v (x y : ℝ) := (y-x) / Real.sqrt 2
def off (a b c d x y : ℝ) := a + b*x + c*y + d*x*y
def rotated (a b c d x y : ℝ) := off a b c d (u x y) (v x y)
def contrast (q : ℝ → ℝ → ℝ) (x y : ℝ) := (q x y-q x (-y)-q (-x) y+q (-x) (-y))/4
def energy (q : ℝ → ℝ → ℝ) (x y : ℝ) :=
    ((q x y)^2+(q x (-y))^2+(q (-x) y)^2+(q (-x) (-y))^2)/4

theorem two_sq : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt (by norm_num)

theorem recode_product (x y : ℝ) : ((u x y)^2 - (v x y)^2)/2 = x*y := by
  unfold u v
  rw [div_pow, div_pow, two_sq]
  ring

theorem rotate_cross (x y : ℝ) : u x y * v x y = (y^2-x^2)/2 := by
  unfold u v
  rw [div_mul_div_comm, ← sq, two_sq]
  ring

theorem off_contrast (a b c d x y : ℝ) : contrast (off a b c d) x y = d*x*y := by
  unfold contrast off
  ring

theorem rotated_formula (a b c d x y : ℝ) :
    rotated a b c d x y =
    a + (b-c)/Real.sqrt 2 * x + (b+c)/Real.sqrt 2 * y + d*(y^2-x^2)/2 := by
  unfold rotated off
  rw [mul_assoc d, rotate_cross]
  unfold u v
  ring

theorem zero_after_rotation (a b c d x y : ℝ) : contrast (rotated a b c d) x y = 0 := by
  unfold contrast
  simp_rw [rotated_formula]
  ring

theorem energy_nonnegative (q : ℝ → ℝ → ℝ) (x y : ℝ) : 0 ≤ energy q x y := by
  unfold energy
  linarith [sq_nonneg (q x y),sq_nonneg (q x (-y)),sq_nonneg (q (-x) y),sq_nonneg (q (-x) (-y))]

theorem product_decomposition (q : ℝ → ℝ → ℝ) (x y s : ℝ) :
    energy (fun a b => q a b - (a*b+s)) x y =
    (x*y)^2 + energy (fun a b => q a b - s) x y - 2*x*y*contrast q x y := by
  unfold energy contrast
  ring

theorem lost_product (a b c d x y s : ℝ) :
    (x*y)^2 ≤ energy (fun z w => rotated a b c d z w - (z*w+s)) x y := by
  rw [product_decomposition,zero_after_rotation,mul_zero,sub_zero]
  exact le_add_of_nonneg_right (energy_nonnegative _ _ _)

theorem lost_square (a b c d x z y s : ℝ) :
    (x^2-z^2)^2/4 ≤
    ((off a b c d x y-(x^2+s))^2 + (off a b c d (-x) y-(x^2+s))^2 +
    (off a b c d z y-(z^2+s))^2 + (off a b c d (-z) y-(z^2+s))^2)/4 := by
  unfold off
  nlinarith [sq_nonneg (2*(a+c*y-s)-x^2-z^2),
             sq_nonneg ((b+d*y)*x),sq_nonneg ((b+d*y)*z)]

/- The sharp log-loss floor for each fixed sign rectangle. -/
def sp (x : ℝ) := Real.log (1 + Real.exp x)
def sigmoid (x : ℝ) := Real.exp x / (1 + Real.exp x)
def logLoss (p x : ℝ) := sp x - p*x

theorem inverse_link (m : ℝ) (hm : 0 < m) (hm' : m < 1) :
    sigmoid (Real.log (m/(1-m))) = m := by
  have h := sub_pos.mpr hm'
  rw [sigmoid,Real.exp_log (div_pos hm h)]
  field_simp
  ring

theorem softplus_tangent (x c : ℝ) :
    sp c + sigmoid c * (x-c) ≤ sp x := by
  let y := sigmoid c * (x-c)
  have hc := Real.exp_pos c
  have hy : (1+Real.exp c)*y = Real.exp c*(x-c) := by
    unfold y sigmoid
    have h : 0 < 1 + Real.exp c := by linarith
    field_simp
  have step : 1 + Real.exp c ≤ Real.exp (-y) + Real.exp c * Real.exp (x-c-y) := by
    have a := Real.add_one_le_exp (-y)
    have b := mul_le_mul_of_nonneg_left (Real.add_one_le_exp (x-c-y)) hc.le
    linarith
  have box : (1+Real.exp c)*Real.exp y ≤ 1 + Real.exp x := by
    have r := mul_le_mul_of_nonneg_right step (Real.exp_pos y).le
    rw [add_mul (Real.exp (-y)),
        ← Real.exp_add (-y), neg_add_cancel, Real.exp_zero,
        ← Real.exp_add c, ← Real.exp_add (c+(x-c-y)), show c + (x - c - y) + y = x by ring] at r
    exact r
  have L := Real.log_le_log (mul_pos (by linarith : 0<1+Real.exp c) (Real.exp_pos y)) box
  rw [Real.log_mul (by linarith) (Real.exp_pos y).ne',Real.log_exp] at L
  exact L

def signRisk (q : ℝ → ℝ → ℝ) (x y p n : ℝ) :=
  (logLoss p (q x y)+logLoss n (q x (-y))+logLoss n (q (-x) y)+logLoss p (q (-x) (-y)))/4

theorem supporting_bound (q : ℝ → ℝ → ℝ) (x y p n c : ℝ)
    (hm : sigmoid c = (p+n)/2) :
    logLoss ((p+n)/2) c - (p-n)/2 * contrast q x y ≤ signRisk q x y p n := by
  have h : ∀ v, sp c + ((p+n)/2)*(v-c) ≤ sp v := by
    intro v
    rw [← hm]
    exact softplus_tangent v c
  unfold signRisk logLoss contrast
  linarith [h (q x y),h (q x (-y)),h (q (-x) y),h (q (-x) (-y))]

theorem rotated_loss_floor (a b c d x y p n : ℝ)
    (h : 0 < (p+n)/2) (h' : (p+n)/2 < 1) :
    let m := (p+n)/2
    logLoss m (Real.log (m/(1-m))) ≤ signRisk (rotated a b c d) x y p n := by
  have r := supporting_bound (rotated a b c d) x y p n _ (inverse_link _ h h')
  rw [zero_after_rotation,mul_zero,sub_zero] at r
  exact r

theorem constant_attains (x y p n c : ℝ) :
    signRisk (fun _ _ => c) x y p n = logLoss ((p+n)/2) c := by
  unfold signRisk logLoss
  ring


/- Under exchange of the two magnitudes, even one shared constant achieves
   lower or equal expected loss than the unrestricted rotated-off fit. -/
theorem exchange_dominance (a b c d x y p n : ℝ) :
    let q := rotated a b c d
    logLoss ((p+n)/2) a ≤ (signRisk q x y p n + signRisk q y x p n)/2 := by
  let q := rotated a b c d
  have t : ∀ v z, logLoss z a + (sigmoid a-z)*(v-a) ≤ logLoss z v := by
    intro v z
    unfold logLoss
    linarith [softplus_tangent v a]
  have h : ∀ x y, logLoss ((p+n)/2) a +
      (sigmoid a-(p+n)/2)*(d*(y^2-x^2)/2) ≤ signRisk q x y p n := by
    intro x y
    have one := t (q x y) p
    have two := t (q x (-y)) n
    have three := t (q (-x) y) n
    have four := t (q (-x) (-y)) p
    unfold signRisk logLoss q at *
    simp_rw [rotated_formula] at one two three four ⊢
    linarith
  dsimp only
  linarith [h x y,h y x]

theorem constant_optimal (m z : ℝ) (h : 0 < m) (h' : m < 1) :
    logLoss m (Real.log (m/(1-m))) ≤ logLoss m z := by
  have t := softplus_tangent z (Real.log (m/(1-m)))
  rw [inverse_link m h h'] at t
  unfold logLoss
  linarith

#print axioms two_sq
#print axioms recode_product
#print axioms rotate_cross
#print axioms off_contrast
#print axioms rotated_formula
#print axioms zero_after_rotation
#print axioms energy_nonnegative
#print axioms product_decomposition
#print axioms lost_product
#print axioms lost_square
#print axioms inverse_link
#print axioms softplus_tangent
#print axioms supporting_bound
#print axioms rotated_loss_floor
#print axioms constant_attains
#print axioms exchange_dominance
#print axioms constant_optimal
end
end DiagonalTrap
