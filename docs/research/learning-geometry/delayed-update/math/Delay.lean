import Mathlib.Data.Real.Sqrt
import Mathlib.Analysis.SpecificLimits.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

open Filter Topology
namespace Delay
noncomputable section

-- One coordinate. The gradient is the input actually used by AdamW after clipping.
def first (b m g : ℝ) := b*m + (1-b)*g
def second (c v g : ℝ) := c*v + (1-c)*g^2
def scale (η b c v ε : ℝ) (t : ℕ) :=
  η / ((1-b^t) * (Real.sqrt (v/(1-c^t)) + ε))
def step (q a w m : ℝ) := q*w - a*m
def update (η b c d ε w m v g : ℝ) (t : ℕ) :=
  step (1-η*d) (scale η b c (second c v g) ε t) w (first b m g)

theorem scalePos (η b c v ε : ℝ) (t : ℕ)
    (he : 0 < η) (hc : b^t < 1) (hp : 0 < ε) :
    0 < scale η b c v ε t := by
  unfold scale
  exact div_pos he (mul_pos (sub_pos.mpr hc) (add_pos_of_nonneg_of_pos (Real.sqrt_nonneg _) hp))

theorem firstCarry (b h m g : ℝ) :
    first b (m+h) g - first b m g = b*h := by
  unfold first
  ring

theorem postEdit (η b c d ε w m v g h : ℝ) (t : ℕ) :
    update η b c d ε w (m+h) v g t =
      update η b c d ε w m v g t - scale η b c (second c v g) ε t * b*h := by
  unfold update step first
  ring

theorem uniqueEdit (q a w b m g h z : ℝ) :
    step q a w (first b (m+h) g) = step q a w (first b m g) + z ↔
      z = -a*b*h := by
  unfold step first
  constructor <;> intro hz <;> linarith

theorem nextGap (q a w b m g g' h : ℝ) :
    step q a w (first b (first b (m+h) g) g') -
      step q a w (first b (first b m g) g') = -a*b^2*h := by
  unfold step first
  ring

theorem delayedSeparation (q a w b m g g' h : ℝ)
    (ha : a ≠ 0) (hb : b ≠ 0) (hh : h ≠ 0) :
    step q a w (first b (first b (m+h) g) g') ≠
      step q a w (first b (first b m g) g') := by
  apply sub_ne_zero.mp
  rw [nextGap]
  exact mul_ne_zero (mul_ne_zero (neg_ne_zero.mpr ha) (pow_ne_zero 2 hb)) hh

-- General remainder allowing unequal gradients and denominators.
theorem feedback (q a a' w w' m m' g g' b : ℝ) :
    step q a' w' (first b m' g') - step q a w (first b m g) =
      q*(w'-w) - a*b*(m'-m) - a*(1-b)*(g'-g) - (a'-a)*first b m' g' := by
  unfold first step
  ring

theorem driftBound (q a a' w w' m m' g g' b : ℝ) :
    |(step q a' w' (first b m' g') - step q a w (first b m g)) -
       (q*(w'-w) - a*b*(m'-m))| ≤
    |a*(1-b)*(g'-g)| + |(a'-a)*first b m' g'| := by
  rw [feedback]
  have aux (x y z : ℝ) : |x-y-z-x| ≤ |y|+|z| := by
    rw [show x-y-z-x = -(y+z) by ring, abs_neg]
    exact abs_add_le y z
  exact aux _ _ _

-- The time index starts at the matched endpoint, after the position-only edit.
def kernel (q a : ℕ → ℝ) (b : ℝ) : ℕ → ℝ
  | 0 => 0
  | n+1 => q n * kernel q a b n + a n * b^(n+2)

theorem commonPath (q a g x y m r : ℕ → ℝ) (b h : ℝ)
    (hw : x 0 = y 0) (hm : m 0 - r 0 = b*h)
    (hx : ∀ n, x (n+1) = step (q n) (a n) (x n) (m (n+1)))
    (hy : ∀ n, y (n+1) = step (q n) (a n) (y n) (r (n+1)))
    (hu : ∀ n, m (n+1) = first b (m n) (g n))
    (hv : ∀ n, r (n+1) = first b (r n) (g n)) (n : ℕ) :
    m n - r n = b^(n+1)*h ∧ x n - y n = -kernel q a b n*h := by
  induction n with
  | zero => simp [kernel, hw, hm]
  | succ n ih =>
    have gap : m (n+1) - r (n+1) = b^(n+1+1)*h := by
      rw [hu, hv, pow_succ b (n+1), ← sub_add_cancel (m n) (r n), ih.1]
      unfold first
      ring
    refine ⟨gap, ?_⟩
    rw [hx, hy, kernel]
    unfold step
    rw [← sub_add_cancel (m (n+1)) (r (n+1)), gap, ← sub_add_cancel (x n) (y n), ih.2]
    ring

theorem kernelNonneg (q a : ℕ → ℝ) (b : ℝ)
    (hq : ∀ n, 0 ≤ q n) (ha : ∀ n, 0 ≤ a n) (hb : 0 ≤ b) (n : ℕ) :
    0 ≤ kernel q a b n := by
  induction n with
  | zero => simp [kernel]
  | succ n ih =>
    rw [kernel]
    exact add_nonneg (mul_nonneg (hq n) ih) (mul_nonneg (ha n) (pow_nonneg hb _))

theorem kernelPos (q a : ℕ → ℝ) (b : ℝ)
    (hq : ∀ n, 0 ≤ q n) (ha : ∀ n, 0 < a n) (hb : 0 < b) (n : ℕ) :
    0 < kernel q a b (n+1) := by
  rw [kernel]
  exact add_pos_of_nonneg_of_pos
    (mul_nonneg (hq n) (kernelNonneg q a b hq (fun k => (ha k).le) hb.le n))
    (mul_pos (ha n) (pow_pos hb _))

theorem kernelClosed (q a b : ℝ) (hne : q ≠ b) (n : ℕ) :
    kernel (fun _ => q) (fun _ => a) b n = a*b^2*(q^n-b^n)/(q-b) := by
  induction n with
  | zero => simp [kernel]
  | succ n ih =>
    rw [kernel, ih, pow_succ q n, pow_succ b n, pow_add b n 2]
    have hne' : q-b ≠ 0 := sub_ne_zero.mpr hne
    field_simp
    ring

theorem decays (q a b : ℝ) (hne : q ≠ b) (hq : 0 ≤ q) (hu : q < 1)
    (hb : 0 ≤ b) (hv : b < 1) :
    Tendsto (kernel (fun _ => q) (fun _ => a) b) atTop (𝓝 0) := by
  have k := (tendsto_pow_atTop_nhds_zero_of_lt_one hq hu).sub
    (tendsto_pow_atTop_nhds_zero_of_lt_one hb hv)
  rw [funext (kernelClosed q a b hne)]
  simpa using ((k.const_mul (a*b^2)).div_const (q-b))

theorem persists (a b : ℝ) (hb : 0 ≤ b) (hv : b < 1) :
    Tendsto (kernel (fun _ => 1) (fun _ => a) b) atTop (𝓝 (a*b^2/(1-b))) := by
  have k := (tendsto_const_nhds (x:=(1:ℝ))).sub (tendsto_pow_atTop_nhds_zero_of_lt_one hb hv)
  rw [funext (kernelClosed 1 a b (ne_of_gt hv))]
  simpa using ((k.const_mul (a*b^2)).div_const (1-b))

theorem matchedRates (a b : ℝ) (n : ℕ) :
    kernel (fun _ => b) (fun _ => a) b n = n*a*b^(n+1) := by
  induction n with
  | zero => simp [kernel]
  | succ n ih =>
    rw [kernel, ih, Nat.cast_succ, pow_succ b (n+1)]
    ring

theorem comparison (q a : ℕ → ℝ) (b r A : ℝ) (hb : 0 ≤ b)
    (hq : ∀ n, 0 ≤ q n) (ha : ∀ n, 0 ≤ a n)
    (hqr : ∀ n, q n ≤ r) (haA : ∀ n, a n ≤ A) (n : ℕ) :
    kernel q a b n ≤ kernel (fun _ => r) (fun _ => A) b n := by
  induction n with
  | zero => simp [kernel]
  | succ n ih =>
    rw [kernel, kernel]
    exact add_le_add
      (mul_le_mul (hqr n) ih (kernelNonneg q a b hq ha hb n) ((hq n).trans (hqr n)))
      (mul_le_mul_of_nonneg_right (haA n) (pow_nonneg hb _))

theorem uniformDecay (q a : ℕ → ℝ) (b r A : ℝ)
    (hb : 0 ≤ b) (hu : b < 1) (hr : r < 1)
    (hq : ∀ n, 0 ≤ q n) (ha : ∀ n, 0 ≤ a n)
    (hqr : ∀ n, q n ≤ r) (haA : ∀ n, a n ≤ A) :
    Tendsto (kernel q a b) atTop (𝓝 0) := by
  let R := (max r b + 1) / 2
  have hlt : max r b < 1 := max_lt hr hu
  have hR : R < 1 := by unfold R; linarith
  have hR' : max r b < R := by unfold R; linarith
  have hbR := (le_max_right r b).trans_lt hR'
  have hqr' : ∀ n, q n ≤ R := fun n => (hqr n).trans ((le_max_left _ _).trans hR'.le)
  exact tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds
    (decays R A b (ne_of_gt hbR) (hb.trans hbR.le) hR hb hu)
    (kernelNonneg q a b hq ha hb) (comparison q a b R A hb hq ha hqr' haA)

-- An equal-denominator example with changing gradients. The first later gap
-- is −0.81. At the next update a curvature of 20 reverses that gap.
theorem signFlip :
    step 1 1 (-(81/100)) (first (9/10) (81/100) (20 * (-(81/100)))) -
      step 1 1 0 (first (9/10) 0 0) = 81/1000 := by
  unfold step first
  norm_num
end
end Delay
#print axioms Delay.scalePos
#print axioms Delay.firstCarry
#print axioms Delay.postEdit
#print axioms Delay.uniqueEdit
#print axioms Delay.nextGap
#print axioms Delay.delayedSeparation
#print axioms Delay.feedback
#print axioms Delay.driftBound
#print axioms Delay.commonPath
#print axioms Delay.kernelNonneg
#print axioms Delay.kernelPos
#print axioms Delay.kernelClosed
#print axioms Delay.decays
#print axioms Delay.persists
#print axioms Delay.matchedRates
#print axioms Delay.comparison
#print axioms Delay.uniformDecay
#print axioms Delay.signFlip
