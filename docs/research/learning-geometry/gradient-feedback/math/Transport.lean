import Mathlib.Tactic.LinearCombination
import Mathlib.Data.Real.Sqrt
import Mathlib.Algebra.BigOperators.Intervals
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace Transport
noncomputable section
abbrev Path := ℕ → ℝ

-- At local step i the state advances from i to i+1.
-- An impulse is damped only by the steps strictly after it.
def carry (q f : Path) (n : ℕ) : ℝ :=
  ∑ i ∈ Finset.range n, (∏ j ∈ Finset.Ico (i+1) n, q j) * f i

theorem carryZero (q f : Path) : carry q f 0 = 0 := by simp [carry]

theorem carrySucc (q f : Path) (n : ℕ) :
    carry q f (n+1) = q n * carry q f n + f n := by
  unfold carry
  rw [Finset.sum_range_succ, Finset.mul_sum, Finset.Ico_self, Finset.prod_empty, one_mul]
  apply congrArg (· + f n)
  apply Finset.sum_congr rfl
  intro i hi
  rw [Finset.prod_Ico_succ_top (show i+1 ≤ n from Finset.mem_range.mp hi)]
  ring

theorem carryBound (q f : Path) (n : ℕ) :
    |carry q f n| ≤ carry (fun j => |q j|) (fun j => |f j|) n := by
  induction n with
  | zero => simp [carry]
  | succ n ih =>
    rw [carrySucc, carrySucc]
    apply le_trans (abs_add_le _ _)
    rw [abs_mul]
    exact add_le_add_left_or_right (mul_le_mul_of_nonneg_left ih (abs_nonneg _)) _
  where
    add_le_add_left_or_right {a b : ℝ} (h : a ≤ b) (c : ℝ) : a+c ≤ b+c := by linarith

-- The two trajectories can have different clipping factors and gradients.
def clip (s x : Path) : Path := fun i => s i * x i
def moment (b : ℝ) (m g : Path) : Prop :=
  ∀ i, m (i+1) = b * m i + (1-b) * g i
def squared (c : ℝ) (v g : Path) : Prop :=
  ∀ i, v (i+1) = c * v i + (1-c) * (g i)^2
def decay (lr : Path) (d : ℝ) : Path := fun i => 1 - lr i * d
def alpha (lr : Path) (b c ε : ℝ) (t₀ : ℕ) (v : Path) : Path := fun i =>
  lr i / ((1-b^(t₀+i+1)) * (Real.sqrt (v (i+1)/(1-c^(t₀+i+1))) + ε))
def moves (q a w m : Path) : Prop :=
  ∀ i, w (i+1) = q i * w i - a i * m (i+1)
def adam (lr : Path) (b c ε d : ℝ) (t₀ : ℕ) (s x m v w : Path) : Prop :=
  moment b m (clip s x) ∧ squared c v (clip s x) ∧
    moves (decay lr d) (alpha lr b c ε t₀ v) w m

theorem clipSplit (s x r y : Path) (i : ℕ) :
    clip s x i - clip r y i = r i * (x i-y i) + (s i-r i)*x i := by
  unfold clip
  ring

def inherited (b h : ℝ) : Path := fun i => b^i * h
def feedback (b : ℝ) (u v : Path) : Path :=
  carry (fun _ => b) (fun i => (1-b) * (u i - v i))

theorem splitFirst (b : ℝ) (m r g u : Path)
    (hm : moment b m g) (hr : moment b r u) (n : ℕ) :
    m n - r n = inherited b (m 0-r 0) n + feedback b g u n := by
  unfold feedback inherited
  induction n with
  | zero => simp [carry]
  | succ n ih =>
    rw [hm, hr, pow_succ, carrySucc]
    linear_combination b * ih

theorem splitSecond (c : ℝ) (v z g u : Path)
    (hv : squared c v g) (hz : squared c z u) (h0 : v 0 = z 0) (n : ℕ) :
    v n-z n = feedback c (fun i => (g i)^2) (fun i => (u i)^2) n := by
  have k := splitFirst c v z (fun i => (g i)^2) (fun i => (u i)^2) hv hz n
  simpa [inherited, h0] using k

-- Position-only denominator as reference. m is the transplanted first moment.
def direct (q a : Path) (b h : ℝ) : Path :=
  carry q (fun i => -a i * inherited b h (i+1))
def induced (q a : Path) (b : ℝ) (g u : Path) : Path :=
  carry q (fun i => -a i * feedback b g u (i+1))
def denominator (q a' a m : Path) : Path :=
  carry q (fun i => -(a' i-a i)*m (i+1))

theorem telescope (q a' a x y m r g u : Path) (b : ℝ)
    (h0 : x 0 = y 0) (hm : moment b m g) (hr : moment b r u)
    (hx : moves q a' x m) (hy : moves q a y r) (n : ℕ) :
    x n-y n = direct q a b (m 0-r 0) n + induced q a b g u n +
      denominator q a' a m n := by
  unfold direct induced denominator
  induction n with
  | zero => simp [carry, h0]
  | succ n ih =>
    rw [hx, hy, carrySucc, carrySucc, carrySucc]
    have h := splitFirst b m r g u hm hr (n+1)
    linear_combination q n * ih - a n * h

theorem adamTelescope (lr : Path) (b c ε d : ℝ) (t₀ : ℕ)
    (s x m v w t y r z p : Path)
    (hw : adam lr b c ε d t₀ s x m v w) (hp : adam lr b c ε d t₀ t y r z p)
    (h0 : w 0 = p 0) (n : ℕ) :
    let q := decay lr d
    let a := alpha lr b c ε t₀ z
    let a' := alpha lr b c ε t₀ v
    w n-p n = direct q a b (m 0-r 0) n + induced q a b (clip s x) (clip t y) n +
      denominator q a' a m n :=
  telescope _ _ _ _ _ _ _ _ _ _ h0 hw.1 hp.1 hw.2.2 hp.2.2 n

theorem matchedNext (lr : Path) (b c ε d : ℝ) (t₀ : ℕ)
    (s x m v w t y r z p : Path)
    (hw : adam lr b c ε d t₀ s x m v w) (hp : adam lr b c ε d t₀ t y r z p)
    (h0 : w 0 = p 0) (hv : v 0 = z 0) (hg : clip s x 0 = clip t y 0) :
    w 1-p 1 = -(alpha lr b c ε t₀ z 0)*b*(m 0-r 0) := by
  have he : v 1 = z 1 := by rw [hw.2.1 0, hp.2.1 0, hv, hg]
  have ha : alpha lr b c ε t₀ v 0 = alpha lr b c ε t₀ z 0 := by
    unfold alpha
    rw [he]
  rw [hw.2.2 0, hp.2.2 0, h0, ha, hw.1 0, hp.1 0, hg]
  ring

-- Either denominator can be the reference, with a compensating interaction.
theorem changeReference (a' a m r : ℝ) :
    -a*(m-r) - (a'-a)*m = -a'*(m-r) - (a'-a)*r := by ring

theorem clamped (q a x y m r g u : Path) (b : ℝ)
    (h0 : x 0 = y 0) (hm : moment b m g) (hr : moment b r u)
    (hx : moves q a x m) (hy : moves q a y r) (n : ℕ) :
    x n-y n = direct q a b (m 0-r 0) n + induced q a b g u n := by
  rw [telescope _ _ _ _ _ _ _ _ _ _ h0 hm hr hx hy n]
  simp [denominator, carry]

theorem passive (q a x y m r g : Path) (b : ℝ)
    (h0 : x 0 = y 0) (hm : moment b m g) (hr : moment b r g)
    (hx : moves q a x m) (hy : moves q a y r) (n : ℕ) :
    x n-y n = direct q a b (m 0-r 0) n := by
  rw [clamped _ _ _ _ _ _ _ _ _ h0 hm hr hx hy n]
  simp [induced, feedback, carry]

-- Relative to a live clamp, the direct term cancels but the gradients may differ.
theorem liveDifference (q a' a x z m k g h : Path) (b : ℝ)
    (h0 : x 0 = z 0) (h1 : m 0 = k 0) (hm : moment b m g) (hk : moment b k h)
    (hx : moves q a' x m) (hz : moves q a z k) (n : ℕ) :
    x n-z n = induced q a b g h n + denominator q a' a m n := by
  rw [telescope _ _ _ _ _ _ _ _ _ _ h0 hm hk hx hz n]
  simp [h1, direct, inherited, carry]

-- Quantify any residual on recorded paths, using observed second moments.
-- em and ew are differences of local first-moment and parameter defects.
def residual (q a : Path) (b : ℝ) (em ew : Path) : Path :=
  carry q (fun i => ew i - a i * carry (fun _ => b) em (i+1))

theorem rounded (q a' a x y m r g u em ew : Path) (b : ℝ)
    (h0 : x 0 = y 0)
    (hm : ∀ i, m (i+1)-r (i+1) = b*(m i-r i) + (1-b)*(g i-u i) + em i)
    (hx : ∀ i, x (i+1)-y (i+1) = q i*(x i-y i) -
      a' i*m (i+1) + a i*r (i+1) + ew i) (n : ℕ) :
    m n-r n = inherited b (m 0-r 0) n + feedback b g u n + carry (fun _ => b) em n ∧
    x n-y n = direct q a b (m 0-r 0) n + induced q a b g u n +
      denominator q a' a m n + residual q a b em ew n := by
  unfold direct induced denominator residual feedback inherited
  induction n with
  | zero => simp [carry, h0]
  | succ n ih =>
    have hh : m (n+1)-r (n+1) = b^(n+1)*(m 0-r 0) +
        carry (fun _ => b) (fun i => (1-b)*(g i-u i)) (n+1) +
        carry (fun _ => b) em (n+1) := by
      rw [hm, carrySucc, carrySucc, pow_succ]
      linear_combination b * ih.1
    refine ⟨hh, ?_⟩
    rw [hx, carrySucc q, carrySucc q, carrySucc q, carrySucc q]
    linear_combination q n * ih.2 - a n * hh

theorem residualBound (q a : Path) (b : ℝ) (em ew : Path) (n : ℕ) :
    |residual q a b em ew n| ≤
      carry (fun i => |q i|) (fun i => |ew i - a i * carry (fun _ => b) em (i+1)|) n :=
  carryBound _ _ _

-- Endpoint costs can be nonlinear. Along each of six insertion orders the
-- three marginal contributions telescope. The following averages those orders.
def credit (v0 vi vj vk vij vik vjk vijk : ℝ) : ℝ :=
  (2*(v0-vi) + (vj-vij) + (vk-vik) + 2*(vjk-vijk))/6

theorem efficiency (p t g d tg td gd full : ℝ) :
    credit p t g d tg td gd full + credit p g t d tg gd td full +
      credit p d t g td gd tg full = p-full := by
  unfold credit
  ring

theorem threeContrasts (p t z x : ℝ) :
    (p-t) + (t-z) + (z-x) = p-x := by ring
end
end Transport
#print axioms Transport.carryZero
#print axioms Transport.carrySucc
#print axioms Transport.carryBound
#print axioms Transport.clipSplit
#print axioms Transport.splitFirst
#print axioms Transport.splitSecond
#print axioms Transport.telescope
#print axioms Transport.adamTelescope
#print axioms Transport.matchedNext
#print axioms Transport.changeReference
#print axioms Transport.clamped
#print axioms Transport.passive
#print axioms Transport.liveDifference
#print axioms Transport.rounded
#print axioms Transport.residualBound
#print axioms Transport.efficiency
#print axioms Transport.threeContrasts
