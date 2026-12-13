import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity
namespace MetricEdit
noncomputable section
-- Scalar reduction in arbitrary dimension.
def ratio (d energy norm trace : ℝ) : ℝ := d*energy/(norm*trace)

theorem factors (d m n l f t u : ℝ) (hd : 0 < d) (hn : 0 < n) (hl : 0 < l)
    (hf : 0 < f) (ht : 0 < t) (hu : 0 < u) :
    ratio d m n u / ratio d f 1 t =
      ((m/l)/f) * (l/n) * (t/u) := by
  unfold ratio
  field_simp

theorem rescale_metric (d m n u k : ℝ) (hk : 0 < k) :
    ratio d (k^2*m) (k*n) (k*u) = ratio d m n u := by
  unfold ratio
  rw [show d*(k^2*m) = k^2*(d*m) by ring,
      show k*n*(k*u) = k^2*(n*u) by ring]
  exact mul_div_mul_left _ _ (pow_ne_zero 2 hk.ne')

-- Two-dimensional coordinates. Fields represent a symmetric form.
structure Form where
  xx : ℝ
  xy : ℝ
  yy : ℝ

abbrev V := ℝ × ℝ
def dot (x y : V) := x.1*y.1+x.2*y.2
def act (m : Form) (x : V) : V :=
  (m.xx*x.1+m.xy*x.2,m.xy*x.1+m.yy*x.2)
def Q (m : Form) (x : V) := dot x (act m x)
def refTrace (g m : Form) := g.xx*m.xx + 2*g.xy*m.xy + g.yy*m.yy
def R (g m : Form) (w : V) := ratio 2 (Q g (act m w)) (Q m w) (refTrace g m)
def spd (m : Form) := ∀ x : V, x ≠ (0,0) → 0 < Q m x

structure Chart where
  a : ℝ
  b : ℝ
  c : ℝ
  d : ℝ
def raw (A : Chart) (x : V) : V := (A.a*x.1+A.b*x.2,A.c*x.1+A.d*x.2)
def dual (A : Chart) (w : V) : V := (A.a*w.1+A.c*w.2,A.b*w.1+A.d*w.2)
def covariance (A : Chart) : Form :=
  ⟨A.a^2+A.b^2,A.a*A.c+A.b*A.d,A.c^2+A.d^2⟩
def pull (A : Chart) (g : Form) : Form :=
  ⟨Q g (A.a,A.c),dot (A.a,A.c) (act g (A.b,A.d)),Q g (A.b,A.d)⟩

theorem same_displacement (A : Chart) (g : Form) (x w : V) :
    Q (pull A g) x = Q g (raw A x) ∧ dot (dual A w) x = dot w (raw A x) := by
  unfold Q pull dot raw dual act
  constructor <;> dsimp [Q,dot,act] <;> ring

theorem new_displacement (A : Chart) (w : V) :
    raw A (dual A w) = act (covariance A) w ∧
    dot (dual A w) (dual A w) = Q (covariance A) w := by
  constructor
  · apply Prod.ext <;> dsimp [raw,dual,act,covariance] <;> ring
  · dsimp [dot,dual,Q,act,covariance]
    ring

def I : Form := ⟨1,0,1⟩

theorem chart_ratio (A : Chart) (g : Form) (w : V) :
    R (pull A g) I (dual A w) = R g (covariance A) w := by
  have hi (x : V) : act I x = x := by simp [I,act]
  have he : refTrace (pull A g) I = refTrace g (covariance A) := by
    dsimp [refTrace,pull,I,Q,dot,act,covariance]
    ring
  unfold R
  rw [hi,(same_displacement A g (dual A w) w).1,(new_displacement A w).1,he]
  have hw : Q I (dual A w) = Q (covariance A) w := by
    unfold Q
    rw [hi]
    exact (new_displacement A w).2
  rw [hw]

def G : Form := ⟨1,1,2⟩
def C : Form := ⟨2/5,0,8/5⟩
def w₁ : V := (3,2)
def w₂ : V := (0,1)

theorem positive : spd G ∧ spd C ∧ spd I := by
  have key (x y : ℝ) (h : (x,y) ≠ ((0,0):V)) : 0 < x^2+y^2 := by
    by_contra! he
    exact h (Prod.ext (show x = 0 by nlinarith [sq_nonneg y])
      (show y = 0 by nlinarith [sq_nonneg x]))
  refine ⟨?_,?_,?_⟩ <;> rintro ⟨x,y⟩ h <;> dsimp [Q,G,C,I,dot,act] <;>
    nlinarith [key x y h,sq_nonneg x,sq_nonneg y,sq_nonneg (2*x+3*y)]

theorem reversal :
    C.xx + C.yy = 2 ∧ R G I w₁ = 58/39 ∧ R G I w₂ = 4/3 ∧
    R G C w₁ = 74/45 ∧ R G C w₂ = 16/9 ∧
    R G I w₁ > R G I w₂ ∧ R G C w₁ < R G C w₂ := by
  norm_num [R,ratio,refTrace,Q,dot,act,I,G,C,w₁,w₂]
theorem rescale_probe (g m : Form) (w : V) (k : ℝ) (hk : k ≠ 0) :
    R g m (k*w.1,k*w.2) = R g m w := by
  have hq : Q g (act m (k*w.1,k*w.2)) = k^2*Q g (act m w) := by
    dsimp [Q,dot,act]
    ring
  have hw : Q m (k*w.1,k*w.2) = k^2*Q m w := by
    dsimp [Q,dot,act]
    ring
  unfold R ratio
  rw [hq,hw,← mul_assoc,mul_comm (2:ℝ) (k^2),mul_assoc,mul_assoc]
  exact mul_div_mul_left _ _ (pow_ne_zero 2 hk)

def path (t : ℝ) : Form := ⟨1-3*t/5,0,1+3*t/5⟩

theorem crossover (t : ℝ) (hl : 0 ≤ t) (hh : t ≤ 1) :
    let Δ := R G (path t) w₁ - R G (path t) w₂
    (0 < Δ ↔ t < 1/3) ∧ (Δ = 0 ↔ t = 1/3) ∧ (Δ < 0 ↔ 1/3 < t) := by
  let x := 1-3*t/5
  let y := 1+3*t/5
  have hx : 0 < x := by unfold x;linarith
  have hy : 0 < y := by unfold y;linarith
  have d : 0 < (9*x+4*y)*(x+2*y) := by positivity
  have eq : R G (path t) w₁ - R G (path t) w₂ =
      (6*x/((9*x+4*y)*(x+2*y)))*(1-3*t) := by
    have he : path t = (⟨x,0,y⟩ : Form) := rfl
    rw [he,show 1-3*t = 3*x-2*y by unfold x y;ring]
    simp [G,w₁,w₂,R,ratio,Q,dot,act,refTrace]
    field_simp
    ring
  have hk : 0 < 6*x/((9*x+4*y)*(x+2*y)) := by positivity
  dsimp only
  rw [eq,mul_pos_iff_of_pos_left hk,mul_eq_zero,or_iff_right hk.ne',
      ← neg_pos,← mul_neg,mul_pos_iff_of_pos_left hk]
  refine ⟨?_,?_,?_⟩ <;> constructor <;> intro h <;> linarith
end
end MetricEdit
#print axioms MetricEdit.factors
#print axioms MetricEdit.rescale_metric
#print axioms MetricEdit.same_displacement
#print axioms MetricEdit.new_displacement
#print axioms MetricEdit.chart_ratio
#print axioms MetricEdit.positive
#print axioms MetricEdit.reversal
#print axioms MetricEdit.rescale_probe
#print axioms MetricEdit.crossover
