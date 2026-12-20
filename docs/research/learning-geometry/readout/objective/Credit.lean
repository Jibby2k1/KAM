import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

noncomputable section
namespace Credit

variable {X Y : Type}

def Matches (A B L : X → Y → ℝ) : Prop :=
  (∀ x x' y, L x y - L x' y = A x y - A x' y) ∧
  (∀ x y y', L x y - L x y' = B x y - B x y')

def rect (A : X → Y → ℝ) (x x' : X) (y y' : Y) : ℝ :=
  A x y - A x' y - A x y' + A x' y'

theorem rectangle {A B L : X → Y → ℝ} (h : Matches A B L) (x x' : X) (y y' : Y) :
    rect A x x' y y' = rect B x x' y y' := by
  unfold rect
  linarith [h.1 x x' y, h.1 x x' y', h.2 x y y', h.2 x' y y']

theorem exists_iff (A B : X → Y → ℝ) (x₀ : X) (y₀ : Y) :
    (∃ L, Matches A B L) ↔ ∀ x y, rect A x x₀ y y₀ = rect B x x₀ y y₀ := by
  constructor
  · rintro ⟨L,h⟩ x y
    exact rectangle h x x₀ y y₀
  · intro h
    unfold rect at h
    refine ⟨fun x y => A x y - A x₀ y + B x₀ y, ?_, ?_⟩
    · intro x x' y
      ring
    · intro x y y'
      linarith [h x y, h x y']

theorem unique_shift {A B F G : X → Y → ℝ} (h : Matches A B F) (k : Matches A B G)
    (x x' : X) (y y' : Y) : F x y - G x y = F x' y' - G x' y' := by
  linarith [h.1 x x' y, k.1 x x' y, h.2 x' y y', k.2 x' y y']

def sameSlope (f g : ℝ → ℝ) : Prop :=
  Differentiable ℝ f ∧ Differentiable ℝ g ∧ ∀ x, deriv f x = deriv g x

theorem change {f g : ℝ → ℝ} (h : sameSlope f g) (x y : ℝ) :
    f x - f y = g x - g y := by
  have hd : ∀ z, deriv (f - g) z = 0 := by
    intro z
    rw [deriv_sub (h.1 z) (h.2.1 z), h.2.2 z, sub_self]
  have eq := is_const_of_deriv_eq_zero (h.1.sub h.2.1) hd x y
  simp only [Pi.sub_apply] at eq
  linarith

def gradientMatch (A B L : ℝ → ℝ → ℝ) : Prop :=
  (∀ y, sameSlope (fun x => L x y) (fun x => A x y)) ∧
  (∀ x, sameSlope (L x) (B x))

theorem gradient_implies_matches {A B L : ℝ → ℝ → ℝ} (h : gradientMatch A B L) :
    Matches A B L :=
  ⟨fun x x' y => change (h.1 y) x x', fun x y y' => change (h.2 x) y y'⟩

def p (x y : ℝ) := 1 / (1 + Real.exp (-(x*y)))
def ordinary (x y : ℝ) := -Real.log (p x y)
def mixed (a c x y : ℝ) := -Real.log ((1-a)*p x y+c)

theorem prob_pos (x y : ℝ) : 0 < p x y :=
  div_pos zero_lt_one (add_pos zero_lt_one (Real.exp_pos _))

theorem prob_rises : p 0 0 < p 1 1 := by
  unfold p
  apply one_div_lt_one_div_of_lt (add_pos zero_lt_one (Real.exp_pos _))
  have h : Real.exp (-(1*1:ℝ)) < Real.exp (-(0*0:ℝ)) := Real.exp_lt_exp.mpr (by norm_num)
  linarith only [h]

theorem gap_rises {a c : ℝ} (ha : a < 1) (hc : 0 < c) :
    mixed a c 0 0 - ordinary 0 0 < mixed a c 1 1 - ordinary 1 1 := by
  have pos (x y : ℝ) := add_pos (mul_pos (sub_pos.mpr ha) (prob_pos x y)) hc
  have gap (x y : ℝ) : mixed a c x y - ordinary x y =
      Real.log (p x y / ((1-a)*p x y+c)) := by
    rw [Real.log_div (prob_pos x y).ne' (pos x y).ne', mixed, ordinary]
    ring
  rw [gap, gap]
  apply Real.log_lt_log (div_pos (prob_pos _ _) (pos _ _))
  rw [div_lt_div_iff₀ (pos 0 0) (pos 1 1)]
  linarith only [mul_lt_mul_of_pos_right prob_rises hc]

theorem nonzero_loop {a c : ℝ} (ha : a < 1) (hc : 0 < c) :
    rect ordinary 1 0 1 0 < rect (mixed a c) 1 0 1 0 := by
  have g := gap_rises ha hc
  unfold rect
  unfold mixed ordinary p at *
  simp only [zero_mul, mul_zero] at *
  linarith

theorem no_scalar {a c : ℝ} (ha : a < 1) (hc : 0 < c) (L : ℝ → ℝ → ℝ) :
    ¬ gradientMatch (mixed a c) ordinary L ∧ ¬ gradientMatch ordinary (mixed a c) L := by
  have d := nonzero_loop ha hc
  exact ⟨fun h => d.ne (rectangle (gradient_implies_matches h) 1 0 1 0).symm,
    fun h => d.ne (rectangle (gradient_implies_matches h) 1 0 1 0)⟩

theorem miss {a : ℝ} (ha : a < 1) (x y : ℝ) :
    mixed a 0 x y = ordinary x y - Real.log (1-a) := by
  rw [mixed, add_zero, Real.log_mul (sub_pos.mpr ha).ne' (prob_pos x y).ne', ordinary]
  ring

theorem miss_matches {a : ℝ} (ha : a < 1) : Matches (mixed a 0) ordinary ordinary := by
  constructor
  · intro x x' y
    rw [miss ha, miss ha]
    ring
  · intro x y y'
    rfl

end Credit
#print axioms Credit.rectangle
#print axioms Credit.exists_iff
#print axioms Credit.unique_shift
#print axioms Credit.change
#print axioms Credit.gradient_implies_matches
#print axioms Credit.prob_pos
#print axioms Credit.prob_rises
#print axioms Credit.gap_rises
#print axioms Credit.nonzero_loop
#print axioms Credit.no_scalar
#print axioms Credit.miss
#print axioms Credit.miss_matches
