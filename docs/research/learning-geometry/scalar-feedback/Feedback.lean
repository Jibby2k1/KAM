import Mathlib.Data.Real.Sqrt
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

namespace Feedback
noncomputable section
variable {I X : Type} [Fintype I]

structure Cell (A : Type) (Y : Type) where
  w : A
  m : A
  v : A
  body : Y

structure Params where
  b : ℝ
  q : ℝ
  u : ℝ
  t : ℝ
  d : ℝ
  a : ℝ
  eps : ℝ
  pos : 0 < eps

def proj (c w : I → ℝ) := ∑ i, c i * w i

def aligned (c : I → ℝ) (z : Cell (I → ℝ) X) (s : Cell ℝ X) : Prop :=
  z.body = s.body ∧ proj c z.w = s.w ∧
  (∀ i, z.m i = c i * s.m) ∧ (∀ i, z.v i = c i ^ 2 * s.v)

def first (p : Params) (m g : ℝ) := p.b*m + (1-p.b)*g
def second (p : Params) (v g : ℝ) := p.q*v + (1-p.q)*g^2

def wide (p : Params) (f : X → ℝ → ℝ × X) (c : I → ℝ) (z : Cell (I → ℝ) X) :=
  let h := f z.body (proj c z.w)
  let m := fun i => first p (z.m i) (c i * h.1)
  let v := fun i => second p (z.v i) (c i * h.1)
  Cell.mk (fun i => p.d*z.w i - p.a * (p.u*m i / (Real.sqrt (p.t*v i) + p.eps))) m v h.2

def narrow (p : Params) (f : X → ℝ → ℝ × X) (c : I → ℝ) (s : Cell ℝ X) :=
  let h := f s.body s.w
  let m := first p s.m h.1
  let v := second p s.v h.1
  Cell.mk (p.d*s.w - p.a * ∑ i, c i * (p.u*m / (Real.sqrt (p.t*v) + p.eps / c i))) m v h.2

theorem scaleFirst (p : Params) (m g c : ℝ) :
    first p (c*m) (c*g) = c * first p m g := by unfold first; ring

theorem scaleSecond (p : Params) (v g c : ℝ) :
    second p (c^2*v) (c*g) = c^2 * second p v g := by unfold second; ring

theorem normalized (p : Params) (m v c : ℝ) (hc : 0 < c) :
    p.u*(c*m) / (Real.sqrt (p.t*(c^2*v)) + p.eps) =
      p.u*m / (Real.sqrt (p.t*v) + p.eps/c) := by
  rw [show p.t*(c^2*v) = c^2*(p.t*v) by ring,
    Real.sqrt_mul (sq_nonneg c), Real.sqrt_sq hc.le]
  have h := add_pos_of_nonneg_of_pos (mul_nonneg hc.le (Real.sqrt_nonneg (p.t*v))) p.pos
  have k := add_pos_of_nonneg_of_pos (Real.sqrt_nonneg (p.t*v)) (div_pos p.pos hc)
  field_simp

theorem oneStep (p : Params) (f : X → ℝ → ℝ × X) (c : I → ℝ)
    (hc : ∀ i, 0 < c i) (z : Cell (I → ℝ) X) (s : Cell ℝ X) (h : aligned c z s) :
    aligned c (wide p f c z) (narrow p f c s) := by
  obtain ⟨hb,hw,hm,hv⟩ := h
  unfold aligned wide narrow
  simp only [hb, hw, hm, hv, scaleFirst, scaleSecond]
  refine ⟨trivial, ?_, fun _ => trivial, fun _ => trivial⟩
  rw [← hw]
  unfold proj
  rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro i _
  dsimp only
  rw [normalized p _ _ _ (hc i)]
  ring

def trajectory (step : ℕ → X → X) (x : X) : ℕ → X
  | 0 => x
  | n+1 => step n (trajectory step x n)

theorem allSteps (p : ℕ → Params) (f : ℕ → X → ℝ → ℝ × X)
    (c : I → ℝ) (hc : ∀ i, 0 < c i) (z : Cell (I → ℝ) X) (s : Cell ℝ X)
    (h : aligned c z s) (n : ℕ) :
    aligned c (trajectory (fun t => wide (p t) (f t) c) z n)
      (trajectory (fun t => narrow (p t) (f t) c) s n) := by
  induction n with
  | zero => exact h
  | succ n ih => exact oneStep (p n) (f n) c hc _ _ ih

theorem zeroStart (c : I → ℝ) (x : X) :
    aligned c ⟨fun _ => 0, fun _ => 0, fun _ => 0, x⟩ ⟨0, 0, 0, x⟩ := by
  simp [aligned, proj]

end
end Feedback
#print axioms Feedback.scaleFirst
#print axioms Feedback.scaleSecond
#print axioms Feedback.normalized
#print axioms Feedback.oneStep
#print axioms Feedback.allSteps
#print axioms Feedback.zeroStart
