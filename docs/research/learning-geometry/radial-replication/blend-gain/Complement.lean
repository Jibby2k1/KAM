import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.Calculus.Deriv.Inverse
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.FieldSimp
open Real Filter Set
namespace Complement
noncomputable section

def H (x : ℝ) := log (1 + exp x)
def R (x : ℝ) := exp x / (1 + exp x)
def KL (p q : ℝ) := p * log (p / q) + (1-p) * log ((1-p)/(1-q))
def gain (x d : ℝ) := H (x+d) - H x
def motion (x d : ℝ) := gain x d - R x*d

theorem interior (x : ℝ) : 0 < R x ∧ R x < 1 := by
  unfold R
  exact ⟨by positivity, (div_lt_one (by positivity : 0 < 1 + exp x)).mpr (by linarith)⟩

theorem logR (x : ℝ) : log (R x) = x - H x := by
  unfold R H
  rw [log_div (exp_pos x).ne' (by positivity), log_exp]

theorem logRest (x : ℝ) : log (1-R x) = -H x := by
  have h : 1 - R x = 1/(1+exp x) := by
    unfold R
    field_simp
    ring
  rw [h, log_div one_ne_zero (by positivity), log_one, zero_sub]
  rfl

theorem exact_KL (x d : ℝ) : motion x d = KL (R x) (R (x+d)) := by
  obtain ⟨p,u⟩ := interior x
  obtain ⟨q,v⟩ := interior (x+d)
  unfold motion gain KL
  rw [log_div p.ne' q.ne', log_div (sub_pos.mpr u).ne' (sub_pos.mpr v).ne',
    logR, logR, logRest, logRest]
  ring

theorem blend (o a c : ℝ) :
    log ((exp a + exp c)/2) - log ((exp o + exp c)/2) =
      R (o-c) * (a-o) + KL (R (o-c)) (R (a-c)) := by
  have h (x : ℝ) : log ((exp x + exp c)/2) = c + H (x-c) - log 2 := by
    rw [log_div (by positivity) (by norm_num : (2:ℝ) ≠ 0)]
    have h₁ : exp x + exp c = exp c * (1 + exp (x-c)) := by
      rw [exp_sub]
      field_simp
      ring
    rw [h₁, log_mul (exp_pos c).ne' (by positivity), log_exp]
    rfl
  have e := exact_KL (o-c) (a-o)
  unfold motion gain at e
  rw [show o-c+(a-o) = a-c by ring] at e
  rw [h, h, ← e]
  ring

theorem strict_motion (x d : ℝ) (hd : d ≠ 0) : 0 < motion x d := by
  obtain ⟨p,u⟩ := interior x
  obtain ⟨q,v⟩ := interior (x+d)
  have ne : R (x+d)/R x ≠ 1 := by
    intro h
    have t := (div_eq_one_iff_eq p.ne').mp h
    have a := logR (x+d)
    have b := logRest (x+d)
    rw [t, logR] at a
    rw [t, logRest] at b
    apply hd
    linarith
  have a := mul_lt_mul_of_pos_left (log_lt_sub_one_of_pos (div_pos q p) ne) p
  have pu := sub_pos.mpr u
  have qv := sub_pos.mpr v
  have b := mul_le_mul_of_nonneg_left (log_le_sub_one_of_pos (div_pos qv pu)) pu.le
  rw [mul_sub, mul_div_cancel₀ _ p.ne'] at a
  rw [mul_sub, mul_div_cancel₀ _ pu.ne'] at b
  rw [exact_KL, KL, log_div p.ne' q.ne', log_div pu.ne' qv.ne']
  rw [log_div q.ne' p.ne'] at a
  rw [log_div qv.ne' pu.ne'] at b
  linarith

theorem lower_and_equality (x d : ℝ) :
    0 ≤ motion x d ∧ (motion x d = 0 ↔ d = 0) := by
  by_cases h : d = 0
  · simp [h, motion, gain]
  · have pos := strict_motion x d h
    exact ⟨pos.le, iff_of_false pos.ne' h⟩

theorem dH (x : ℝ) : HasDerivAt H (R x) x := by
  have h : 0 < 1 + exp x := by positivity
  have g : HasStrictDerivAt log (exp (log (1+exp x)))⁻¹ (1+exp x) :=
    (hasStrictDerivAt_exp _).of_local_left_inverse (continuousAt_log h.ne')
      (exp_pos _).ne' (Eventually.mono (lt_mem_nhds h) @exp_log)
  rw [exp_log h] at g
  have a := g.hasDerivAt.comp x ((hasDerivAt_exp x).const_add 1)
  rw [mul_comm, ← div_eq_mul_inv] at a
  exact a

theorem dR (x : ℝ) : HasDerivAt R (R x * (1-R x)) x := by
  have h : (fun y => exp (y-H y)) = R := by
    funext y
    rw [← logR, exp_log (interior y).1]
  have a := (hasDerivAt_exp (x-H x)).comp x ((hasDerivAt_id' x).sub (dH x))
  change HasDerivAt (fun y => exp (y-H y)) (exp (x-H x) * (1-R x)) x at a
  rw [h, ← logR, exp_log (interior x).1] at a
  exact a

theorem compare {f g u v : ℝ → ℝ} (hf : ∀ t, HasDerivAt f (u t) t)
    (hg : ∀ t, HasDerivAt g (v t) t)
    {s t : ℝ} (hst : s ≤ t) (hs : f s ≤ g s)
    (h : ∀ z, s ≤ z → u z ≤ v z) : f t ≤ g t :=
  image_le_of_deriv_right_le_deriv_boundary
    (f' := u) (B' := v) (b := t) (fun x _ => (hf x).continuousAt.continuousWithinAt)
    (fun x _ => (hf x).hasDerivWithinAt) hs
    (fun x _ => (hg x).continuousAt.continuousWithinAt)
    (fun x _ => (hg x).hasDerivWithinAt)
    (fun x hx => h x hx.1) (right_mem_Icc.mpr hst)

def F (x d t : ℝ) := H (x+t*d) - H x - R x*(t*d)
def G (d t : ℝ) := t*t*(d*d/8)
def U (x d t : ℝ) := (R (x+t*d)-R x)*d
def V (d t : ℝ) := t*(d*d/4)

theorem dF (x d t : ℝ) : HasDerivAt (F x d) (U x d t) t := by
  have h := (hasDerivAt_id' t).mul_const d
  have a := (((dH (x+t*d)).comp t (h.const_add x)).sub_const (H x)).sub (h.const_mul (R x))
  unfold U
  rw [sub_mul, ← one_mul d]
  simpa only [one_mul] using a

theorem dG (d t : ℝ) : HasDerivAt (G d) (V d t) t := by
  have h := hasDerivAt_id' t
  have a := (h.mul h).mul_const (d*d/8)
  rw [show (1*t+t*1)*(d*d/8) = V d t by unfold V; ring] at a
  exact a

theorem dU (x d t : ℝ) :
    HasDerivAt (U x d) (R (x+t*d)*(1-R (x+t*d))*d*d) t := by
  have h := ((hasDerivAt_id' t).mul_const d).const_add x
  have a := (((dR (x+t*d)).comp t h).sub_const (R x)).mul_const d
  simpa only [one_mul] using a

theorem dV (d t : ℝ) : HasDerivAt (V d) (d*d/4) t := by
  simpa only [one_mul] using (hasDerivAt_id' t).mul_const (d*d/4)

theorem speed_bound (x d t : ℝ) (h : 0 ≤ t) : U x d t ≤ V d t := by
  refine compare (dU x d) (dV d) h (by simp [U,V]) ?_
  intro z _
  linarith [sq_nonneg ((R (x+z*d)-1/2)*d)]

theorem path_bound (x d t : ℝ) (h : 0 ≤ t) : F x d t ≤ G d t :=
  compare (dF x d) (dG d) h (by simp [F,G]) (speed_bound x d)

theorem upper (x d : ℝ) : motion x d ≤ d^2/8 := by
  simpa [F,G,motion,gain,pow_two] using path_bound x d 1 zero_le_one

theorem derivatives_agree {f g u v : ℝ → ℝ} (hf : ∀ t, HasDerivAt f (u t) t)
    (hg : ∀ t, HasDerivAt g (v t) t) (h : ∀ t ∈ Ioo (0:ℝ) 1, f t = g t) :
    ∀ t ∈ Ioo (0:ℝ) 1, u t = v t := by
  intro t ht
  have a : f =ᶠ[nhds t] g := Eventually.mono (Ioo_mem_nhds ht.1 ht.2) h
  exact (hf t).unique ((hg t).congr_of_eventuallyEq a)

theorem upper_equality (x d : ℝ) : motion x d = d^2/8 ↔ d = 0 := by
  constructor
  · intro he
    have hend : F x d 1 = G d 1 := by simpa [motion,gain,F,G,pow_two] using he
    have contact : ∀ t ∈ Ioo (0:ℝ) 1, F x d t = G d t := by
      intro t ht
      refine le_antisymm (path_bound x d t ht.1.le) ?_
      have h := compare (fun z => (dF x d z).sub_const (F x d t))
        (fun z => (dG d z).sub_const (G d t)) ht.2.le (by simp)
        (fun z hz => speed_bound x d z (ht.1.le.trans hz))
      linarith
    have slopes := derivatives_agree (dF x d) (dG d) contact
    have curvatures := derivatives_agree (dU x d) (dV d) slopes
    by_contra hd
    have zero (t : ℝ) (ht : t ∈ Ioo (0:ℝ) 1) : x+t*d = 0 := by
      have e := curvatures t ht
      have k : ((R (x+t*d)-1/2)*d)^2 = 0 := by linarith
      have a := (mul_eq_zero.mp (sq_eq_zero_iff.mp k)).resolve_right hd
      have b := logR (x+t*d)
      have c := logRest (x+t*d)
      rw [show 1-R (x+t*d) = R (x+t*d) by linarith] at c
      linarith
    exact hd (by linarith [zero (1/3) (by constructor <;> norm_num),
                            zero (2/3) (by constructor <;> norm_num)])
  · intro hd
    simp [hd,motion,gain]

theorem certificate (x d : ℝ) :
    gain x d = R x*d + KL (R x) (R (x+d)) ∧
    0 ≤ KL (R x) (R (x+d)) ∧ KL (R x) (R (x+d)) ≤ d^2/8 ∧
    (KL (R x) (R (x+d)) = 0 ↔ d = 0) ∧
    (KL (R x) (R (x+d)) = d^2/8 ↔ d = 0) := by
  rw [← exact_KL]
  exact ⟨by unfold motion; ring, (lower_and_equality x d).1, upper x d,
    (lower_and_equality x d).2, upper_equality x d⟩

end
end Complement
#print axioms Complement.interior
#print axioms Complement.logR
#print axioms Complement.logRest
#print axioms Complement.exact_KL
#print axioms Complement.blend
#print axioms Complement.strict_motion
#print axioms Complement.lower_and_equality
#print axioms Complement.dH
#print axioms Complement.dR
#print axioms Complement.compare
#print axioms Complement.dF
#print axioms Complement.dG
#print axioms Complement.dU
#print axioms Complement.dV
#print axioms Complement.speed_bound
#print axioms Complement.path_bound
#print axioms Complement.upper
#print axioms Complement.derivatives_agree
#print axioms Complement.upper_equality
#print axioms Complement.certificate
