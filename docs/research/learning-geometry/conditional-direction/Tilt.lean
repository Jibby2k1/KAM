import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.Calculus.Deriv.Inverse
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace Tilt
noncomputable section
open Real Filter
open scoped Topology
variable {I : Type} [Fintype I]
structure Row (I : Type) [Fintype I] where
  p : I → ℝ
  d : I → ℝ
  y : I
  pos : ∀ i, 0 < p i
  prob : ∑ i, p i = 1

variable (r : Row I) (t : ℝ)
def Z := ∑ i, r.p i * exp (t * r.d i)
def q (i : I) := r.p i * exp (t * r.d i) / Z r t
def mean := ∑ i, r.p i * r.d i
def direction := r.d r.y - mean r
def gain := log (q r t r.y / r.p r.y)
def KL := ∑ i, r.p i * log (r.p i / q r t i)

theorem zPos : 0 < Z r t := by
  haveI : Nonempty I := ⟨r.y⟩
  exact Finset.sum_pos (fun i _ => mul_pos (r.pos i) (exp_pos _)) Finset.univ_nonempty

theorem qPos (i : I) : 0 < q r t i :=
  div_pos (mul_pos (r.pos i) (exp_pos _)) (zPos r t)

theorem qProb : ∑ i, q r t i = 1 := by
  unfold q
  simp only [div_eq_mul_inv, ← Finset.sum_mul]
  exact mul_inv_cancel₀ (zPos r t).ne'

theorem ratio (i : I) : log (q r t i / r.p i) = t * r.d i - log (Z r t) := by
  rw [log_div (qPos r t i).ne' (r.pos i).ne']
  unfold q
  rw [log_div (mul_pos (r.pos i) (exp_pos _)).ne' (zPos r t).ne',
    log_mul (r.pos i).ne' (exp_pos _).ne', log_exp]
  ring

theorem klEq : KL r t = log (Z r t) - t * mean r := by
  calc
    _ = ∑ i, (r.p i * log (Z r t) - t * (r.p i * r.d i)) := by
      apply Finset.sum_congr rfl
      intro i _
      rw [← inv_div, log_inv, ratio]
      ring
    _ = _ := by
      rw [Finset.sum_sub_distrib, ← Finset.sum_mul, r.prob, one_mul, ← Finset.mul_sum]
      rfl

theorem klNonneg : 0 ≤ KL r t := by
  have a (i : I) : r.p i - q r t i ≤ r.p i * log (r.p i / q r t i) := by
    have h := mul_le_mul_of_nonneg_left
      (log_le_sub_one_of_pos (div_pos (qPos r t i) (r.pos i))) (r.pos i).le
    rw [mul_sub, mul_div_cancel₀ _ (r.pos i).ne', mul_one] at h
    rw [← inv_div, log_inv]
    linarith
  have b := Finset.sum_le_sum (s := Finset.univ) (fun i _ => a i)
  rw [Finset.sum_sub_distrib, r.prob, qProb, sub_self] at b
  exact b

theorem saving : gain r t = t * direction r - KL r t := by
  unfold gain direction
  rw [ratio, klEq]
  ring

theorem zeroGain : gain r 0 = 0 := by
  unfold gain
  rw [ratio]
  simp [Z, r.prob]

theorem zDerivative : HasDerivAt (Z r) (mean r) 0 := by
  apply HasDerivAt.fun_sum (A := fun i u => r.p i * exp (u * r.d i))
  intro i _
  simpa [Function.comp_def] using (((hasDerivAt_exp _).comp (0:ℝ)
    ((hasDerivAt_id' (0:ℝ)).mul_const (r.d i))).const_mul (r.p i))

theorem gainDerivative : HasDerivAt (gain r) (direction r) 0 := by
  have h := zPos r 0
  have hd := (hasStrictDerivAt_exp (log (Z r 0))).of_local_left_inverse
    (continuousAt_log h.ne') (exp_pos _).ne' (Eventually.mono (lt_mem_nhds h) @exp_log)
  have hz : Z r 0 = 1 := by simp [Z, r.prob]
  rw [exp_log h, show (Z r 0)⁻¹ = 1 by rw [hz, inv_one]] at hd
  have d := hd.hasDerivAt.comp (0 : ℝ) (zDerivative r)
  rw [one_mul] at d
  rw [show gain r = fun x => x * r.d r.y - log (Z r x) from funext (fun x => ratio r x r.y)]
  simpa only [one_mul, direction, Function.comp_def] using
    (((hasDerivAt_id' (0:ℝ)).mul_const (r.d r.y)).sub d)

section Sample
variable {J : Type} [Fintype J] {A : J → Type} [∀ j, Fintype (A j)]
  (R : ∀ j, Row (A j)) (w : J → ℝ)
def total (b : ℝ) := ∑ j, w j * gain (R j) b
def slope := ∑ j, w j * direction (R j)
def cost (b : ℝ) := ∑ j, w j * KL (R j) b

theorem decomposition (b : ℝ) : total R w b = b * slope R w - cost R w b := by
  unfold total slope cost
  rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro i _
  rw [saving]
  ring

theorem upper (hw : ∀ j, 0 ≤ w j) (b : ℝ) : total R w b ≤ b * slope R w := by
  rw [decomposition]
  exact sub_le_self _ (Finset.sum_nonneg (fun i _ => mul_nonneg (hw i) (klNonneg _ _)))

theorem noRescue (hw : ∀ j, 0 ≤ w j) (hs : slope R w ≤ 0)
    {b : ℝ} (hb : 0 ≤ b) : total R w b ≤ 0 :=
  (upper R w hw b).trans (mul_nonpos_of_nonneg_of_nonpos hb hs)

theorem strictlyWorse (hw : ∀ j, 0 ≤ w j) (hs : slope R w < 0)
    {b : ℝ} (hb : 0 < b) : total R w b < 0 :=
  lt_of_le_of_lt (upper R w hw b) (mul_neg_of_pos_of_neg hb hs)

theorem totalDerivative : HasDerivAt (total R w) (slope R w) 0 := by
  apply HasDerivAt.fun_sum (A := fun i u => w i * gain (R i) u)
  intro i _
  exact (gainDerivative (R i)).const_mul (w i)

theorem locallyBetter (hs : 0 < slope R w) :
    ∀ᶠ b in 𝓝[>] (0 : ℝ), 0 < total R w b := by
  have h := (totalDerivative R w).tendsto_slope_zero_right.eventually (lt_mem_nhds hs)
  have z : total R w 0 = 0 := by simp [total, zeroGain]
  filter_upwards [h, self_mem_nhdsWithin] with b hb hpos
  change 0 < b at hpos
  change 0 < b⁻¹ * (total R w (0 + b) - total R w 0) at hb
  rw [zero_add, z, sub_zero] at hb
  exact pos_of_mul_pos_right hb (inv_pos.mpr hpos).le

theorem existsBetterIff (hw : ∀ j, 0 ≤ w j) :
    (∃ b : ℝ, 0 < b ∧ 0 < total R w b) ↔ 0 < slope R w := by
  constructor
  · rintro ⟨b,hb,g⟩
    by_contra! hs
    exact g.not_ge (noRescue R w hw hs hb.le)
  · intro hs
    exact (Eventually.and (self_mem_nhdsWithin (s := Set.Ioi (0:ℝ)))
      (locallyBetter R w hs)).exists

end Sample
end
end Tilt
#print axioms Tilt.zPos
#print axioms Tilt.qPos
#print axioms Tilt.qProb
#print axioms Tilt.ratio
#print axioms Tilt.klEq
#print axioms Tilt.klNonneg
#print axioms Tilt.saving
#print axioms Tilt.zeroGain
#print axioms Tilt.zDerivative
#print axioms Tilt.gainDerivative
#print axioms Tilt.decomposition
#print axioms Tilt.upper
#print axioms Tilt.noRescue
#print axioms Tilt.strictlyWorse
#print axioms Tilt.totalDerivative
#print axioms Tilt.locallyBetter
#print axioms Tilt.existsBetterIff
