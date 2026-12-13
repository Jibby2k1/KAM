import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Calculus.Deriv.Inverse
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Certifying the best shared scalar blend on a finite panel of token losses. -/
namespace Blend
noncomputable section
open Real

abbrev unit := Set.Icc (0:ℝ) 1
def mass (p c x : ℝ) := x*p+(1-x)*c
def loss (p c x : ℝ) := -log (mass p c x)
def slope (p c x : ℝ) := (c-p)/mass p c x
variable {p c x a b : ℝ}

theorem mass_pos (hp : 0 < p) (hc : 0 < c) (hx : x ∈ unit) :
    0 < mass p c x := by
  unfold mass
  rcases hx.1.eq_or_lt with h|h
  · simpa [← h] using hc
  exact add_pos_of_pos_of_nonneg (mul_pos h hp) (mul_nonneg (sub_nonneg.mpr hx.2) hc.le)

theorem positive_log (hp : 0 < p) : HasDerivAt log p⁻¹ p := by
  have he : HasDerivAt exp p (log p) := by
    simpa only [exp_log hp] using hasDerivAt_exp (log p)
  apply HasDerivAt.of_local_left_inverse (continuousAt_log hp.ne') he hp.ne'
  exact (lt_mem_nhds hp).mono (fun _ h => exp_log h)

theorem loss_deriv (hp : 0 < p) (hc : 0 < c) (ha : a ∈ unit) :
    HasDerivAt (loss p c) (slope p c a) a := by
  have h := hasDerivAt_id' a
  have hm := (h.mul_const p).add ((h.const_sub 1).mul_const c)
  have e := ((positive_log (mass_pos hp hc ha)).comp a hm).neg
  convert e using 1
  unfold slope mass
  simp only [div_eq_mul_inv]
  ring

theorem tangent (hp : 0 < p) (hc : 0 < c) (ha : a ∈ unit) (hx : x ∈ unit) :
    loss p c a + slope p c a * (x-a) ≤ loss p c x := by
  have ma := mass_pos hp hc ha
  have mx := mass_pos hp hc hx
  have h := log_le_sub_one_of_pos (div_pos mx ma)
  rw [log_div mx.ne' ma.ne'] at h
  have eq : slope p c a * (x-a) = 1 - mass p c x / mass p c a := by
    unfold slope
    field_simp
    unfold mass
    ring
  rw [eq]
  unfold loss
  linarith

variable {I : Type*} [Fintype I]
structure Panel (I : Type*) [Fintype I] where
  neural : I → ℝ
  reference : I → ℝ
  weight : I → ℝ
  hp : ∀ i, 0 < neural i
  hc : ∀ i, 0 < reference i
  hw : ∀ i, 0 ≤ weight i
  norm : ∑ i, weight i = 1

def risk (P : Panel I) (x : ℝ) := ∑ i, P.weight i * loss (P.neural i) (P.reference i) x
def derivAt (P : Panel I) (x : ℝ) := ∑ i, P.weight i * slope (P.neural i) (P.reference i) x

theorem risk_deriv (P : Panel I) (ha : a ∈ unit) :
    HasDerivAt (risk P) (derivAt P a) a := by
  exact HasDerivAt.fun_sum (fun i _ =>
    (loss_deriv (P.hp i) (P.hc i) ha).const_mul (P.weight i))

def Supports (F D : ℝ → ℝ) :=
  ∀ a ∈ unit, ∀ x ∈ unit, F a + D a * (x-a) ≤ F x

theorem supports_risk (P : Panel I) : Supports (risk P) (derivAt P) := by
  intro a ha x hx
  unfold risk derivAt
  rw [Finset.sum_mul, ← Finset.sum_add_distrib]
  apply Finset.sum_le_sum
  intro i _
  rw [mul_assoc, ← mul_add]
  exact mul_le_mul_of_nonneg_left (tangent (P.hp i) (P.hc i) ha hx) (P.hw i)

variable {F D : ℝ → ℝ}
def best (F : ℝ → ℝ) := sInf (F '' unit)

theorem lower {l : ℝ} (h : ∀ x ∈ unit, l ≤ F x) : l ≤ best F := by
  apply le_csInf
  · exact ⟨F 0, 0, ⟨le_rfl, zero_le_one⟩, rfl⟩
  · rintro _ ⟨x,hx,rfl⟩
    exact h x hx

theorem upper (h : Supports F D) (ha : a ∈ unit) : best F ≤ F a := by
  apply csInf_le _ (show F a ∈ F '' unit from ⟨a,ha,rfl⟩)
  refine ⟨F 0 - |D 0|, ?_⟩
  rintro _ ⟨x,hx,rfl⟩
  have t := h 0 ⟨le_rfl,zero_le_one⟩ x hx
  nlinarith [mul_le_mul_of_nonneg_right (neg_abs_le (D 0)) hx.1,
    mul_le_mul_of_nonneg_left hx.2 (abs_nonneg (D 0))]

theorem left (h : Supports F D) (hd : 0 ≤ D 0) : best F = F 0 := by
  have z : (0:ℝ) ∈ unit := ⟨le_rfl, zero_le_one⟩
  refine le_antisymm (upper h z) (lower ?_)
  intro x hx
  exact le_trans (le_add_of_nonneg_right (mul_nonneg hd (sub_nonneg.mpr hx.1))) (h 0 z x hx)

theorem right (h : Supports F D) (hd : D 1 ≤ 0) : best F = F 1 := by
  have o : (1:ℝ) ∈ unit := ⟨zero_le_one, le_rfl⟩
  refine le_antisymm (upper h o) (lower ?_)
  intro x hx
  exact le_trans (le_add_of_nonneg_right
    (mul_nonneg_of_nonpos_of_nonpos hd (sub_nonpos.mpr hx.2))) (h 1 o x hx)

theorem flat (h : Supports F D) (ha : a ∈ unit) (hd : D a = 0) : best F = F a := by
  refine le_antisymm (upper h ha) (lower ?_)
  intro x hx
  simpa [hd] using h a ha x hx

def err (D : ℝ → ℝ) (a b : ℝ) := (b-a)*max |D a| |D b|
def lo (F D : ℝ → ℝ) (a b : ℝ) := min (F a) (F b) - err D a b

theorem half_width (h : Supports F D) (ha : a ∈ unit) (hb : b ∈ unit)
    (hab : a ≤ b) (da : D a ≤ 0) (db : 0 ≤ D b) :
    min (F a) (F b) - err D a b / 2 ≤ best F := by
  apply lower
  intro x hx
  unfold err
  rcases le_total x ((a+b)/2) with hl | hr
  · have w := mul_le_mul_of_nonneg_left (le_max_left |D a| |D b|) (sub_nonneg.mpr hab)
    rw [abs_of_nonpos da] at w ⊢
    have t := mul_le_mul_of_nonpos_left hl da
    linarith [min_le_left (F a) (F b), h a ha x hx]
  · have w := mul_le_mul_of_nonneg_left (le_max_right |D a| |D b|) (sub_nonneg.mpr hab)
    rw [abs_of_nonneg db] at w ⊢
    have t := mul_le_mul_of_nonneg_left hr db
    linarith [min_le_right (F a) (F b), h b hb x hx]

theorem bracket (h : Supports F D) (ha : a ∈ unit) (hb : b ∈ unit) (hab : a ≤ b)
    (da : D a ≤ 0) (db : 0 ≤ D b) :
    lo F D a b ≤ best F ∧ best F ≤ min (F a) (F b) := by
  have w : 0 ≤ err D a b := mul_nonneg (sub_nonneg.mpr hab)
    (le_max_of_le_left (abs_nonneg _))
  refine ⟨?_, le_min (upper h ha) (upper h hb)⟩
  unfold lo
  linarith [half_width h ha hb hab da db]

theorem intersection (h : Supports F D) (ha : a ∈ unit) (hb : b ∈ unit)
    (da : D a ≤ 0) (db : 0 ≤ D b) (hs : D a < D b) :
    (D b*F a-D a*F b + D a*D b*(b-a))/(D b-D a) ≤ best F := by
  apply lower
  intro x hx
  rw [div_le_iff₀ (sub_pos.mpr hs)]
  have ha' := mul_le_mul_of_nonneg_left (h a ha x hx) db
  have hb' := mul_le_mul_of_nonpos_left (h b hb x hx) da
  linarith

/-- These are the three branches in the scalar search. -/
def Valid (D : ℝ → ℝ) (a b : ℝ) :=
  (a = 0 ∧ b = 0 ∧ 0 ≤ D 0) ∨ (a = 1 ∧ b = 1 ∧ D 1 ≤ 0) ∨
  (a ∈ unit ∧ b ∈ unit ∧ a ≤ b ∧ D a ≤ 0 ∧ 0 ≤ D b)

theorem certificate (h : Supports F D) (v : Valid D a b) :
    lo F D a b ≤ best F ∧ best F ≤ min (F a) (F b) := by
  rcases v with ⟨rfl,rfl,hd⟩ | ⟨rfl,rfl,hd⟩ | ⟨ha,hb,hab,da,db⟩
  · simp [lo, err, left h hd]
  · simp [lo, err, right h hd]
  · exact bracket h ha hb hab da db

theorem panel_certificate (P : Panel I) (v : Valid (derivAt P) a b) :
    lo (risk P) (derivAt P) a b ≤ best (risk P) ∧
    best (risk P) ≤ min (risk P a) (risk P b) :=
  certificate (supports_risk P) v

theorem beats_all (P : Panel I) (v : Valid (derivAt P) a b) {anchored margin : ℝ}
    (pass : anchored + margin < lo (risk P) (derivAt P) a b) :
    anchored + margin < best (risk P) ∧ ∀ x ∈ unit, margin < risk P x - anchored := by
  have ht := lt_of_lt_of_le pass (panel_certificate P v).1
  refine ⟨ht, ?_⟩
  intro x hx
  linarith [upper (supports_risk P) hx]

end
end Blend
#print axioms Blend.mass_pos
#print axioms Blend.positive_log
#print axioms Blend.loss_deriv
#print axioms Blend.tangent
#print axioms Blend.risk_deriv
#print axioms Blend.supports_risk
#print axioms Blend.lower
#print axioms Blend.upper
#print axioms Blend.left
#print axioms Blend.right
#print axioms Blend.flat
#print axioms Blend.half_width
#print axioms Blend.bracket
#print axioms Blend.intersection
#print axioms Blend.certificate
#print axioms Blend.panel_certificate
#print axioms Blend.beats_all
