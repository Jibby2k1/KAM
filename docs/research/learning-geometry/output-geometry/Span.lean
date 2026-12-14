import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp

namespace OutputSpan
noncomputable section
open Finset
variable {ι κ : Type} [Fintype ι]

def dot (x y : ι → ℝ) := ∑ i, x i * y i
def sq (x : ι → ℝ) := dot x x
def lin (W : κ → ι → ℝ) (s : Finset κ) (h : κ → ℝ) (i : ι) :=
  ∑ j ∈ s, h j * W j i
def orth (W : κ → ι → ℝ) (s : Finset κ) (r : ι → ℝ) :=
  ∀ j ∈ s, dot r (W j) = 0

theorem sqNN (x : ι → ℝ) : 0 ≤ sq x :=
  sum_nonneg fun i _ => mul_self_nonneg (x i)

theorem sqZero (x : ι → ℝ) : sq x = 0 ↔ x = 0 := by
  constructor
  · intro h
    funext i
    have e : x i * x i = 0 :=
      (sum_eq_zero_iff_of_nonneg (s := univ) (f := fun j => x j * x j)
        (fun j _ => mul_self_nonneg (x j))).mp h i (mem_univ i)
    exact (mul_eq_zero.mp e).elim id id
  · rintro rfl
    simp [sq,dot]

theorem dotSub (x y z : ι → ℝ) : dot x (y - z) = dot x y - dot x z := by
  simp [dot,mul_sub,sum_sub_distrib]

theorem dotStep (x y z : ι → ℝ) (a : ℝ) :
    dot (x - a • y) z = dot x z - a * dot y z := by
  simp [dot,sub_mul,sum_sub_distrib,mul_sum,mul_assoc]

variable {W : κ → ι → ℝ} {s : Finset κ} {r : ι → ℝ}
theorem orthLin (hr : orth W s r) (h : κ → ℝ) :
    dot r (lin W s h) = 0 := by
  unfold dot lin
  simp_rw [mul_sum]
  rw [sum_comm]
  apply sum_eq_zero
  intro j hj
  calc
    _ = h j * dot r (W j) := by
      unfold dot
      rw [mul_sum]
      apply sum_congr rfl
      intro i _
      ring
    _ = 0 := by rw [hr j hj, mul_zero]

theorem scalarStep (x y : ι → ℝ) :
    dot (x - (dot x y / sq y) • y) y = 0 := by
  rw [dotStep]
  by_cases h : sq y = 0
  · rw [(sqZero y).mp h]
    simp [dot]
  · change dot x y - dot x y / sq y * sq y = 0
    rw [div_mul_cancel₀ _ h, sub_self]

theorem existsFit (W : κ → ι → ℝ) (s : Finset κ) :
    ∀ d : ι → ℝ, ∃ h, orth W s (d - lin W s h) := by
  classical
  induction s using Finset.induction_on with
  | empty =>
    intro d
    exact ⟨0, by simp [orth]⟩
  | @insert k t hk ih =>
    intro d
    obtain ⟨u,hu⟩ := ih d
    obtain ⟨v,hv⟩ := ih (W k)
    let x := d - lin W t u
    let y := W k - lin W t v
    let a := dot x y / sq y
    let h : κ → ℝ := fun j => if j = k then a else u j - a * v j
    have en : d - lin W (insert k t) h = x - a • y := by
      funext i
      simp only [x,y,Pi.sub_apply,Pi.smul_apply,smul_eq_mul,lin,sum_insert hk]
      have part : (∑ j ∈ t, h j * W j i) =
          (∑ j ∈ t, u j * W j i) - a * ∑ j ∈ t, v j * W j i := by
        rw [mul_sum, ← sum_sub_distrib]
        apply sum_congr rfl
        intro j hj
        have hn : j ≠ k := fun e => hk (e ▸ hj)
        simp only [h,if_neg hn]
        ring
      rw [part]
      simp only [h,if_true]
      ring
    have base : orth W t (x - a • y) := by
      intro j hj
      rw [dotStep, show dot x (W j) = 0 from hu j hj,
        show dot y (W j) = 0 from hv j hj]
      ring
    refine ⟨h, ?_⟩
    rw [en]
    intro j hj
    rcases mem_insert.mp hj with h' | h'
    · subst j
      have zero : dot (x - a • y) (W k - lin W t v) = 0 := scalarStep x y
      rwa [dotSub,orthLin base v,sub_zero] at zero
    · exact base j h'

theorem pythagoras (x y : ι → ℝ) (h : dot x y = 0) :
    sq (x + y) = sq x + sq y := by
  calc
    sq (x + y) = sq x + sq y + 2 * dot x y := by
      unfold sq dot
      rw [mul_sum, ← sum_add_distrib, ← sum_add_distrib]
      apply sum_congr rfl
      intro i _
      simp only [Pi.add_apply]
      ring
    _ = _ := by rw [h,mul_zero,add_zero]

theorem errorSplit {d : ι → ℝ} {h : κ → ℝ} (hp : orth W s (d - lin W s h))
    (v : κ → ℝ) :
    sq (d - lin W s v) = sq (d - lin W s h) + sq (lin W s h - lin W s v) := by
  have a : dot (d - lin W s h) (lin W s h - lin W s v) = 0 := by
    rw [dotSub,orthLin hp h,orthLin hp v,sub_zero]
  rw [← pythagoras _ _ a,sub_add_sub_cancel]

theorem energy {d : ι → ℝ} {h : κ → ℝ} (hp : orth W s (d - lin W s h)) :
    sq d = sq (d - lin W s h) + sq (lin W s h) := by
  simpa [show lin W s 0 = 0 by funext i; simp [lin]] using errorSplit hp 0

theorem minimal {d : ι → ℝ} {h : κ → ℝ} (hp : orth W s (d - lin W s h)) (v : κ → ℝ) :
    sq (d - lin W s h) ≤ sq (d - lin W s v) := by
  rw [errorSplit hp v]
  exact le_add_of_nonneg_right (sqNN _)

theorem equalIff {d : ι → ℝ} {h : κ → ℝ} (hp : orth W s (d - lin W s h)) (v : κ → ℝ) :
    sq (d - lin W s v) = sq (d - lin W s h) ↔ lin W s h = lin W s v := by
  rw [errorSplit hp v, add_eq_left, sqZero, sub_eq_zero]

def avg (x : ι → ℝ) := (∑ i, x i) / Fintype.card ι
def center (x : ι → ℝ) (i : ι) := x i - avg x
def centered (A : κ → ι → ℝ) (j : κ) := center (A j)

theorem zeroMean [Nonempty ι] (x : ι → ℝ) : ∑ i, center x i = 0 := by
  simp only [center, sum_sub_distrib, sum_const, card_univ, nsmul_eq_mul, avg]
  have h : (Fintype.card ι : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Fintype.card_ne_zero)
  rw [mul_div_cancel₀ _ h,sub_self]

theorem linCenter (A : κ → ι → ℝ) (s : Finset κ) (h : κ → ℝ) :
    lin (centered A) s h = center (lin A s h) := by
  funext i
  simp only [lin,centered,center,avg,mul_sub,sum_sub_distrib,← mul_div_assoc,
     mul_sum]
  congr 2
  rw [sum_comm]
  simp only [div_eq_mul_inv,sum_mul]

theorem absorb (A : κ → ι → ℝ) (s : Finset κ) (u h : κ → ℝ) (b : ι → ℝ) :
    ∀ i, (lin A s (u + h) + b) i =
      (lin A s u + b) i + lin (centered A) s h i + avg (lin A s h) := by
  intro i
  rw [linCenter]
  simp only [lin, Pi.add_apply, add_mul, sum_add_distrib, center]
  ring

theorem gap (A : κ → ι → ℝ) (s : Finset κ) (u h : κ → ℝ) (b : ι → ℝ) (i j : ι) :
    (lin A s (u + h) + b) i - (lin A s (u + h) + b) j =
    (lin A s u + b) i + lin (centered A) s h i -
    ((lin A s u + b) j + lin (centered A) s h j) := by
  rw [absorb A s u h b i, absorb A s u h b j]
  ring

theorem translatedError [Nonempty ι] (d : ι → ℝ) (A : κ → ι → ℝ)
    (s : Finset κ) (v : κ → ℝ) (c : ℝ) :
    sq (fun i => d i - lin A s v i - c) =
    sq (center d - lin (centered A) s v) +
    sq (fun _ : ι => avg d - avg (lin A s v) - c) := by
  rw [linCenter]
  have h : dot (center d - center (lin A s v))
      (fun _ : ι => avg d - avg (lin A s v) - c) = 0 := by
    simp only [dot, Pi.sub_apply, ← sum_mul, sum_sub_distrib, zeroMean, sub_zero, zero_mul]
  rw [← pythagoras _ _ h]
  congr 1
  funext i
  simp only [Pi.add_apply, Pi.sub_apply, center]
  ring

theorem attain [Nonempty ι] (d : ι → ℝ) (A : κ → ι → ℝ) (s : Finset κ) :
    ∃ (h : κ → ℝ) (c : ℝ),
      orth (centered A) s (center d - lin (centered A) s h) ∧
      sq (fun i => d i - lin A s h i - c) = sq (center d - lin (centered A) s h) ∧
      ∀ v t, sq (center d - lin (centered A) s h) ≤ sq (fun i => d i - lin A s v i - t) := by
  obtain ⟨h, hp⟩ := existsFit (centered A) s (center d)
  refine ⟨h, avg d - avg (lin A s h), hp, ?_, ?_⟩
  · rw [translatedError]
    simp [sq,dot]
  · intro v t
    rw [translatedError]
    exact (minimal hp v).trans (le_add_of_nonneg_right (sqNN _))
end
end OutputSpan
#print axioms OutputSpan.sqNN
#print axioms OutputSpan.sqZero
#print axioms OutputSpan.dotSub
#print axioms OutputSpan.dotStep
#print axioms OutputSpan.orthLin
#print axioms OutputSpan.scalarStep
#print axioms OutputSpan.existsFit
#print axioms OutputSpan.pythagoras
#print axioms OutputSpan.errorSplit
#print axioms OutputSpan.energy
#print axioms OutputSpan.minimal
#print axioms OutputSpan.equalIff
#print axioms OutputSpan.zeroMean
#print axioms OutputSpan.linCenter
#print axioms OutputSpan.absorb
#print axioms OutputSpan.gap
#print axioms OutputSpan.translatedError
#print axioms OutputSpan.attain
