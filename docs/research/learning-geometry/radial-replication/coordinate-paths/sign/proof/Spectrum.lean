import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity
open Finset
namespace SpectralMatch
noncomputable section
variable {ι : Type} (S : Finset ι) (G : ι → ι → ℝ) (e v x y : ι → ℝ)
def lin (a : ℝ) (x : ι → ℝ) (b : ℝ) (y : ι → ℝ) (i : ι) := a*x i + b*y i
def dot := ∑ i ∈ S, x i*y i
def B := ∑ i ∈ S, ∑ j ∈ S, x i*G i j*y j
def Q := B S G x x
def pair (a : ℝ) :=
  (Q S G (lin a e (Real.sqrt (1-a^2)) v) +
   Q S G (lin a e (-Real.sqrt (1-a^2)) v))/2

theorem linear_dot (a b : ℝ) : dot S e (lin a x b y) = a*dot S e x + b*dot S e y := by
  unfold dot lin
  rw [mul_sum,mul_sum,← sum_add_distrib]
  exact sum_congr rfl fun _ _ => by ring

theorem orthogonal (h : dot S x x = 1) (k : dot S y y = 1) (l : dot S x y = 0)
    (a b : ℝ) (hab : a^2+b^2 = 1) : dot S (lin a x b y) (lin a x b y) = 1 := by
  rw [← hab, ← mul_one (a^2),← mul_one (b^2)]
  calc
    _ = a^2*dot S x x + b^2*dot S y y + (2*a*b)*dot S x y := by
      unfold dot lin
      rw [mul_sum,mul_sum,mul_sum,← sum_add_distrib,← sum_add_distrib]
      exact sum_congr rfl fun _ _ => by ring
    _ = _ := by rw [h,k,l];ring

theorem linear_B (a b : ℝ) :
    B S G e (lin a x b y) = a*B S G e x + b*B S G e y := by
  unfold B lin
  rw [mul_sum,mul_sum,← sum_add_distrib]
  refine sum_congr rfl fun _ _ => ?_
  rw [mul_sum,mul_sum,← sum_add_distrib]
  exact sum_congr rfl fun _ _ => by ring

variable (symm : ∀ i ∈ S, ∀ j ∈ S, G i j = G j i)
include symm
theorem flip : B S G x y = B S G y x := by
  unfold B
  rw [sum_comm]
  refine sum_congr rfl fun i hi => sum_congr rfl fun j hj => ?_
  rw [symm j hj i hi]
  ring

theorem expand (a b : ℝ) : Q S G (lin a x b y) =
    a^2*Q S G x + b^2*Q S G y + 2*a*b*B S G x y := by
  unfold Q
  rw [linear_B,flip S G _ x symm, flip S G _ y symm,linear_B,linear_B,flip S G y x symm]
  ring

theorem cancellation (a : ℝ) (ha : a^2 ≤ 1) :
    pair S G e v a = a^2*Q S G e + (1-a^2)*Q S G v := by
  unfold pair
  rw [expand S G e v symm,expand S G e v symm,neg_sq,Real.sq_sqrt (sub_nonneg.mpr ha)]
  ring

theorem separate (a b : ℝ) :
    Q S G (lin a e b v) - Q S G (lin a e (-b) v) = 4*a*b*B S G e v := by
  rw [expand S G e v symm,expand S G e v symm]
  ring

omit symm in
theorem weights {L H t : ℝ} (lo : L ≤ t) (hi : t ≤ H) :
    ∃ a b : ℝ, a^2+b^2=1 ∧ a^2*L+b^2*H=t := by
  rcases (lo.trans hi).eq_or_lt with he|he
  · exact ⟨1,0,by ring,by linarith⟩
  have hp := sub_pos.mpr he
  refine ⟨Real.sqrt ((H-t)/(H-L)),Real.sqrt ((t-L)/(H-L)),?_⟩
  rw [Real.sq_sqrt (div_nonneg (sub_nonneg.mpr hi) hp.le),
      Real.sq_sqrt (div_nonneg (sub_nonneg.mpr lo) hp.le)]
  constructor <;> field_simp <;> ring

theorem interpolate (a t : ℝ) (ha : a^2 ≤ 1)
    (hx : dot S x x = 1) (hy : dot S y y = 1) (hxy : dot S x y = 0)
    (hm : B S G x y = 0)
    (lo : pair S G e x a ≤ t) (hi : t ≤ pair S G e y a) :
    ∃ v : ι → ℝ, dot S v v = 1 ∧ pair S G e v a = t ∧
      (∀ u, dot S u x = 0 → dot S u y = 0 → dot S u v = 0) ∧
      (B S G e x = 0 → B S G e y = 0 → B S G e v = 0) := by
  obtain ⟨b,c,hbc,ht⟩ := weights lo hi
  refine ⟨lin b x c y,orthogonal S x y hx hy hxy b c hbc,?_,?_,?_⟩
  · rw [cancellation S G e x symm a ha,cancellation S G e y symm a ha] at ht
    rw [cancellation S G e _ symm a ha,expand S G x y symm,hm]
    linarith [congrArg (fun z : ℝ => z*(a^2*Q S G e)) hbc]
  · intro u h k
    rw [linear_dot,h,k]
    ring
  · intro h k
    rw [linear_B,h,k]
    ring

theorem both_iff (a t : ℝ) (ha : a^2 ≤ 1) :
    let b := Real.sqrt (1-a^2)
    (Q S G (lin a e b v) = t ∧ Q S G (lin a e (-b) v) = t) ↔
      pair S G e v a = t ∧ (a = 0 ∨ a^2 = 1 ∨ B S G e v = 0) := by
  dsimp only
  have diff := separate S G e v symm a (Real.sqrt (1-a^2))
  unfold pair
  constructor
  · rintro ⟨hp,hm⟩
    refine ⟨by linarith, ?_⟩
    rw [hp,hm,sub_self] at diff
    rcases mul_eq_zero.mp diff.symm with h|h
    · rcases mul_eq_zero.mp h with k|k
      · exact Or.inl ((mul_eq_zero.mp k).resolve_left (by norm_num))
      · have he := Real.sq_sqrt (sub_nonneg.mpr ha)
        rw [k] at he
        exact Or.inr (Or.inl (by linarith))
    · exact Or.inr (Or.inr h)
  · rintro ⟨hmean,h⟩
    have zero : 4*a*Real.sqrt (1-a^2)*B S G e v = 0 := by
      rcases h with h|h|h <;> simp [h]
    rw [zero] at diff
    constructor <;> linarith

theorem between (a : ℝ) (ha : a^2 ≤ 1)
    (hx : Q S G x ≤ Q S G v) (hy : Q S G v ≤ Q S G y) :
    pair S G e x a ≤ pair S G e v a ∧ pair S G e v a ≤ pair S G e y a := by
  rw [cancellation S G e x symm a ha,cancellation S G e v symm a ha,
    cancellation S G e y symm a ha]
  exact ⟨add_le_add_left (mul_le_mul_of_nonneg_left hx (sub_nonneg.mpr ha)) _,
    add_le_add_left (mul_le_mul_of_nonneg_left hy (sub_nonneg.mpr ha)) _⟩
end
end SpectralMatch
#print axioms SpectralMatch.linear_dot
#print axioms SpectralMatch.orthogonal
#print axioms SpectralMatch.linear_B
#print axioms SpectralMatch.flip
#print axioms SpectralMatch.expand
#print axioms SpectralMatch.cancellation
#print axioms SpectralMatch.separate
#print axioms SpectralMatch.weights
#print axioms SpectralMatch.interpolate
#print axioms SpectralMatch.both_iff
#print axioms SpectralMatch.between
