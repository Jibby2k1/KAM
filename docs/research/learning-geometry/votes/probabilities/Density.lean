import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
import Mathlib.Data.Fintype.BigOperators

noncomputable section
namespace Votes
open Finset

structure Base (I : Type) [Fintype I] where
  p : I → ℝ
  pos : ∀ i, 0 < p i
  mass : ∑ i, p i = 1

structure Law (I : Type) [Fintype I] where
  v : I → ℝ
  nn : ∀ i, 0 ≤ v i
  mass : ∑ i, v i = 1

variable {I : Type} [Fintype I]

def mix (p : Base I) (v : Law I) (a : ℝ) (i : I) :=
  (1 - a) * p.p i + a * v.v i

def normalizer (p : Base I) (d : I → ℝ) := ∑ i, p.p i * Real.exp (d i)
def tilt (p : Base I) (d : I → ℝ) (i : I) :=
  p.p i * Real.exp (d i) / normalizer p d
def edit (v : Law I) (b : ℝ) (i : I) := b * v.v i

theorem mix_mass (p : Base I) (v : Law I) (a : ℝ) : ∑ i, mix p v a i = 1 := by
  simp only [mix, sum_add_distrib, ← mul_sum, p.mass, v.mass]
  ring

theorem mix_pos (p : Base I) (v : Law I) {a : ℝ} (ha : 0 ≤ a) (hu : a < 1) (i : I) :
    0 < mix p v a i :=
  add_pos_of_pos_of_nonneg (mul_pos (sub_pos.mpr hu) (p.pos i)) (mul_nonneg ha (v.nn i))

theorem normalizer_pos (p : Base I) (d : I → ℝ) : 0 < normalizer p d := by
  have hn : (univ : Finset I).Nonempty := by
    by_contra he
    have h := p.mass
    rw [not_nonempty_iff_eq_empty.mp he, sum_empty] at h
    exact zero_ne_one h
  exact sum_pos (fun i _ => mul_pos (p.pos i) (Real.exp_pos _)) hn

theorem tilt_pos (p : Base I) (d : I → ℝ) (i : I) : 0 < tilt p d i :=
  div_pos (mul_pos (p.pos i) (Real.exp_pos _)) (normalizer_pos p d)

theorem tilt_mass (p : Base I) (d : I → ℝ) : ∑ i, tilt p d i = 1 := by
  simp only [tilt, div_eq_mul_inv, ← sum_mul]
  exact mul_inv_cancel₀ (normalizer_pos p d).ne'

theorem scaled (p : Base I) (d q : I → ℝ) (c : ℝ) (hc : 0 < c) (hm : ∑ i, q i = 1)
    (h : ∀ i, p.p i * Real.exp (d i) = q i * c) :
    normalizer p d = c ∧ tilt p d = q := by
  have hz : normalizer p d = c := by
    simp only [normalizer, h, ← sum_mul, hm, one_mul]
  refine ⟨hz, ?_⟩
  funext i
  rw [tilt, hz, h, mul_div_cancel_right₀ _ hc.ne']

def logRatio (p : Base I) (q : I → ℝ) (i : I) := Real.log (q i / p.p i)

theorem density (p : Base I) (q : I → ℝ) (hq : ∀ i, 0 < q i) (hm : ∑ i, q i = 1) :
    normalizer p (logRatio p q) = 1 ∧ tilt p (logRatio p q) = q := by
  apply scaled p _ q 1 zero_lt_one hm
  intro i
  rw [logRatio, Real.exp_log (div_pos (hq i) (p.pos i)),
    mul_div_cancel₀ _ (p.pos i).ne', mul_one]

theorem interpolation (p : Base I) (v : Law I) {a : ℝ} (ha : 0 ≤ a) (hu : a < 1) :
    normalizer p (logRatio p (mix p v a)) = 1 ∧
    tilt p (logRatio p (mix p v a)) = mix p v a :=
  density p _ (mix_pos p v ha hu) (mix_mass _ _ _)

theorem tilt_iff (p : Base I) (d q : I → ℝ) (hq : ∀ i, 0 < q i) (hm : ∑ i, q i = 1) :
    tilt p d = q ↔ ∃ c : ℝ, ∀ i, d i = logRatio p q i + c := by
  constructor
  · rintro rfl
    refine ⟨Real.log (normalizer p d), fun i => ?_⟩
    have he : tilt p d i / p.p i = Real.exp (d i) / normalizer p d := by
      have hi := p.pos i
      have hz := normalizer_pos p d
      unfold tilt
      field_simp
    rw [logRatio, he, Real.log_div (Real.exp_pos _).ne' (normalizer_pos p d).ne',
      Real.log_exp, sub_add_cancel]
  · rintro ⟨c, hc⟩
    have he : ∀ i, p.p i * Real.exp (d i) = q i * Real.exp c := by
      intro i
      rw [hc, logRatio, Real.exp_add, Real.exp_log (div_pos (hq i) (p.pos i)),
        ← mul_assoc, mul_div_cancel₀ _ (p.pos i).ne']
    exact (scaled p d q (Real.exp c) (Real.exp_pos c) hm he).2

#print axioms mix_mass
#print axioms mix_pos
#print axioms normalizer_pos
#print axioms tilt_pos
#print axioms tilt_mass
#print axioms scaled
#print axioms density
#print axioms interpolation
#print axioms tilt_iff

end Votes
