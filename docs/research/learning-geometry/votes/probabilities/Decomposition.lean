import Equality

noncomputable section
namespace Votes
open Finset
variable {I : Type} [Fintype I]

def gain (p : Base I) (q : Law I) (r : I → ℝ) := ∑ i, q.v i * Real.log (r i / p.p i)
def supportTarget (s : Slate I) (p : Base I) (a : ℝ) := (1 - a) * mass s p.p + a
def supportGain (s : Slate I) (p : Base I) (q : Law I) (a : ℝ) :=
  mass s q.v * Real.log (supportTarget s p a / mass s p.p) +
  (1 - mass s q.v) * Real.log (1 - a)

theorem support_target_pos (s : Slate I) (p : Base I) {a : ℝ} (ha : 0 ≤ a) (hu : a < 1) :
    0 < supportTarget s p a :=
  add_pos_of_pos_of_nonneg (mul_pos (sub_pos.mpr hu) (mass_pos s p)) ha

theorem gain_saving (p : Base I) (q : Law I) (r : I → ℝ) (hr : ∀ i, 0 < r i) :
    gain p q r = (∑ i, q.v i * (-Real.log (p.p i))) - ∑ i, q.v i * (-Real.log (r i)) := by
  rw [gain, ← sum_sub_distrib]
  apply sum_congr rfl
  intro i _
  rw [Real.log_div (hr i).ne' (p.pos i).ne']
  ring

variable [DecidableEq I]
def withinGain (s : Slate I) (p : Base I) (q : Law I) (a : ℝ) :=
  ∑ i ∈ s.ids, q.v i * Real.log
    ((mix p (equal s) a i / supportTarget s p a) / (p.p i / mass s p.p))

theorem boost_ratio (s : Slate I) (p : Base I) {a : ℝ} (ha : 0 ≤ a) (hu : a < 1)
    (i : I) :
    tilt p (edit (equal s) (boost s p a)) i / p.p i =
      if i ∈ s.ids then supportTarget s p a / mass s p.p else 1 - a := by
  rw [boost_distribution s p ha hu]
  have hp := p.pos i
  have hs := mass_pos s p
  by_cases hi : i ∈ s.ids
  · simp only [mix, propVote, hi, if_true, supportTarget]
    field_simp
  · simp [mix, propVote, hi, hp.ne']

theorem boost_gain (s : Slate I) (p : Base I) (q : Law I) {a : ℝ}
    (ha : 0 ≤ a) (hu : a < 1) :
    gain p q (tilt p (edit (equal s) (boost s p a))) = supportGain s p q a := by
  calc
    _ = ∑ i, (q.v i * Real.log (1 - a) + if i ∈ s.ids then
        q.v i * (Real.log (supportTarget s p a / mass s p.p) - Real.log (1 - a)) else 0) := by
      apply sum_congr rfl
      intro i _
      rw [boost_ratio s p ha hu]
      split <;> ring
    _ = _ := by
      rw [sum_add_distrib, ← sum_mul, q.mass, sum_ite_mem, univ_inter, ← sum_mul,
        supportGain]
      unfold mass
      ring

theorem log_split (s : Slate I) (p : Base I) {a : ℝ} (ha : 0 ≤ a) (hu : a < 1) (i : I) :
    Real.log (mix p (equal s) a i / p.p i) =
      Real.log (tilt p (edit (equal s) (boost s p a)) i / p.p i) +
      if i ∈ s.ids then Real.log
        ((mix p (equal s) a i / supportTarget s p a) / (p.p i / mass s p.p)) else 0 := by
  by_cases hi : i ∈ s.ids
  · rw [boost_ratio s p ha hu, if_pos hi, if_pos hi]
    have hp := p.pos i
    have hm := mass_pos s p
    have ht := support_target_pos s p ha hu
    have hn := mix_pos p (equal s) ha hu i
    rw [← Real.log_mul (div_pos ht hm).ne' (div_pos (div_pos hn ht) (div_pos hp hm)).ne']
    congr 1
    field_simp
  · rw [if_neg hi, add_zero, outside_equal s p ha hu i hi]

theorem mix_gain (s : Slate I) (p : Base I) (q : Law I) {a : ℝ}
    (ha : 0 ≤ a) (hu : a < 1) :
    gain p q (mix p (equal s) a) = supportGain s p q a + withinGain s p q a := by
  rw [← boost_gain s p q ha hu]
  simp only [gain, log_split s p ha hu, mul_add, sum_add_distrib, mul_ite, mul_zero]
  rw [sum_ite_mem, univ_inter, withinGain]

#print axioms support_target_pos
#print axioms gain_saving
#print axioms boost_ratio
#print axioms boost_gain
#print axioms log_split
#print axioms mix_gain

end Votes
