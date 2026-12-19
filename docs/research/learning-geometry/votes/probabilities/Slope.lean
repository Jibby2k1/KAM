import Decomposition

noncomputable section
namespace Votes
open Finset Filter
variable {I : Type} [Fintype I]

def score (p : Base I) (v q : Law I) (a : ℝ) := gain p q (mix p v a)
def slope (p : Base I) (v q : Law I) (a : ℝ) :=
  ∑ i, q.v i * ((v.v i - p.p i) / mix p v a i)
def bend (p : Base I) (v q : Law I) (a : ℝ) :=
  ∑ i, q.v i * (((v.v i - p.p i) / mix p v a i) ^ 2)

theorem mix_derivative (p : Base I) (v : Law I) (a : ℝ) (i : I) :
    HasDerivAt (fun x => mix p v x i) (v.v i - p.p i) a := by
  have hh := (((hasDerivAt_const a (1 : ℝ)).sub (hasDerivAt_id' a)).mul_const (p.p i)).fun_add
    ((hasDerivAt_id' a).mul_const (v.v i))
  convert hh using 1
  ring

theorem score_derivative (p : Base I) (v q : Law I) {a : ℝ} (ha : 0 ≤ a) (hu : a < 1) :
    HasDerivAt (score p v q) (slope p v q a) a := by
  unfold slope
  apply HasDerivAt.fun_sum
  intro i _
  have hp := p.pos i
  have hm := mix_pos p v ha hu i
  have h := (((mix_derivative p v a i).div_const (p.p i)).log
    (div_pos hm hp).ne').const_mul (q.v i)
  convert h using 1
  field_simp

theorem slope_derivative (p : Base I) (v q : Law I) {a : ℝ} (ha : 0 ≤ a) (hu : a < 1) :
    HasDerivAt (slope p v q) (-bend p v q a) a := by
  simp only [bend, ← sum_neg_distrib]
  apply HasDerivAt.fun_sum
  intro i _
  have hm := mix_pos p v ha hu i
  have h := ((hasDerivAt_const a (v.v i - p.p i)).fun_div
    (mix_derivative p v a i) hm.ne').const_mul (q.v i)
  convert h using 1
  ring

theorem bend_positive (p : Base I) (v q : Law I) {a : ℝ} (ha : 0 ≤ a) (hu : a < 1)
    (i : I) (hi : 0 < q.v i) (hd : v.v i ≠ p.p i) :
    0 < bend p v q a := by
  apply sum_pos' (fun j _ => mul_nonneg (q.nn j) (sq_nonneg _))
  exact ⟨i, mem_univ _, mul_pos hi (sq_pos_of_ne_zero
    (div_ne_zero (sub_ne_zero.mpr hd) (mix_pos p v ha hu i).ne'))⟩

theorem slope_zero (p : Base I) (v q : Law I) :
    slope p v q 0 = (∑ i, q.v i * (v.v i / p.p i)) - 1 := by
  rw [← q.mass, slope, ← sum_sub_distrib]
  apply sum_congr rfl
  intro i _
  have hp := p.pos i
  simp only [mix, sub_zero, one_mul, zero_mul, add_zero]
  field_simp

theorem baseline (p : Base I) (v q : Law I) : score p v q 0 = 0 := by
  apply sum_eq_zero
  intro i _
  simp [mix, (p.pos i).ne']

theorem tangent (p : Base I) (v q : Law I) {a : ℝ} (ha : 0 ≤ a) (hu : a < 1) :
    score p v q a ≤ a * slope p v q 0 := by
  rw [slope, mul_sum]
  apply sum_le_sum
  intro i _
  have hp := p.pos i
  have h := Real.log_le_sub_one_of_pos (div_pos (mix_pos p v ha hu i) hp)
  apply (mul_le_mul_of_nonneg_left h (q.nn i)).trans
  apply le_of_eq
  simp only [mix, sub_zero, one_mul, zero_mul, add_zero]
  field_simp
  ring

theorem some_mix_iff (p : Base I) (v q : Law I) :
    (∃ a : ℝ, 0 < a ∧ a < 1 ∧ 0 < score p v q a) ↔
      1 < ∑ i, q.v i * (v.v i / p.p i) := by
  rw [← sub_pos, ← slope_zero p v q]
  constructor
  · rintro ⟨a, ha, hu, h⟩
    exact (mul_pos_iff_of_pos_left ha).mp (lt_of_lt_of_le h (tangent p v q ha.le hu))
  · intro hs
    have hd := (score_derivative p v q (le_refl 0) zero_lt_one).tendsto_slope_zero_right
    have hp := hd.eventually (lt_mem_nhds hs)
    have hlt : ∀ᶠ a : ℝ in nhdsWithin 0 (Set.Ioi 0), a < 1 :=
      mem_nhdsWithin_of_mem_nhds (gt_mem_nhds zero_lt_one)
    have hgt : ∀ᶠ a : ℝ in nhdsWithin 0 (Set.Ioi 0), 0 < a := self_mem_nhdsWithin
    obtain ⟨a, ⟨ha, hb⟩, ht⟩ := ((hgt.and hlt).and hp).exists
    simp only [zero_add, baseline, sub_zero, smul_eq_mul] at ht
    exact ⟨a, ha, hb, (mul_pos_iff_of_pos_left (inv_pos.mpr ha)).mp ht⟩

#print axioms mix_derivative
#print axioms score_derivative
#print axioms slope_derivative
#print axioms bend_positive
#print axioms slope_zero
#print axioms baseline
#print axioms tangent
#print axioms some_mix_iff

end Votes
