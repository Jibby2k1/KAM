import Concavity

noncomputable section
namespace Votes
open Finset
variable {I : Type} [Fintype I] [DecidableEq I]

def threeCoefficient (P a : ℝ) := 3 * Real.log (1 + a / ((1 - a) * P))

omit [Fintype I] [DecidableEq I] in
theorem three_size (s : Slate I) (hs : s.ids.card = 3) : size s = 3 := by
  unfold size
  exact_mod_cast hs

omit [DecidableEq I] in
theorem three_boost (s : Slate I) (hs : s.ids.card = 3) (p : Base I) (a : ℝ) :
    boost s p a = threeCoefficient (mass s p.p) a := by
  rw [boost, three_size s hs, threeCoefficient]

theorem three_match (s : Slate I) (hs : s.ids.card = 3) (p : Base I)
    {a : ℝ} (ha : 0 ≤ a) (hu : a < 1) :
    mass s (tilt p (edit (equal s) (threeCoefficient (mass s p.p) a))) =
      (1 - a) * mass s p.p + a := by
  rw [← three_boost s hs p, boost_matches s p ha hu, mixed_mass s p _ _ (equal_mass s)]

theorem three_iff (s : Slate I) (hs : s.ids.card = 3) (p : Base I) {a : ℝ}
    (ha : 0 < a) (hu : a < 1) (k : I) (hk : k ∉ s.ids) (b : ℝ) :
    tilt p (edit (equal s) b) = mix p (equal s) a ↔
    b = threeCoefficient (mass s p.p) a ∧ ∀ i ∈ s.ids, p.p i = mass s p.p / 3 := by
  rw [scalar_iff s p ha hu k hk b, three_boost s hs p, three_size s hs]

theorem favors_small (s : Slate I) (hs : s.ids.card = 3) (p : Base I) {a : ℝ}
    (ha : 0 < a) (hu : a < 1) (i : I) (hi : i ∈ s.ids) :
    tilt p (edit (equal s) (threeCoefficient (mass s p.p) a)) i < mix p (equal s) a i ↔
      p.p i < mass s p.p / 3 := by
  rw [← three_boost s hs p, ← sub_pos, within_difference s p ha.le hu i hi,
      mul_pos_iff_of_pos_left ha, sub_pos, three_size s hs,
      div_lt_div_iff₀ (mass_pos s p) (by norm_num : (0 : ℝ) < 3),
      lt_div_iff₀ (by norm_num : (0 : ℝ) < 3), one_mul]

theorem three_gain_iff (s : Slate I) (hs : s.ids.card = 3) (p : Base I) (q : Law I) :
    (∃ a : ℝ, 0 < a ∧ a < 1 ∧ 0 < score p (equal s) q a) ↔
      3 < ∑ i ∈ s.ids, q.v i / p.p i := by
  rw [some_mix_iff]
  have he : ∑ i, q.v i * ((equal s).v i / p.p i) =
      (∑ i ∈ s.ids, q.v i / p.p i) * (1 / 3) := by
    calc
      _ = ∑ i, if i ∈ s.ids then (q.v i / p.p i) * (1 / 3) else 0 := by
        apply sum_congr rfl
        intro i _
        by_cases hi : i ∈ s.ids
        · simp only [equal, hi, if_true, three_size s hs]
          ring
        · simp [equal, hi]
      _ = _ := by rw [sum_ite_mem, univ_inter, ← sum_mul]
  rw [he]
  constructor <;> intro h <;> linarith

#print axioms three_size
#print axioms three_boost
#print axioms three_match
#print axioms three_iff
#print axioms favors_small
#print axioms three_gain_iff

end Votes
