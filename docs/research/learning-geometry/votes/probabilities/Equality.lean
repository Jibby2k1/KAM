import Support

noncomputable section
namespace Votes
open Finset
variable {I : Type} [Fintype I] [DecidableEq I]

theorem boost_factor (s : Slate I) (p : Base I) (b : ℝ) :
    normalizer p (edit (equal s) b) =
      1 + mass s p.p * (Real.exp (b / size s) - 1) := by
  calc
    _ = ∑ i, (p.p i + if i ∈ s.ids then p.p i * (Real.exp (b / size s) - 1) else 0) := by
      apply sum_congr rfl
      intro i _
      by_cases hi : i ∈ s.ids
      · simp only [edit, equal, hi, if_true, mul_one_div]
        ring
      · simp [edit, equal, hi]
    _ = _ := by
      rw [sum_add_distrib, p.mass, sum_ite_mem, univ_inter, ← sum_mul, mass]

theorem outside_identity (s : Slate I) (p : Base I) (b : ℝ) :
    (1 - mass s (tilt p (edit (equal s) b))) * normalizer p (edit (equal s) b) =
    1 - mass s p.p := by
  have he : mass s (tilt p (edit (equal s) b)) * normalizer p (edit (equal s) b) =
      mass s p.p * Real.exp (b / size s) := by
    unfold mass
    rw [sum_mul, sum_mul]
    apply sum_congr rfl
    intro i hi
    rw [tilt, div_mul_cancel₀ _ (normalizer_pos _ _).ne']
    simp [edit, equal, hi, div_eq_mul_inv]
  rw [sub_mul, he, one_mul, boost_factor]
  ring

theorem mass_injective (s : Slate I) (p : Base I) (k : I) (hk : k ∉ s.ids) :
    Function.Injective (fun b => mass s (tilt p (edit (equal s) b))) := by
  intro b c hbc
  have hb := outside_identity s p b
  have hc := outside_identity s p c
  change mass s (tilt p (edit (equal s) b)) = mass s (tilt p (edit (equal s) c)) at hbc
  rw [hbc] at hb
  have hn : 1 - mass s (tilt p (edit (equal s) c)) ≠ 0 := by
    intro he
    rw [he, zero_mul] at hc
    linarith [mass_lt s p k hk]
  have he := mul_left_cancel₀ hn (hb.trans hc.symm)
  rw [boost_factor, boost_factor] at he
  have he' := mul_left_cancel₀ (mass_pos s p).ne' (add_left_cancel he)
  exact (div_left_inj' (size_pos s).ne').mp (Real.exp_injective (sub_left_inj.mp he'))

theorem support_invariant (s : Slate I) (p : Base I) (b : ℝ) (i j : I)
    (hi : i ∈ s.ids) (hj : j ∈ s.ids) :
    tilt p (edit (equal s) b) i * p.p j = tilt p (edit (equal s) b) j * p.p i := by
  simp only [tilt, edit, equal, hi, hj, if_true]
  ring

theorem within_difference (s : Slate I) (p : Base I) {a : ℝ} (ha : 0 ≤ a) (hu : a < 1)
    (i : I) (hi : i ∈ s.ids) :
    mix p (equal s) a i - tilt p (edit (equal s) (boost s p a)) i =
      a * (1 / size s - p.p i / mass s p.p) := by
  rw [boost_distribution s p ha hu]
  simp only [mix, equal, propVote, hi, if_true]
  ring

theorem outside_equal (s : Slate I) (p : Base I) {a : ℝ} (ha : 0 ≤ a) (hu : a < 1)
    (i : I) (hi : i ∉ s.ids) :
    mix p (equal s) a i = tilt p (edit (equal s) (boost s p a)) i := by
  rw [boost_distribution s p ha hu]
  simp [mix, equal, propVote, hi]

theorem matched_iff (s : Slate I) (p : Base I) {a : ℝ} (ha : 0 < a) (hu : a < 1) :
    tilt p (edit (equal s) (boost s p a)) = mix p (equal s) a ↔
    ∀ i ∈ s.ids, p.p i = mass s p.p / size s := by
  have hi (i : I) (h : i ∈ s.ids) :
      tilt p (edit (equal s) (boost s p a)) i = mix p (equal s) a i ↔
      p.p i = mass s p.p / size s := by
    rw [eq_comm, ← sub_eq_zero, within_difference s p ha.le hu i h,
      mul_eq_zero, or_iff_right ha.ne', sub_eq_zero,
      div_eq_div_iff (size_pos s).ne' (mass_pos s p).ne', eq_div_iff (size_pos s).ne',
      one_mul, eq_comm]
  constructor
  · exact fun he i h => (hi i h).mp (congrFun he i)
  · intro he
    funext i
    by_cases h : i ∈ s.ids
    · exact (hi i h).mpr (he i h)
    exact (outside_equal s p ha.le hu i h).symm

theorem scalar_iff (s : Slate I) (p : Base I) {a : ℝ} (ha : 0 < a) (hu : a < 1)
    (k : I) (hk : k ∉ s.ids) (b : ℝ) :
    tilt p (edit (equal s) b) = mix p (equal s) a ↔
    b = boost s p a ∧ ∀ i ∈ s.ids, p.p i = mass s p.p / size s := by
  constructor
  · intro he
    have hb : b = boost s p a := mass_injective s p k hk
      ((congrArg (mass s) he).trans (boost_matches s p ha.le hu).symm)
    rw [hb] at he
    exact ⟨hb, (matched_iff s p ha hu).mp he⟩
  · rintro ⟨rfl, he⟩
    exact (matched_iff s p ha hu).mpr he

#print axioms boost_factor
#print axioms outside_identity
#print axioms mass_injective
#print axioms support_invariant
#print axioms within_difference
#print axioms outside_equal
#print axioms matched_iff
#print axioms scalar_iff

end Votes
