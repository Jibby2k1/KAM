import Anchor

noncomputable section
namespace Votes
open Finset

structure Slate (I : Type) where
  ids : Finset I
  nonempty : ids.Nonempty

variable {I : Type} [Fintype I]
def size (s : Slate I) : ℝ := s.ids.card
def mass (s : Slate I) (q : I → ℝ) := ∑ i ∈ s.ids, q i

omit [Fintype I] in
theorem size_pos (s : Slate I) : 0 < size s := by
  unfold size
  exact_mod_cast card_pos.mpr s.nonempty

theorem mass_pos (s : Slate I) (p : Base I) : 0 < mass s p.p :=
  sum_pos (fun i _ => p.pos i) s.nonempty

theorem mass_lt (s : Slate I) (p : Base I) (k : I) (hk : k ∉ s.ids) : mass s p.p < 1 := by
  rw [← p.mass, mass]
  classical
  have h : ∑ i ∈ insert k s.ids, p.p i ≤ ∑ i, p.p i :=
    sum_le_sum_of_subset_of_nonneg (subset_univ _) fun i _ _ => (p.pos i).le
  rw [sum_insert hk] at h
  linarith [p.pos k]

variable [DecidableEq I]
def equal (s : Slate I) : Law I where
  v i := if i ∈ s.ids then 1 / size s else 0
  nn i := by split <;> first | exact le_refl _ | exact (div_pos zero_lt_one (size_pos s)).le
  mass := by
    rw [sum_ite_mem _ _ (fun _ => 1 / size s), univ_inter, sum_const, nsmul_eq_mul]
    exact mul_div_cancel₀ _ (size_pos s).ne'

def propVote (s : Slate I) (p : Base I) : Law I where
  v i := if i ∈ s.ids then p.p i / mass s p.p else 0
  nn i := by split <;> first | exact le_refl _ | exact (div_pos (p.pos i) (mass_pos s p)).le
  mass := by
    rw [sum_ite_mem _ _ (fun i => p.p i / mass s p.p), univ_inter]
    simp only [div_eq_mul_inv, ← sum_mul]
    exact mul_inv_cancel₀ (mass_pos s p).ne'

theorem equal_mass (s : Slate I) : mass s (equal s).v = 1 := by
  rw [← (equal s).mass]
  exact sum_subset (subset_univ _) fun i _ hi => by simp [equal, hi]

theorem prop_mass (s : Slate I) (p : Base I) : mass s (propVote s p).v = 1 := by
  rw [← (propVote s p).mass]
  exact sum_subset (subset_univ _) fun i _ hi => by simp [propVote, hi]

omit [DecidableEq I] in
theorem mixed_mass (s : Slate I) (p : Base I) (v : Law I) (a : ℝ) (hv : mass s v.v = 1) :
    mass s (mix p v a) = (1 - a) * mass s p.p + a := by
  unfold mass at hv ⊢
  simp only [mix, sum_add_distrib, ← mul_sum, hv, mul_one]

def boost (s : Slate I) (p : Base I) (a : ℝ) :=
  size s * Real.log (1 + a / ((1 - a) * mass s p.p))

theorem boost_edit (s : Slate I) (p : Base I) (a : ℝ) :
    edit (equal s) (boost s p a) = offset p (propVote s p) a := by
  funext i
  have hn := size_pos s
  have hp := p.pos i
  have hm := mass_pos s p
  by_cases hi : i ∈ s.ids
  · simp only [edit, equal, hi, if_true, offset, propVote, boost]
    rw [mul_assoc, mul_one_div, mul_div_cancel₀ _ hn.ne']
    congr 2
    by_cases ha : 1 - a = 0
    · simp [ha]
    field_simp
  · simp [edit, equal, hi, offset, propVote]

theorem boost_distribution (s : Slate I) (p : Base I) {a : ℝ} (ha : 0 ≤ a) (hu : a < 1) :
    tilt p (edit (equal s) (boost s p a)) = mix p (propVote s p) a := by
  rw [boost_edit]
  exact (offset_normalization p _ ha hu).2

theorem boost_matches (s : Slate I) (p : Base I) {a : ℝ} (ha : 0 ≤ a) (hu : a < 1) :
    mass s (tilt p (edit (equal s) (boost s p a))) = mass s (mix p (equal s) a) := by
  rw [boost_distribution s p ha hu, mixed_mass s p _ _ (prop_mass s p),
    mixed_mass s p _ _ (equal_mass s)]

#print axioms size_pos
#print axioms mass_pos
#print axioms mass_lt
#print axioms equal_mass
#print axioms prop_mass
#print axioms mixed_mass
#print axioms boost_edit
#print axioms boost_distribution
#print axioms boost_matches

end Votes
