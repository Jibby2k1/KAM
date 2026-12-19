import Distinct
open Finset
noncomputable section
namespace ResidualNull
variable {I : Type*}
abbrev Shuffle (I : Type*) := Equiv.Perm I

theorem two_slots {i j a b : I} (h : i ≠ j) (h' : a ≠ b) :
    ∃ s : Shuffle I, s i = a ∧ s j = b := by
  classical
  let u := Equiv.swap i a
  have hu : u i = a := Equiv.swap_apply_left i a
  have hx : a ≠ u j := by rw [← hu]; exact u.injective.ne h
  refine ⟨u.trans (Equiv.swap (u j) b), ?_, ?_⟩
  · rw [Equiv.trans_apply, hu, Equiv.swap_apply_of_ne_of_ne hx h']
  · rw [Equiv.trans_apply, Equiv.swap_apply_left]

variable [Fintype (Shuffle I)]

theorem reindex (f : Shuffle I → ℝ) (s : Shuffle I) :
    avg (fun π => f (π * s)) = avg f := by
  unfold avg
  rw [← Equiv.sum_comp (Equiv.mulRight s) f]
  rfl

theorem exchange_pair (f : I → I → ℝ) {i j a b : I} (h : i ≠ j) (h' : a ≠ b) :
    avg (fun π : Shuffle I => f (π i) (π j)) = avg (fun π : Shuffle I => f (π a) (π b)) := by
  obtain ⟨s, hs, ht⟩ := two_slots h h'
  rw [← reindex (fun π : Shuffle I => f (π i) (π j)) s]
  change avg (fun π : Shuffle I => f (π (s i)) (π (s j))) = _
  rw [hs, ht]

theorem exchange_slot (f : I → ℝ) (i j : I) :
    avg (fun π : Shuffle I => f (π i)) = avg (fun π : Shuffle I => f (π j)) := by
  classical
  rw [← reindex (fun π : Shuffle I => f (π i)) (Equiv.swap i j)]
  change avg (fun π : Shuffle I => f (π ((Equiv.swap i j) i))) = _
  rw [Equiv.swap_apply_left]

variable [Fintype I]

theorem slot_mean (f : I → ℝ) (i : I) :
    avg (fun π : Shuffle I => f (π i)) = avg f := by
  letI : Nonempty I := ⟨i⟩
  have he : (∑ j, avg (fun π : Shuffle I => f (π j))) = ∑ j, f j := by
    rw [← avg_sum (fun (π : Shuffle I) j => f (π j))]
    simp only [Equiv.sum_comp, avg_const]
  have hh (j : I) := exchange_slot f j i
  simp only [hh, sum_const, card_univ, nsmul_eq_mul] at he
  conv_rhs => unfold avg
  rw [← he]
  have hn : (Fintype.card I : ℝ) ≠ 0 := (Nat.cast_pos.mpr Fintype.card_pos).ne'
  field_simp

omit [Fintype (Shuffle I)] in
theorem off_shuffle (f : I → I → ℝ) (π : Shuffle I) :
    off (fun i j => f (π i) (π j)) = off f := by
  have h (i : I) : (∑ j, f (π i) (π j)) = ∑ j, f (π i) j := Equiv.sum_comp π (f (π i))
  simp only [off, h]
  rw [Equiv.sum_comp π (fun i => ∑ j, f i j), Equiv.sum_comp π (fun i => f i i)]

theorem shuffled_pair (hn : 1 < Fintype.card I) (f : I → I → ℝ) {i j : I} (h : i ≠ j) :
    avg (fun π : Shuffle I => f (π i) (π j)) = pairMean f := by
  let p := fun (π : Shuffle I) (a b : I) => f (π a) (π b)
  have he : off (fun _ _ : I => avg (fun π : Shuffle I => f (π i) (π j))) = off f := by
    rw [off_congr (g := fun a b => avg (fun π : Shuffle I => f (π a) (π b)))
      (fun _ _ hab => exchange_pair f h hab), ← avg_off p]
    simp only [p, off_shuffle, avg_const]
  rw [off_constant] at he
  have h1 : 1 < (Fintype.card I : ℝ) := Nat.one_lt_cast.mpr hn
  have h2 := mul_pos (lt_trans zero_lt_one h1) (sub_pos.mpr h1)
  rw [pairMean, eq_div_iff h2.ne', mul_comm]
  exact he

omit [Fintype (Shuffle I)] in
theorem score_avg {A : Type*} [Fintype A] (w : I → I → ℝ) (f : A → I → I → ℝ) :
    avg (fun a => score w (f a)) = score w (fun i j => avg (fun a => f a i j)) := by
  simp only [score, avg_off, avg_mul]

theorem shuffled_score (hn : 1 < Fintype.card I) (w f : I → I → ℝ) :
    avg (fun π : Shuffle I => score w (fun i j => f (π i) (π j))) =
      off w * pairMean f := by
  rw [score_avg (A := Shuffle I) w (fun π i j => f (π i) (π j))]
  unfold score
  rw [off_congr (g := fun i j => w i j * pairMean f)
    (fun a b h => congrArg (fun t => w a b * t) (shuffled_pair hn f h))]
  simp only [off, ← Finset.sum_mul, sub_mul]

end ResidualNull
#print axioms ResidualNull.two_slots
#print axioms ResidualNull.reindex
#print axioms ResidualNull.exchange_pair
#print axioms ResidualNull.exchange_slot
#print axioms ResidualNull.slot_mean
#print axioms ResidualNull.off_shuffle
#print axioms ResidualNull.shuffled_pair
#print axioms ResidualNull.score_avg
#print axioms ResidualNull.shuffled_score
