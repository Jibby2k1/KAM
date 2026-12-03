import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Data.Finset.Powerset
import Mathlib.Data.Finset.Max
import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Push
import Mathlib.Tactic.Module

/-! The finite scalar selection certificate and its affine gradient interpretation. -/
namespace KAM.BalancedRivalDesign

open scoped BigOperators InnerProductSpace

variable {I : Type*} [DecidableEq I]

def signedScore (u s : Finset I) (z : I → ℝ) : ℝ :=
  (∑ i ∈ s, z i) - ∑ i ∈ u \ s, z i

def IsTop (u s : Finset I) (z : I → ℝ) : Prop :=
  ∀ i ∈ u \ s, ∀ j ∈ s, z i ≤ z j

theorem signedScore_eq_twice_sub (u s : Finset I) (z : I → ℝ) (hs : s ⊆ u) :
    signedScore u s z = 2 * (∑ i ∈ s, z i) - ∑ i ∈ u, z i := by
  unfold signedScore
  linarith [Finset.sum_sdiff (f := z) hs]

theorem complement_signedScore (u s : Finset I) (z : I → ℝ) (hs : s ⊆ u) :
    signedScore u (u \ s) z = -signedScore u s z := by
  have hd := Finset.sdiff_subset (s := u) (t := s)
  rw [signedScore_eq_twice_sub u (u \ s) z hd, signedScore_eq_twice_sub u s z hs]
  linarith [Finset.sum_sdiff (f := z) hs]

private theorem exchanged_sums_le (s t : Finset I) (z : I → ℝ) (hc : s.card = t.card)
    (h : ∀ i ∈ t \ s, ∀ j ∈ s \ t, z i ≤ z j) :
    (∑ i ∈ t \ s, z i) ≤ ∑ j ∈ s \ t, z j := by
  have hcard := Finset.card_sdiff_eq_card_sdiff_iff.mpr hc.symm
  by_cases ht : (t \ s).Nonempty
  · obtain ⟨i, hi, hmax⟩ := Finset.exists_max_image (t \ s) z ht
    have hleft := Finset.sum_le_sum (f := z) (g := fun _ => z i) hmax
    have hright := Finset.sum_le_sum (f := fun _ => z i) (g := z) (h i hi)
    rw [Finset.sum_const, hcard, ← Finset.sum_const] at hleft
    exact hleft.trans hright
  · simp only [Finset.not_nonempty_iff_eq_empty.mp ht, Finset.sum_empty]
    have hright : s \ t = ∅ := Finset.card_eq_zero.mp (by simpa [Finset.not_nonempty_iff_eq_empty.mp ht] using hcard.symm)
    simp [hright]

private theorem exchanged_sums_lt (s t : Finset I) (z : I → ℝ) (hc : s.card = t.card)
    (h : ∀ i ∈ t \ s, ∀ j ∈ s \ t, z i ≤ z j)
    {i j : I} (hi : i ∈ t \ s) (hj : j ∈ s \ t) (hij : z i < z j) :
    (∑ k ∈ t \ s, z k) < ∑ k ∈ s \ t, z k := by
  have hcard := Finset.card_sdiff_eq_card_sdiff_iff.mpr hc.symm
  have hrest : ((s \ t).erase j).card = ((t \ s).erase i).card := by
    simp only [Finset.card_erase_of_mem hj, Finset.card_erase_of_mem hi, hcard]
  have hcompare :=
    exchanged_sums_le ((s \ t).erase j) ((t \ s).erase i) z hrest (by
      intro x hx y hy
      exact h x (Finset.mem_of_mem_erase (Finset.mem_sdiff.mp hx).1)
                y (Finset.mem_of_mem_erase (Finset.mem_sdiff.mp hy).1))
  have hrest_disj : Disjoint ((t \ s).erase i) ((s \ t).erase j) := by
    refine Finset.disjoint_left.mpr (fun x hx hy => ?_)
    exact (Finset.mem_sdiff.mp (Finset.mem_of_mem_erase hy)).2
      (Finset.mem_sdiff.mp (Finset.mem_of_mem_erase hx)).1
  have hl : (t \ s).erase i \ (s \ t).erase j = (t \ s).erase i :=
    hrest_disj.sdiff_eq_left
  have hr : (s \ t).erase j \ (t \ s).erase i = (s \ t).erase j :=
    hrest_disj.symm.sdiff_eq_left
  rw [hl, hr] at hcompare
  linarith [Finset.sum_erase_add (t \ s) z hi, Finset.sum_erase_add (s \ t) z hj]

theorem top_maximizes (u s t : Finset I) (z : I → ℝ) (hs : s ⊆ u) (ht : t ⊆ u)
    (hc : s.card = t.card) (htop : IsTop u s z) :
    signedScore u t z ≤ signedScore u s z := by
  rw [signedScore_eq_twice_sub u s z hs, signedScore_eq_twice_sub u t z ht]
  have hx := exchanged_sums_le s t z hc (fun i hi j hj =>
    htop i (Finset.mem_sdiff.mpr ⟨ht (Finset.mem_sdiff.mp hi).1, (Finset.mem_sdiff.mp hi).2⟩)
      j (Finset.mem_sdiff.mp hj).1)
  have he := Finset.sum_sdiff_sub_sum_sdiff (f := z) (s₁ := s) (s₂ := t)
  linarith

theorem top_ties_iff_all_exchanged_tie (u s t : Finset I) (z : I → ℝ)
    (hs : s ⊆ u) (ht : t ⊆ u) (hc : s.card = t.card) (htop : IsTop u s z) :
    signedScore u t z = signedScore u s z ↔
      ∀ i ∈ t \ s, ∀ j ∈ s \ t, z i = z j := by
  have ho : ∀ i ∈ t \ s, ∀ j ∈ s \ t, z i ≤ z j := fun i hi j hj =>
    htop i (Finset.mem_sdiff.mpr ⟨ht (Finset.mem_sdiff.mp hi).1, (Finset.mem_sdiff.mp hi).2⟩)
      j (Finset.mem_sdiff.mp hj).1
  rw [signedScore_eq_twice_sub u s z hs, signedScore_eq_twice_sub u t z ht]
  have he := Finset.sum_sdiff_sub_sum_sdiff (f := z) (s₁ := s) (s₂ := t)
  constructor
  · intro htie i hi j hj
    by_contra hne
    have hlt : z i < z j := lt_of_le_of_ne (ho i hi j hj) hne
    have hx := exchanged_sums_lt s t z hc ho hi hj hlt
    linarith
  · intro hties
    have h1 := exchanged_sums_le s t z hc ho
    have h2 := exchanged_sums_le t s z hc.symm (fun j hj i hi => (hties i hi j hj).ge)
    linarith

theorem maximizer_iff_isTop (u s : Finset I) (z : I → ℝ) (hs : s ⊆ u) :
    (∀ t ⊆ u, t.card = s.card → signedScore u t z ≤ signedScore u s z) ↔ IsTop u s z := by
  constructor
  · intro h i hi j hj
    obtain ⟨hiu, his⟩ := Finset.mem_sdiff.mp hi
    have hnew : i ∉ s.erase j := fun hmem => his (Finset.mem_of_mem_erase hmem)
    have hsub : insert i (s.erase j) ⊆ u :=
      Finset.insert_subset_iff.mpr ⟨hiu, Finset.Subset.trans (Finset.erase_subset _ _) hs⟩
    have hcard : (insert i (s.erase j)).card = s.card := by
      rw [Finset.card_insert_of_notMem hnew, Finset.card_erase_of_mem hj]
      exact Nat.sub_add_cancel (Finset.card_pos.mpr ⟨j, hj⟩)
    have hopt := h _ hsub hcard
    rw [signedScore_eq_twice_sub u _ z hsub, signedScore_eq_twice_sub u s z hs,
      Finset.sum_insert hnew] at hopt
    linarith [Finset.sum_erase_add s z hj]
  · intro htop t ht hc
    exact top_maximizes u s t z hs ht hc.symm htop

theorem top_exists (u : Finset I) (z : I → ℝ) (n : ℕ) (hn : n ≤ u.card) :
    ∃ s ⊆ u, s.card = n ∧ IsTop u s z := by
  obtain ⟨s, hs, hmax⟩ := Finset.exists_max_image (u.powersetCard n) (fun s => signedScore u s z)
    (Finset.powersetCard_nonempty.mpr hn)
  obtain ⟨hsub, hc⟩ := Finset.mem_powersetCard.mp hs
  exact ⟨s, hsub, hc, (maximizer_iff_isTop u s z hsub).mp
    (fun t ht htc => hmax t (Finset.mem_powersetCard.mpr ⟨ht, htc.trans hc⟩))⟩

theorem strict_cut_unique (u s t : Finset I) (z : I → ℝ) (hs : s ⊆ u) (ht : t ⊆ u)
    (hc : s.card = t.card) (hneq : t ≠ s)
    (hstrict : ∀ i ∈ u \ s, ∀ j ∈ s, z i < z j) :
    signedScore u t z < signedScore u s z := by
  have ho : IsTop u s z := fun i hi j hj => (hstrict i hi j hj).le
  have hle := top_maximizes u s t z hs ht hc ho
  apply lt_of_le_of_ne hle
  intro he
  have hex : (t \ s).Nonempty := by
    by_contra hh
    exact hneq (Finset.eq_of_subset_of_card_le
      (Finset.sdiff_eq_empty_iff_subset.mp (Finset.not_nonempty_iff_eq_empty.mp hh)) hc.le)
  have hex' : (s \ t).Nonempty := by
    rw [← Finset.card_pos, Finset.card_sdiff_comm hc, Finset.card_pos]
    exact hex
  obtain ⟨i, hi⟩ := hex
  obtain ⟨j, hj⟩ := hex'
  have htie := (top_ties_iff_all_exchanged_tie u s t z hs ht hc ho).mp he i hi j hj
  exact (hstrict i (Finset.mem_sdiff.mpr ⟨ht (Finset.mem_sdiff.mp hi).1,
    (Finset.mem_sdiff.mp hi).2⟩) j (Finset.mem_sdiff.mp hj).1).ne htie

theorem unique_maximizer_iff_strict_cut (u s : Finset I) (z : I → ℝ)
    (hs : s ⊆ u) :
    (∀ t ⊆ u, t.card = s.card → t ≠ s → signedScore u t z < signedScore u s z) ↔
      ∀ i ∈ u \ s, ∀ j ∈ s, z i < z j := by
  constructor
  · intro hunique i hi j hj
    obtain ⟨hiu, his⟩ := Finset.mem_sdiff.mp hi
    have hnew : i ∉ s.erase j := fun hmem => his (Finset.mem_of_mem_erase hmem)
    let t := insert i (s.erase j)
    have hsub : t ⊆ u :=
      Finset.insert_subset_iff.mpr ⟨hiu, Finset.Subset.trans (Finset.erase_subset _ _) hs⟩
    have hcard : t.card = s.card := by
      dsimp [t]
      rw [Finset.card_insert_of_notMem hnew, Finset.card_erase_of_mem hj]
      exact Nat.sub_add_cancel (Finset.card_pos.mpr ⟨j, hj⟩)
    have hne : t ≠ s := fun he => his (he ▸ Finset.mem_insert_self i (s.erase j))
    have hlt := hunique t hsub hcard hne
    rw [signedScore_eq_twice_sub u _ z hsub, signedScore_eq_twice_sub u s z hs] at hlt
    dsimp [t] at hlt
    rw [Finset.sum_insert hnew] at hlt
    linarith [Finset.sum_erase_add s z hj]
  · intro hstrict t ht hc hne
    exact strict_cut_unique u s t z hs ht hc.symm hne hstrict

theorem balanced_top_zero_iff_constant (u s : Finset I) (z : I → ℝ)
    (hs : s ⊆ u) (hbalanced : (u \ s).card = s.card) (hspos : s.Nonempty)
    (htop : IsTop u s z) :
    signedScore u s z = 0 ↔ ∀ i ∈ u, ∀ j ∈ u, z i = z j := by
  have hcomp : u \ s ⊆ u := Finset.sdiff_subset
  have hdisj : Disjoint (u \ s) s := disjoint_sdiff_self_left
  have hi : (u \ s) \ s = u \ s := hdisj.sdiff_eq_left
  have hj : s \ (u \ s) = s := hdisj.symm.sdiff_eq_left
  have hiff := top_ties_iff_all_exchanged_tie u s (u \ s) z hs hcomp hbalanced.symm htop
  rw [complement_signedScore u s z hs, hi, hj] at hiff
  have hcpos : (u \ s).Nonempty := Finset.card_pos.mp
    (hbalanced ▸ Finset.card_pos.mpr hspos)
  obtain ⟨q, hq⟩ := hcpos
  obtain ⟨p, hp⟩ := hspos
  constructor
  · intro hz i hiu j hju
    have hall := hiff.mp (by linarith)
    have heq (k : I) (hku : k ∈ u) : z k = z p := by
      by_cases hks : k ∈ s
      · exact (hall q hq k hks).symm.trans (hall q hq p hp)
      · exact hall k (Finset.mem_sdiff.mpr ⟨hku, hks⟩) p hp
    exact (heq i hiu).trans (heq j hju).symm
  · intro hz
    have hflip := hiff.mpr (fun i hik j hjk => hz i (hcomp hik) j (hs hjk))
    linarith

theorem balanced_top_pos_iff_nonconstant (u s : Finset I) (z : I → ℝ)
    (hs : s ⊆ u) (hbalanced : (u \ s).card = s.card) (hspos : s.Nonempty)
    (htop : IsTop u s z) :
    0 < signedScore u s z ↔ ∃ i ∈ u, ∃ j ∈ u, z i ≠ z j := by
  have hcomp : u \ s ⊆ u := Finset.sdiff_subset
  have hopt := top_maximizes u s (u \ s) z hs hcomp hbalanced.symm htop
  rw [complement_signedScore u s z hs] at hopt
  have hnonneg : 0 ≤ signedScore u s z := by linarith
  rw [lt_iff_le_and_ne]
  simp only [hnonneg, true_and]
  rw [ne_comm, ne_eq, balanced_top_zero_iff_constant u s z hs hbalanced hspos htop]
  push_neg
  rfl

/-- After sorting, use the initial segment of the ranked finite index. -/
theorem sorted_prefix_certificate {n N : ℕ} (hn : n ≤ N) (z : Fin N → ℝ)
    (hsorted : Antitone z) :
    let s := (Finset.univ : Finset (Fin n)).map (Fin.castLEEmb hn)
    s.card = n ∧ IsTop Finset.univ s z := by
  dsimp only
  have hm (x : Fin N) :
      x ∈ (Finset.univ : Finset (Fin n)).map (Fin.castLEEmb hn) ↔ x.val < n := by
    rw [Finset.mem_map]
    constructor
    · rintro ⟨y, _, rfl⟩
      exact y.isLt
    · intro hx
      exact ⟨⟨x.val, hx⟩, Finset.mem_univ _, Fin.ext rfl⟩
  refine ⟨by rw [Finset.card_map, Finset.card_fin], fun i hi j hj => ?_⟩
  have hni : n ≤ i.val := Nat.le_of_not_gt (fun hh => (Finset.mem_sdiff.mp hi).2 ((hm i).mpr hh))
  have hnj : j.val < n := (hm j).mp hj
  exact hsorted (Nat.le_of_lt (hnj.trans_le hni))

section Geometry

variable {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]

noncomputable def common (row column : I → V) (i : I) : V :=
  (1 / 2 : ℝ) • (row i + column i)

noncomputable def specialist (row column : I → V) (i : I) : V :=
  (1 / 2 : ℝ) • (row i - column i)

noncomputable def schedule (u s : Finset I) (row column : I → V) : V :=
  ∑ i ∈ u, if i ∈ s then row i else column i

noncomputable def signedVector (u s : Finset I) (h : I → V) : V :=
  (∑ i ∈ s, h i) - ∑ i ∈ u \ s, h i

/-- Raw schedule memberships drop out of any additive quantity matched per gadget. -/
theorem matched_exposure_invariant {M : Type*} [AddCommMonoid M]
    (u s : Finset I) (row column : I → M) (hmatch : ∀ i ∈ u, row i = column i) :
    (∑ i ∈ u, if i ∈ s then row i else column i) = ∑ i ∈ u, row i := by
  apply Finset.sum_congr rfl
  intro i hi
  simp [hmatch i hi]

theorem schedule_eq_common_add_signed (u s : Finset I) (row column : I → V) (hs : s ⊆ u) :
    schedule u s row column = (∑ i ∈ u, common row column i) +
      signedVector u s (specialist row column) := by
  have hrow (i : I) : row i = common row column i + specialist row column i := by
    unfold common specialist
    module
  have hcolumn (i : I) : column i = common row column i + -specialist row column i := by
    unfold common specialist
    module
  have hpoint (i : I) :
      (if i ∈ s then row i else column i) = common row column i +
        (if i ∈ s then specialist row column i else -specialist row column i) := by
    split
    · simpa only [if_pos ‹i ∈ s›] using hrow i
    · simpa only [if_neg ‹i ∉ s›] using hcolumn i
  unfold schedule signedVector
  simp_rw [hpoint, Finset.sum_add_distrib]
  rw [Finset.sum_ite, ← Finset.sdiff_eq_filter, Finset.filter_mem_eq_inter,
    Finset.inter_eq_right.mpr hs, Finset.sum_neg_distrib, sub_eq_add_neg]

theorem projected_schedule_eq_common_add_score (u s : Finset I) (row column : I → V)
    (a : V) (hs : s ⊆ u) :
    ⟪a, schedule u s row column⟫_ℝ =
      ⟪a, ∑ i ∈ u, common row column i⟫_ℝ +
      signedScore u s (fun i => ⟪a, specialist row column i⟫_ℝ) := by
  rw [schedule_eq_common_add_signed u s row column hs, inner_add_right]
  unfold signedVector signedScore
  simp only [inner_sub_right, inner_sum]

theorem complementary_schedule_exact_contrast (u s : Finset I) (row column : I → V)
    (a : V) (hs : s ⊆ u) :
    ⟪a, schedule u s row column - schedule u (u \ s) row column⟫_ℝ =
      2 * signedScore u s (fun i => ⟪a, specialist row column i⟫_ℝ) := by
  rw [inner_sub_right, projected_schedule_eq_common_add_score u s row column a hs,
    projected_schedule_eq_common_add_score u (u \ s) row column a Finset.sdiff_subset,
    complement_signedScore u s _ hs]
  ring

/-- Project away the common axis. In a real inner product space, the formula
also leaves the direction untouched when the common vector vanishes. -/
noncomputable def removeCommon (a c : V) : V :=
  a - (⟪a, c⟫_ℝ / ⟪c, c⟫_ℝ) • c

theorem removeCommon_orthogonal (a c : V) :
    ⟪removeCommon a c, c⟫_ℝ = 0 := by
  by_cases hc : c = 0
  · simp [hc]
  · have hnonzero : ⟪c, c⟫_ℝ ≠ 0 := inner_self_ne_zero (𝕜 := ℝ) |>.mpr hc
    rw [removeCommon, inner_sub_left, real_inner_smul_left,
      div_mul_cancel₀ _ hnonzero, sub_self]

theorem removeCommon_zero (a : V) : removeCommon a 0 = a := by
  simp [removeCommon]

theorem orthogonal_balanced_opposite_iff_nonconstant (u s : Finset I) (row column : I → V)
    (a : V) (hs : s ⊆ u) (hbalanced : (u \ s).card = s.card) (hspos : s.Nonempty)
    (horth : ⟪a, ∑ i ∈ u, common row column i⟫_ℝ = 0)
    (htop : IsTop u s (fun i => ⟪a, specialist row column i⟫_ℝ)) :
    (0 < ⟪a, schedule u s row column⟫_ℝ ∧
      ⟪a, schedule u (u \ s) row column⟫_ℝ < 0) ↔
      ∃ i ∈ u, ∃ j ∈ u, ⟪a, specialist row column i⟫_ℝ ≠
        ⟪a, specialist row column j⟫_ℝ := by
  rw [projected_schedule_eq_common_add_score u s row column a hs,
    projected_schedule_eq_common_add_score u (u \ s) row column a Finset.sdiff_subset,
    horth, complement_signedScore u s _ hs]
  simp only [zero_add, neg_lt_zero, and_self]
  exact balanced_top_pos_iff_nonconstant u s _ hs hbalanced hspos htop

theorem matched_balanced_design_exists (u : Finset I) (row column : I → V) (a : V)
    (n : ℕ) (hu : u.card = 2 * n) (hn : 0 < n)
    (horth : ⟪a, ∑ i ∈ u, common row column i⟫_ℝ = 0)
    (hvar : ∃ i ∈ u, ∃ j ∈ u, ⟪a, specialist row column i⟫_ℝ ≠
      ⟪a, specialist row column j⟫_ℝ) :
    ∃ s ⊆ u, s.card = n ∧ (u \ s).card = n ∧
      0 < ⟪a, schedule u s row column⟫_ℝ ∧
      ⟪a, schedule u (u \ s) row column⟫_ℝ < 0 := by
  obtain ⟨s, hs, hc, htop⟩ := top_exists u (fun i => ⟪a, specialist row column i⟫_ℝ) n (by omega)
  have hcc : (u \ s).card = n := by
    rw [Finset.card_sdiff hs]
    omega
  have hb := orthogonal_balanced_opposite_iff_nonconstant u s row column a hs
    (hcc.trans hc.symm) (Finset.card_pos.mp (hc ▸ hn)) horth htop
  exact ⟨s, hs, hc, hcc, hb.mpr hvar⟩

end Geometry

/-- A fixed positive-definite quadratic with a supplied initial descent vector. -/
noncomputable def quadraticLoss (dx dy x y : ℝ) : ℝ :=
  ((x + y)^2 + y^2) / 2 - dx * x - dy * y

theorem quadratic_loss_at_line (dx dy x y t : ℝ) :
    quadraticLoss dx dy (t*x) (t*y) =
      -t * (dx*x + dy*y) + t^2 * ((x+y)^2 + y^2) / 2 := by
  unfold quadraticLoss
  ring

/-- The initial plus-minus second-coordinate contrast is 12. With the same
quadratic curvature in both schedules, the solved contrast is -4. -/
theorem quadratic_fit_reverses_initial_projection :
    (6 - (-6) : ℝ) = 12 ∧ (-12 - (-8) : ℝ) = -4 ∧
    (∀ x y, quadraticLoss 18 6 30 (-12) ≤ quadraticLoss 18 6 x y) ∧
    (∀ x y, quadraticLoss 2 (-6) 10 (-8) ≤ quadraticLoss 2 (-6) x y) := by
  refine ⟨by norm_num, by norm_num, ?_, ?_⟩
  · intro x y
    unfold quadraticLoss
    nlinarith [sq_nonneg (x+y-18), sq_nonneg (y+12)]
  · intro x y
    unfold quadraticLoss
    nlinarith [sq_nonneg (x+y-2), sq_nonneg (y+8)]

end KAM.BalancedRivalDesign
