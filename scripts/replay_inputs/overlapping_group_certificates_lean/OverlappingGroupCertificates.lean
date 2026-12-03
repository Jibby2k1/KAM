import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.Floor.Ring
import Mathlib.Data.Real.Archimedean
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace KAM.OverlappingGroupCertificates

open scoped BigOperators

variable {G J : Type*} [Fintype G] [Fintype J]

noncomputable def row (cap : J → G → ℝ) (x : G → ℝ) (j : J) : ℝ :=
  ∑ g, x g * cap j g

noncomputable def load (cap : J → G → ℝ) (weight : J → ℝ) (g : G) : ℝ :=
  ∑ j, weight j * cap j g

noncomputable def bound (cap : J → G → ℝ) (weight goal : J → ℝ) (cost : G → ℝ) : ℝ :=
  (∑ j, weight j * goal j) - ∑ g, max 0 (load cap weight g - cost g)

theorem weighted_row_sum (cap : J → G → ℝ) (weight : J → ℝ) (x : G → ℝ) :
    (∑ j, weight j * row cap x j) = ∑ g, x g * load cap weight g := by
  unfold row load
  simp only [Finset.mul_sum]
  rw [Finset.sum_comm]
  congr 1
  ext g
  congr 1
  ext j
  ring

theorem gap_identity (cap : J → G → ℝ) (weight goal : J → ℝ) (cost x : G → ℝ) :
    (∑ g, cost g * x g) - bound cap weight goal cost =
      (∑ j, weight j * (row cap x j - goal j)) +
      ∑ g, (max 0 (load cap weight g - cost g) - x g * (load cap weight g - cost g)) := by
  unfold bound
  simp only [mul_sub, Finset.sum_sub_distrib, weighted_row_sum]
  have h : (∑ g, x g * cost g) = ∑ g, cost g * x g := by
    apply Finset.sum_congr rfl
    intro g _
    ring
  rw [h]
  ring

theorem slot_gap_nonnegative (x t : ℝ) (hx : 0 ≤ x) (h1 : x ≤ 1) :
    0 ≤ max 0 t - x*t := by
  rcases le_total t 0 with ht | ht
  · rw [max_eq_left ht]
    nlinarith [mul_nonpos_of_nonneg_of_nonpos hx ht]
  · rw [max_eq_right ht]
    nlinarith [mul_nonneg (sub_nonneg.mpr h1) ht]

theorem fractional_cover_bound (cap : J → G → ℝ) (weight goal : J → ℝ) (cost x : G → ℝ)
    (hw : ∀ j, 0 ≤ weight j) (hx : ∀ g, 0 ≤ x g) (h1 : ∀ g, x g ≤ 1)
    (constraints : ∀ j, goal j ≤ row cap x j) :
    bound cap weight goal cost ≤ ∑ g, cost g * x g := by
  apply sub_nonneg.mp
  rw [gap_identity]
  exact add_nonneg
    (Finset.sum_nonneg fun j _ => mul_nonneg (hw j) (sub_nonneg.mpr (constraints j)))
    (Finset.sum_nonneg fun g _ => slot_gap_nonnegative (x g) _ (hx g) (h1 g))

theorem overloaded_slots_tight (cap : J → G → ℝ) (weight goal : J → ℝ) (cost x : G → ℝ)
    (hw : ∀ j, 0 ≤ weight j) (hx : ∀ g, 0 ≤ x g) (h1 : ∀ g, x g ≤ 1)
    (constraints : ∀ j, goal j ≤ row cap x j)
    (equality : (∑ g, cost g * x g) = bound cap weight goal cost) :
    (∀ j, 0 < weight j → row cap x j = goal j) ∧
    (∀ g, cost g < load cap weight g → x g = 1) ∧
    (∀ g, load cap weight g < cost g → x g = 0) := by
  have base := gap_identity cap weight goal cost x
  rw [equality, sub_self] at base
  let termJ := fun j => weight j * (row cap x j - goal j)
  let termG := fun g => max 0 (load cap weight g - cost g) - x g * (load cap weight g - cost g)
  have hj : ∀ j, 0 ≤ termJ j := fun j => mul_nonneg (hw j) (sub_nonneg.mpr (constraints j))
  have hg : ∀ g, 0 ≤ termG g := fun g => slot_gap_nonnegative (x g) _ (hx g) (h1 g)
  change 0 = (∑ j, termJ j) + ∑ g, termG g at base
  have sumJ : (∑ j, termJ j) = 0 := by
    linarith [Finset.sum_nonneg fun j (_ : j ∈ Finset.univ) => hj j,
              Finset.sum_nonneg fun g (_ : g ∈ Finset.univ) => hg g]
  have sumG : (∑ g, termG g) = 0 := by linarith
  have zeroJ j := (Finset.sum_eq_zero_iff_of_nonneg (fun j _ => hj j)).mp sumJ j (Finset.mem_univ j)
  have zeroG g := (Finset.sum_eq_zero_iff_of_nonneg (fun g _ => hg g)).mp sumG g (Finset.mem_univ g)
  refine ⟨?_, ?_, ?_⟩
  · intro j h
    have hz := zeroJ j
    dsimp only [termJ] at hz
    exact sub_eq_zero.mp ((mul_eq_zero.mp hz).resolve_left h.ne')
  · intro g h
    have hz := zeroG g
    dsimp only [termG] at hz
    rw [max_eq_right (sub_nonneg.mpr h.le)] at hz
    have hp : (1-x g)*(load cap weight g-cost g)=0 := by nlinarith
    exact (sub_eq_zero.mp ((mul_eq_zero.mp hp).resolve_right (sub_pos.mpr h).ne')).symm
  · intro g h
    have hz := zeroG g
    dsimp only [termG] at hz
    rw [max_eq_left (sub_nonpos.mpr h.le), zero_sub, neg_eq_zero] at hz
    exact (mul_eq_zero.mp hz).resolve_right (sub_neg.mpr h).ne

section Integral

variable [DecidableEq G]

noncomputable def choice (F : Finset G) (g : G) : ℝ := if g ∈ F then 1 else 0

theorem indicator_pairing (F : Finset G) (v : G → ℝ) :
    (∑ g, v g * choice F g) = ∑ g ∈ F, v g := by
  simp only [choice, mul_ite, mul_one, mul_zero, Finset.sum_ite_mem, Finset.univ_inter]

theorem integral_cover_bound (cap : J → G → ℝ) (weight goal : J → ℝ) (cost : G → ℝ)
    (F : Finset G) (hw : ∀ j, 0 ≤ weight j)
    (constraints : ∀ j, goal j ≤ ∑ g ∈ F, cap j g) :
    bound cap weight goal cost ≤ ∑ g ∈ F, cost g := by
  have h := fractional_cover_bound cap weight goal cost (choice F) hw
    (fun g => by by_cases h : g ∈ F <;> simp [choice,h])
    (fun g => by by_cases h : g ∈ F <;> simp [choice,h])
    (fun j => by
      unfold row
      simp only [mul_comm (choice F _), indicator_pairing]
      exact constraints j)
  rw [indicator_pairing] at h
  exact h

theorem rounded_failure_count (cap : J → G → ℝ) (weight goal : J → ℝ)
    (F : Finset G) (hw : ∀ j, 0 ≤ weight j)
    (constraints : ∀ j, goal j ≤ ∑ g ∈ F, cap j g) :
    ⌈bound cap weight goal (fun _ => 1)⌉ ≤ (F.card : ℤ) := by
  apply Int.ceil_le.mpr
  simpa using integral_cover_bound cap weight goal (fun _ => 1) F hw constraints

theorem exclude_failure_budget (cap : J → G → ℝ) (weight goal : J → ℝ)
    (F : Finset G) (r : ℕ) (threshold : ℝ) (ht : 0 ≤ threshold)
    (hw : ∀ j, 0 ≤ weight j) (constraints : ∀ j, goal j ≤ ∑ g ∈ F, cap j g)
    (excess : threshold * (r : ℝ) + ∑ g, max 0 (load cap weight g - threshold) <
      ∑ j, weight j * goal j) : r < F.card := by
  by_contra! hr
  have h := integral_cover_bound cap weight goal (fun _ => threshold) F hw constraints
  simp only [bound, Finset.sum_const, nsmul_eq_mul] at h
  have hh : (F.card : ℝ) * threshold ≤ (r : ℝ) * threshold :=
    mul_le_mul_of_nonneg_right (by exact_mod_cast hr) ht
  linarith [mul_comm (r : ℝ) threshold]

noncomputable def membership (blocks : J → Finset G) (j : J) (g : G) : ℝ :=
  if g ∈ blocks j then 1 else 0

theorem reusable_rounded_union (blocks : J → Finset G) (target : J → ℕ)
    (union F : Finset G) (weight : J → ℝ) (hw : ∀ j, 0 ≤ weight j)
    (hu : ∀ j, blocks j ⊆ union)
    (hl : ∀ g, load (membership blocks) weight g ≤ 1)
    (witnesses : ∀ j, target j ≤ (F ∩ blocks j).card) :
    ⌈∑ j, weight j * (target j : ℝ)⌉ ≤ ((F ∩ union).card : ℤ) := by
  have hcap (j : J) :
      (target j : ℝ) ≤ ∑ g ∈ F ∩ union, membership blocks j g := by
    have eq : (F ∩ union) ∩ blocks j = F ∩ blocks j := by
      ext g
      simp only [Finset.mem_inter]
      constructor
      · rintro ⟨⟨hF, _⟩, hj⟩
        exact ⟨hF,hj⟩
      · rintro ⟨hF, hj⟩
        exact ⟨⟨hF,hu j hj⟩,hj⟩
    change (target j : ℝ) ≤ ∑ g ∈ F ∩ union, if g ∈ blocks j then (1 : ℝ) else 0
    rw [Finset.sum_ite_mem]
    simp only [Finset.sum_const, nsmul_eq_mul, mul_one]
    rw [eq]
    exact_mod_cast witnesses j
  have h := rounded_failure_count (membership blocks) weight (fun j => target j) (F ∩ union) hw hcap
  unfold bound at h
  have he : (∑ g, max 0 (load (membership blocks) weight g - 1)) = 0 := by
    apply Finset.sum_eq_zero
    intro g _
    exact max_eq_left (sub_nonpos.mpr (hl g))
  rwa [he,sub_zero] at h

end Integral

end KAM.OverlappingGroupCertificates
