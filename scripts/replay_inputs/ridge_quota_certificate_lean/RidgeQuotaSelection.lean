import RidgeQuotaSpectral
import Mathlib.Data.Finset.Max

namespace KAM.RidgeQuotaSelection

open scoped BigOperators
open RidgeQuotaSpectral

variable {I J G : Type*}

private theorem sum_le_by_exchange [DecidableEq I] (q : I → ℝ) (a b : Finset I)
    (hcard : a.card = b.card)
    (horder : ∀ i ∈ a \ b, ∀ j ∈ b \ a, q i ≤ q j) :
    (∑ i ∈ a, q i) ≤ ∑ i ∈ b, q i := by
  by_cases h : (a \ b).Nonempty
  · obtain ⟨i, hi, hmax⟩ := Finset.exists_max_image (a \ b) q h
    have hab := Finset.card_sdiff_eq_card_sdiff_iff.mpr hcard
    have h1 := Finset.sum_le_sum (f := q) (g := fun _ => q i) hmax
    have h2 : (∑ _ ∈ b \ a, q i) ≤ ∑ j ∈ b \ a, q j :=
      Finset.sum_le_sum (horder i hi)
    rw [Finset.sum_const, hab, ← Finset.sum_const] at h1
    have h3 := sub_nonneg.mpr (h1.trans h2)
    rwa [Finset.sum_sdiff_sub_sum_sdiff, sub_nonneg] at h3
  · have hab := Finset.sdiff_eq_empty_iff_subset.mp (Finset.not_nonempty_iff_eq_empty.mp h)
    rw [Finset.eq_of_subset_of_card_le hab hcard.ge]

noncomputable def quotaMass [Fintype J] [Fintype G]
    (B : Matrix J I ℝ) (top : G → Finset I) : ℝ :=
  ∑ g, ∑ i ∈ top g, columnEnergy B i

theorem top_quota_mass_bounds_all [Fintype J] [Fintype G] [DecidableEq I] [DecidableEq G]
    (B : Matrix J I ℝ) (stratum : I → G) (quota : G → ℕ) (top : G → Finset I)
    (hsize : ∀ g, (top g).card = quota g)
    (htop : ∀ g i, stratum i = g → i ∉ top g → ∀ j ∈ top g,
      columnEnergy B i ≤ columnEnergy B j)
    (s : Finset I) (hs : ∀ g, (s.filter (fun i => stratum i = g)).card = quota g) :
    (∑ i ∈ s, columnEnergy B i) ≤ quotaMass B top := by
  rw [← Finset.sum_fiberwise s stratum (columnEnergy B)]
  apply Finset.sum_le_sum
  intro g _
  apply sum_le_by_exchange (columnEnergy B) _ _ ((hs g).trans (hsize g).symm)
  intro i hi j hj
  obtain ⟨hin, hout⟩ := Finset.mem_sdiff.mp hi
  exact htop g i (Finset.mem_filter.mp hin).2 hout j (Finset.mem_sdiff.mp hj).1

theorem quota_upper_certificate [Fintype I] [Fintype J] [Fintype G]
    [DecidableEq I] [DecidableEq G]
    (K : Matrix I I ℝ) (B : Matrix J I ℝ) (lam ell high : ℝ)
    (symm : K.IsSymm) (hlo : 0 < lam + ell) (hhi : 0 < lam + high)
    (bounds : ∀ x, ell * normSq x ≤ quad K x ∧ quad K x ≤ high * normSq x)
    (stratum : I → G) (quota : G → ℕ) (top : G → Finset I)
    (hsize : ∀ g, (top g).card = quota g)
    (htop : ∀ g i, stratum i = g → i ∉ top g → ∀ j ∈ top g,
      columnEnergy B i ≤ columnEnergy B j)
    (s : Finset I) (hs : ∀ g, (s.filter (fun i => stratum i = g)).card = quota g) :
    selectedGain K B s lam ≤ quotaMass B top / (lam + ell) := by
  apply (selected_trace_sandwich K B s lam ell high symm hlo hhi bounds).2.trans
  exact div_le_div_of_nonneg_right
    (top_quota_mass_bounds_all B stratum quota top hsize htop s hs) hlo.le

theorem top_quota_sets_realize_mass [Fintype J] [Fintype G] [DecidableEq I] [DecidableEq G]
    (B : Matrix J I ℝ) (stratum : I → G) (quota : G → ℕ) (top : G → Finset I)
    (hsize : ∀ g, (top g).card = quota g)
    (hmembership : ∀ g i, i ∈ top g → stratum i = g) :
    let s := Finset.univ.biUnion top
    (∀ g, (s.filter (fun i => stratum i = g)).card = quota g) ∧
      (∑ i ∈ s, columnEnergy B i) = quotaMass B top := by
  dsimp
  have hfilter (g : G) : (Finset.univ.biUnion top).filter (fun i => stratum i = g) = top g := by
    ext i
    simp only [Finset.mem_filter, Finset.mem_biUnion, Finset.mem_univ, true_and]
    constructor
    · rintro ⟨⟨j, hj⟩, hg⟩
      rw [← hg, hmembership j i hj]
      exact hj
    · intro h
      exact ⟨⟨g, h⟩, hmembership g i h⟩
  refine ⟨fun g => by rw [hfilter, hsize], ?_⟩
  rw [← Finset.sum_fiberwise (Finset.univ.biUnion top) stratum (columnEnergy B)]
  simp only [hfilter, quotaMass]

theorem top_quota_selection_lower [Fintype I] [Fintype J] [Fintype G]
    [DecidableEq I] [DecidableEq G]
    (K : Matrix I I ℝ) (B : Matrix J I ℝ) (lam ell high : ℝ)
    (symm : K.IsSymm) (hlo : 0 < lam + ell) (hhi : 0 < lam + high)
    (bounds : ∀ x, ell * normSq x ≤ quad K x ∧ quad K x ≤ high * normSq x)
    (stratum : I → G) (quota : G → ℕ) (top : G → Finset I)
    (hsize : ∀ g, (top g).card = quota g)
    (hmembership : ∀ g i, i ∈ top g → stratum i = g) :
    let s := Finset.univ.biUnion top
    (∀ g, (s.filter (fun i => stratum i = g)).card = quota g) ∧
      quotaMass B top / (lam + high) ≤ selectedGain K B s lam := by
  obtain ⟨hq, hm⟩ := top_quota_sets_realize_mass B stratum quota top hsize hmembership
  refine ⟨hq, ?_⟩
  rw [← hm]
  exact (selected_trace_sandwich K B _ lam ell high symm hlo hhi bounds).1

theorem improvement_below_target [Fintype J] [DecidableEq I]
    (K : Matrix I I ℝ) (B : Matrix J I ℝ) (reference s : Finset I)
    (lam ceiling target : ℝ)
    (hupper : selectedGain K B s lam ≤ ceiling)
    (hstop : ceiling - selectedGain K B reference lam < target) :
    selectedGain K B s lam - selectedGain K B reference lam < target :=
  (sub_le_sub_right hupper _).trans_lt hstop

end KAM.RidgeQuotaSelection
