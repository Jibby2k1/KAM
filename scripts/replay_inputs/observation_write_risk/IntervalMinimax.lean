import FiniteObservation
import Mathlib.Topology.Instances.Real.Lemmas

namespace KAM.ObservationWriteRisk

variable {V W O : Type*}
variable [NormedAddCommGroup V] [NormedSpace ℝ V]

noncomputable def twoPointMidpoint (left right : V) : V := (1/2 : ℝ) • (left+right)

omit [NormedSpace ℝ V] in
theorem two_target_max_loss_lower (left right guess : V) :
    ‖left-right‖^2/4 ≤ max (‖left-guess‖^2) (‖right-guess‖^2) := by
  have triangle : ‖left-right‖ ≤ ‖left-guess‖+‖right-guess‖ := by
    calc
      _ = ‖(left-guess)+(guess-right)‖ := by rw [sub_add_sub_cancel]
      _ ≤ ‖left-guess‖+‖guess-right‖ := norm_add_le _ _
      _ = _ := by rw [norm_sub_rev guess right]
  rcases le_total ‖left-guess‖ ‖right-guess‖ with h | h
  · rw [max_eq_right ((sq_le_sq₀ (norm_nonneg _) (norm_nonneg _)).2 h)]
    have half : ‖left-right‖/2 ≤ ‖right-guess‖ := by linarith only [triangle,h]
    have sq := (sq_le_sq₀ (div_nonneg (norm_nonneg _) (by norm_num)) (norm_nonneg _)).2 half
    nlinarith only [sq]
  · rw [max_eq_left ((sq_le_sq₀ (norm_nonneg _) (norm_nonneg _)).2 h)]
    have half : ‖left-right‖/2 ≤ ‖left-guess‖ := by linarith only [triangle,h]
    have sq := (sq_le_sq₀ (div_nonneg (norm_nonneg _) (by norm_num)) (norm_nonneg _)).2 half
    nlinarith only [sq]

theorem two_target_midpoint_attains (left right : V) :
    max (‖left-twoPointMidpoint left right‖^2) (‖right-twoPointMidpoint left right‖^2) =
      ‖left-right‖^2/4 := by
  have a : left-twoPointMidpoint left right = (1/2 : ℝ) • (left-right) := by
    unfold twoPointMidpoint
    module
  have b : right-twoPointMidpoint left right = (1/2 : ℝ) • (right-left) := by
    unfold twoPointMidpoint
    module
  rw [a,b,norm_smul,norm_smul,norm_sub_rev right left,Real.norm_of_nonneg (by norm_num : (0:ℝ) ≤ 1/2),
    max_self]
  ring

omit [NormedSpace ℝ V] in
theorem same_observation_two_world_minimax (observe : W → O) (target : W → V) (guess : O → V)
    (first second : W) (same : observe first = observe second) :
    ‖target first-target second‖^2/4 ≤
      max (‖target first-guess (observe first)‖^2) (‖target second-guess (observe second)‖^2) := by
  rw [same]
  exact two_target_max_loss_lower _ _ _

theorem closed_interval_worst_case_exact (lo hi guess cap : ℝ) (ordered : lo ≤ hi) :
    (∀ t ∈ Set.Icc lo hi, (guess-t)^2 ≤ cap) ↔
      max ((guess-lo)^2) ((guess-hi)^2) ≤ cap := by
  constructor
  · intro h
    exact max_le (h lo ⟨le_rfl,ordered⟩) (h hi ⟨ordered,le_rfl⟩)
  · intro h t ht
    let R := max |guess-lo| |guess-hi|
    have rnonneg : 0 ≤ R := (abs_nonneg _).trans (le_max_left _ _)
    have ht' : |guess-t| ≤ R := abs_le.mpr ⟨
      calc
        -R ≤ -|guess-hi| := neg_le_neg (le_max_right _ _)
        _ ≤ guess-hi := neg_abs_le _
        _ ≤ guess-t := sub_le_sub_left ht.2 _,
      calc
        guess-t ≤ guess-lo := sub_le_sub_left ht.1 _
        _ ≤ |guess-lo| := le_abs_self _
        _ ≤ R := le_max_left _ _⟩
    have square := (sq_le_sq₀ (abs_nonneg _) rnonneg).2 ht'
    rw [sq_abs] at square
    have capR : R^2 ≤ cap := by
      unfold R
      rcases le_total |guess-lo| |guess-hi| with hr | hr
      · rw [max_eq_right hr,sq_abs]
        exact (le_max_right _ _).trans h
      · rw [max_eq_left hr,sq_abs]
        exact (le_max_left _ _).trans h
    exact square.trans capR

theorem open_interval_worst_case_exact (lo hi guess cap : ℝ) (ordered : lo < hi) :
    (∀ t ∈ Set.Ioo lo hi, (guess-t)^2 ≤ cap) ↔
      max ((guess-lo)^2) ((guess-hi)^2) ≤ cap := by
  constructor
  · intro h
    apply (closed_interval_worst_case_exact lo hi guess cap ordered.le).mp
    have closed : IsClosed {t : ℝ | (guess-t)^2 ≤ cap} :=
      isClosed_le ((continuous_const.sub continuous_id).pow 2) continuous_const
    have contained := closure_minimal (show Set.Ioo lo hi ⊆ {t : ℝ | (guess-t)^2 ≤ cap} from h) closed
    rw [closure_Ioo ordered.ne] at contained
    exact contained
  · intro h t ht
    exact (closed_interval_worst_case_exact lo hi guess cap ordered.le).mpr h t
      (Set.Ioo_subset_Icc_self ht)

/-- The least possible uniform squared error on the open interval is squared half-width. -/
theorem open_interval_minimax (lo hi : ℝ) (ordered : lo < hi) :
    IsLeast {cap : ℝ | ∃ guess : ℝ, ∀ t ∈ Set.Ioo lo hi, (guess-t)^2 ≤ cap}
      ((hi-lo)^2/4) := by
  constructor
  · refine ⟨(lo+hi)/2,(open_interval_worst_case_exact _ _ _ _ ordered).mpr ?_⟩
    exact max_le (by ring_nf; exact le_rfl) (by ring_nf; exact le_rfl)
  · rintro cap ⟨guess,h⟩
    have bound := (open_interval_worst_case_exact _ _ _ _ ordered).mp h
    have endpoints := two_target_max_loss_lower lo hi guess
    simp only [Real.norm_eq_abs,sq_abs] at endpoints
    have changeOrient : (hi-lo)^2/4 ≤ max ((guess-lo)^2) ((guess-hi)^2) := by
      convert endpoints using 1 <;> ring_nf
    exact changeOrient.trans bound

theorem open_interval_minimax_unique_midpoint (lo hi guess : ℝ) (ordered : lo < hi) :
    (∀ t ∈ Set.Ioo lo hi, (guess-t)^2 ≤ (hi-lo)^2/4) ↔ guess = (lo+hi)/2 := by
  rw [open_interval_worst_case_exact _ _ _ _ ordered]
  constructor
  · intro h
    have rnonneg : 0 ≤ (hi-lo)/2 := by linarith only [ordered]
    have left : |guess-lo| ≤ (hi-lo)/2 := by
      apply (sq_le_sq₀ (abs_nonneg _) rnonneg).mp
      rw [sq_abs,div_pow]
      norm_num
      exact (le_max_left _ _).trans h
    have right : |guess-hi| ≤ (hi-lo)/2 := by
      apply (sq_le_sq₀ (abs_nonneg _) rnonneg).mp
      rw [sq_abs,div_pow]
      norm_num
      exact (le_max_right _ _).trans h
    linarith only [(abs_le.mp left).2,(abs_le.mp right).1]
  · rintro rfl
    exact max_le (by ring_nf; exact le_rfl) (by ring_nf; exact le_rfl)

/-- With open endpoints every individual midpoint error is strictly below the sharp supremum. -/
theorem open_interval_midpoint_no_endpoint_maximum (lo hi target : ℝ)
    (interior : target ∈ Set.Ioo lo hi) : ((lo+hi)/2-target)^2 < (hi-lo)^2/4 := by
  have h : |(lo+hi)/2-target| < (hi-lo)/2 :=
    abs_lt.mpr ⟨by linarith only [interior.2],by linarith only [interior.1]⟩
  have sq := (sq_lt_sq₀ (abs_nonneg _) (le_of_lt ((abs_nonneg _).trans_lt h))).2 h
  rwa [sq_abs,div_pow,show (2:ℝ)^2 = 4 by norm_num] at sq

end KAM.ObservationWriteRisk
