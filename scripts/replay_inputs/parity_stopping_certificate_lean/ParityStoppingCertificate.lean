import CyclicChoicePooling
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Sharp, inference-visible certificates for completing unseen layouts. -/

namespace KAM.ParityStoppingCertificate

open KAM.CyclicChoicePooling (canonicalWinner strictWinner center)
open scoped BigOperators

noncomputable section

def gap {C : Type*} (score : C → ℝ) (winner rival : C) : ℝ := score winner - score rival

def admitted {C : Type*} (budget error : C → ℝ) : Prop := ∀ c, |error c| ≤ budget c

def finished {C : Type*} (proxy : C → ℝ) (sharedShift : ℝ) (error : C → ℝ) (c : C) : ℝ :=
  proxy c + sharedShift + error c

theorem common_shift_cancels_in_completed_gap {C : Type*}
    (proxy error : C → ℝ) (sharedShift : ℝ) (w r : C) :
    gap (finished proxy sharedShift error) w r = gap proxy w r + error w - error r := by
  unfold gap finished
  ring

theorem strict_iff_positive_gaps {C : Type*} (score : C → ℝ) (w : C) :
    strictWinner score w ↔ ∀ r ≠ w, 0 < gap score w r := by
  simp only [strictWinner, gap, sub_pos]

theorem canonical_iff_ordered_gaps {C : Type*} [LinearOrder C] (score : C → ℝ) (w : C) :
    canonicalWinner score w ↔
      ∀ r ≠ w, if w < r then 0 ≤ gap score w r else 0 < gap score w r := by
  constructor
  · intro best r rival
    by_cases later : w < r
    · rw [if_pos later]
      exact sub_nonneg.mpr (le_iff_lt_or_eq.mpr (by simpa [later] using best r rival))
    · rw [if_neg later]
      exact sub_pos.mpr (by simpa [later] using best r rival)
  · intro best r rival
    by_cases later : w < r
    · have h := best r rival
      rw [if_pos later] at h
      simpa [later] using le_iff_lt_or_eq.mp (sub_nonneg.mp h)
    · have h := best r rival
      rw [if_neg later] at h
      exact Or.inl (sub_pos.mp h)

theorem completed_gap_lower {C : Type*} (proxy budget error : C → ℝ) (sharedShift : ℝ)
    (h : admitted budget error) (w r : C) :
    gap proxy w r - (budget w + budget r) ≤ gap (finished proxy sharedShift error) w r := by
  rw [common_shift_cancels_in_completed_gap]
  have low := (abs_le.mp (h w)).1
  have high := (abs_le.mp (h r)).2
  linarith only [low, high]

noncomputable def adverse {C : Type*} (budget : C → ℝ) (w c : C) : ℝ := by
  classical
  exact if c = w then -budget c else budget c

theorem adverse_is_admitted {C : Type*} (budget : C → ℝ) (w : C)
    (nonneg : ∀ c, 0 ≤ budget c) : admitted budget (adverse budget w) := by
  classical
  intro c
  by_cases h : c = w
  · subst c
    simp [adverse, abs_of_nonneg (nonneg w)]
  · simp [adverse, h, abs_of_nonneg (nonneg c)]

/-- A single admissible perturbation attains every adverse winner margin
simultaneously. This uses the independently realizable coordinate box. -/
theorem adverse_attains_all_lower_gaps {C : Type*} (proxy budget : C → ℝ)
    (sharedShift : ℝ) (w r : C) (opponent : r ≠ w) :
    gap (finished proxy sharedShift (adverse budget w)) w r =
      gap proxy w r - (budget w + budget r) := by
  classical
  rw [common_shift_cancels_in_completed_gap]
  simp only [adverse, if_true, if_neg opponent]
  ring

theorem strict_stop_iff_worst_case_margin {C : Type*} (proxy budget : C → ℝ)
    (sharedShift : ℝ) (w : C) (nonneg : ∀ c, 0 ≤ budget c) :
    (∀ error, admitted budget error → strictWinner (finished proxy sharedShift error) w) ↔
      ∀ r ≠ w, budget w + budget r < gap proxy w r := by
  constructor
  · intro robust r rival
    have poor := robust (adverse budget w) (adverse_is_admitted budget w nonneg)
    have atRival := (strict_iff_positive_gaps _ _).mp poor r rival
    rw [adverse_attains_all_lower_gaps proxy budget sharedShift w r rival] at atRival
    exact sub_pos.mp atRival
  · intro guard error bounded
    apply (strict_iff_positive_gaps _ _).mpr
    intro r rival
    exact (sub_pos.mpr (guard r rival)).trans_le
      (completed_gap_lower proxy budget error sharedShift bounded w r)

/-- Earliest-original canonical stopping is sharp. A bound-equality tie
is safe against a later candidate and unsafe against an earlier candidate. -/
theorem canonical_stop_iff_worst_case_margin {C : Type*} [LinearOrder C]
    (proxy budget : C → ℝ) (sharedShift : ℝ) (w : C) (nonneg : ∀ c, 0 ≤ budget c) :
    (∀ error, admitted budget error → canonicalWinner (finished proxy sharedShift error) w) ↔
      ∀ r ≠ w, if w < r then budget w + budget r ≤ gap proxy w r
        else budget w + budget r < gap proxy w r := by
  constructor
  · intro robust r rival
    have poor := robust (adverse budget w) (adverse_is_admitted budget w nonneg)
    have atRival := (canonical_iff_ordered_gaps _ _).mp poor r rival
    rw [adverse_attains_all_lower_gaps proxy budget sharedShift w r rival] at atRival
    by_cases later : w < r
    · rw [if_pos later] at atRival ⊢
      exact sub_nonneg.mp atRival
    · rw [if_neg later] at atRival ⊢
      exact sub_pos.mp atRival
  · intro guard error bounded
    apply (canonical_iff_ordered_gaps _ _).mpr
    intro r rival
    have lower := completed_gap_lower proxy budget error sharedShift bounded w r
    have margin := guard r rival
    by_cases later : w < r
    · rw [if_pos later] at margin ⊢
      exact (sub_nonneg.mpr margin).trans lower
    · rw [if_neg later] at margin ⊢
      exact (sub_pos.mpr margin).trans_le lower

theorem compose_admitted_errors {C : Type*} (b₁ b₂ error₁ error₂ : C → ℝ)
    (h₁ : admitted b₁ error₁) (h₂ : admitted b₂ error₂) :
    admitted (fun c => b₁ c + b₂ c) (fun c => error₁ c + error₂ c) := by
  intro c
  exact (abs_add_le (error₁ c) (error₂ c)).trans (add_le_add (h₁ c) (h₂ c))

theorem admitted_monotone {C : Type*} (oldBudget enlarged error : C → ℝ)
    (includes : ∀ c, oldBudget c ≤ enlarged c) (h : admitted oldBudget error) :
    admitted enlarged error := by
  intro c
  exact (h c).trans (includes c)

/-- Refinement may recenter the predicted scores. When the recentering
cost plus the new radius fits the old radius, no old guarantee is lost. -/
theorem canonical_stop_survives_bounded_recentering {C : Type*} [LinearOrder C]
    (proxy original smaller displacement : C → ℝ) (sharedShift : ℝ) (w : C)
    (respects : ∀ c, |displacement c| + smaller c ≤ original c)
    (safe : ∀ error, admitted original error → canonicalWinner (finished proxy sharedShift error) w)
    (error : C → ℝ) (h : admitted smaller error) :
    canonicalWinner (finished (fun c => proxy c + displacement c) sharedShift error) w := by
  have shift : admitted (fun c => |displacement c|) displacement := by intro c; exact le_rfl
  have combined := compose_admitted_errors (fun c => |displacement c|) smaller displacement error shift h
  have old := safe _ (admitted_monotone _ original _ respects combined)
  have scoreEq :
      finished (fun c => proxy c + displacement c) sharedShift error =
        finished proxy sharedShift (fun c => displacement c + error c) := by
    funext c
    unfold finished
    ring
  rwa [scoreEq]

def combinedBudget {V C : Type*} (unseen : Finset V) (weight : V → ℝ)
    (radius : V → C → ℝ) (c : C) : ℝ := ∑ v ∈ unseen, weight v * radius v c

def weightedError {V C : Type*} (unseen : Finset V) (weight : V → ℝ)
    (error : V → C → ℝ) (c : C) : ℝ := ∑ v ∈ unseen, weight v * error v c

theorem combined_budget_nonnegative {V C : Type*} (unseen : Finset V) (weight : V → ℝ)
    (radius : V → C → ℝ) (weightNonneg : ∀ v ∈ unseen, 0 ≤ weight v)
    (radiusNonneg : ∀ v ∈ unseen, ∀ c, 0 ≤ radius v c) (c : C) :
    0 ≤ combinedBudget unseen weight radius c := by
  exact Finset.sum_nonneg fun v hv => mul_nonneg (weightNonneg v hv) (radiusNonneg v hv c)

theorem weighted_error_inside_combined_box {V C : Type*} (unseen : Finset V) (weight : V → ℝ)
    (radius error : V → C → ℝ) (nonneg : ∀ v ∈ unseen, 0 ≤ weight v)
    (bounded : ∀ v ∈ unseen, admitted (radius v) (error v)) :
    admitted (combinedBudget unseen weight radius) (weightedError unseen weight error) := by
  intro c
  unfold combinedBudget weightedError
  calc
    |∑ v ∈ unseen, weight v * error v c| ≤
        ∑ v ∈ unseen, |weight v * error v c| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ v ∈ unseen, weight v * radius v c := by
      apply Finset.sum_le_sum
      intro v mem
      rw [abs_mul, abs_of_nonneg (nonneg v mem)]
      exact mul_le_mul_of_nonneg_left (bounded v mem c) (nonneg v mem)

theorem weighted_adverse_equals_combined_adverse {V C : Type*} (unseen : Finset V)
    (weight : V → ℝ) (radius : V → C → ℝ) (w : C) :
    weightedError unseen weight (fun v => adverse (radius v) w) =
      adverse (combinedBudget unseen weight radius) w := by
  classical
  funext c
  by_cases h : c = w
  · simp [weightedError, adverse, h, combinedBudget, mul_neg, Finset.sum_neg_distrib]
  · simp [weightedError, adverse, h, combinedBudget]

/-- Independent layout/candidate boxes realize the entire combined box.
A target coordinate is allocated proportionally to that coordinate's absolute
radii. The zero combined-budget case correctly realizes only zero. -/
theorem every_combined_error_is_realizable {V C : Type*} (unseen : Finset V)
    (weight : V → ℝ) (radius : V → C → ℝ) (desired : C → ℝ)
    (weightNonneg : ∀ v ∈ unseen, 0 ≤ weight v)
    (radiusNonneg : ∀ v ∈ unseen, ∀ c, 0 ≤ radius v c)
    (h : admitted (combinedBudget unseen weight radius) desired) :
    ∃ e : V → C → ℝ, (∀ v ∈ unseen, admitted (radius v) (e v)) ∧
      weightedError unseen weight e = desired := by
  let b := combinedBudget unseen weight radius
  let e : V → C → ℝ := fun v c => (desired c / b c) * radius v c
  refine ⟨e, ?_, ?_⟩
  · intro v mem c
    have bn := combined_budget_nonnegative unseen weight radius weightNonneg radiusNonneg c
    have rn := radiusNonneg v mem c
    change |(desired c / b c) * radius v c| ≤ radius v c
    rw [abs_mul, abs_of_nonneg rn]
    by_cases zero : b c = 0
    · simp [zero, rn]
    · have bp := lt_of_le_of_ne bn (Ne.symm zero)
      have scaled : |desired c / b c| ≤ 1 := by
        rw [abs_div, abs_of_nonneg bn, div_le_iff₀ bp, one_mul]
        exact h c
      exact (mul_le_mul_of_nonneg_right scaled rn).trans_eq (one_mul _)
  · funext c
    have equation : weightedError unseen weight e c = (desired c / b c) * b c := by
      unfold weightedError
      change ∑ v ∈ unseen, weight v * ((desired c / b c) * radius v c) = _
      unfold b combinedBudget
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl (fun v _ => by ring)
    rw [equation]
    by_cases zero : b c = 0
    · have absZero : |desired c| ≤ 0 := (h c).trans_eq zero
      have exactZero : desired c = 0 := abs_eq_zero.mp (le_antisymm absZero (abs_nonneg _))
      rw [exactZero, zero_div, zero_mul]
    · exact div_mul_cancel₀ _ zero

theorem combined_budget_erase {V C : Type*} [DecidableEq V] (unseen : Finset V)
    (weight : V → ℝ) (radius : V → C → ℝ) (v : V) (member : v ∈ unseen) (c : C) :
    combinedBudget (unseen.erase v) weight radius c + weight v * radius v c =
      combinedBudget unseen weight radius c := by
  exact Finset.sum_erase_add _ _ member

/-- On observing one layout, charge its weighted error against its old
budget, remove that budget from the remainder, and retain the certificate. -/
theorem canonical_stop_survives_observing_one_layout {V C : Type*} [DecidableEq V] [LinearOrder C]
    (unseen : Finset V) (weight : V → ℝ) (radius : V → C → ℝ)
    (v : V) (member : v ∈ unseen) (wv : 0 ≤ weight v)
    (proxy observedError : C → ℝ) (sharedShift : ℝ) (w : C)
    (observedFits : admitted (radius v) observedError)
    (prior : ∀ error, admitted (combinedBudget unseen weight radius) error →
      canonicalWinner (finished proxy sharedShift error) w)
    (restError : C → ℝ) (restFits : admitted (combinedBudget (unseen.erase v) weight radius) restError) :
    canonicalWinner (finished (fun c => proxy c + weight v * observedError c) sharedShift restError) w := by
  apply canonical_stop_survives_bounded_recentering proxy (combinedBudget unseen weight radius)
    (combinedBudget (unseen.erase v) weight radius) (fun c => weight v * observedError c) sharedShift w
    _ prior restError restFits
  intro c
  rw [abs_mul, abs_of_nonneg wv, add_comm, ← combined_budget_erase unseen weight radius v member c]
  exact add_le_add_left (mul_le_mul_of_nonneg_left (observedFits c) wv) _

/-- Exact affine score completion with arbitrary layout-common shifts.
The seen vector may already hold the weighted sum of all observed views. -/
theorem pooled_completion_formula {V C : Type*} (unseen : Finset V) (weight common : V → ℝ)
    (seen : C → ℝ) (predicted error : V → C → ℝ) (c : C) :
    seen c + (∑ v ∈ unseen, weight v * (predicted v c + common v + error v c)) =
      finished (fun d => seen d + ∑ v ∈ unseen, weight v * predicted v d)
        (∑ v ∈ unseen, weight v * common v) (weightedError unseen weight error) c := by
  simp only [finished, weightedError, mul_add, Finset.sum_add_distrib]
  ring

/-- Sharp completion guard for any set of unseen layouts, not just a whole
parity. Each independent layout box contributes its weight times its radius. -/
theorem canonical_partial_pooling_iff {V C : Type*} [LinearOrder C] (unseen : Finset V)
    (weight common : V → ℝ) (seen : C → ℝ) (predicted radius : V → C → ℝ) (w : C)
    (weightNonneg : ∀ v ∈ unseen, 0 ≤ weight v)
    (radiusNonneg : ∀ v ∈ unseen, ∀ c, 0 ≤ radius v c) :
    let proxy : C → ℝ := fun c => seen c + ∑ v ∈ unseen, weight v * predicted v c
    let budget := combinedBudget unseen weight radius
    (∀ error : V → C → ℝ, (∀ v ∈ unseen, admitted (radius v) (error v)) →
      canonicalWinner (fun c => seen c + ∑ v ∈ unseen, weight v * (predicted v c + common v + error v c)) w) ↔
        ∀ r ≠ w, if w < r then budget w + budget r ≤ gap proxy w r
          else budget w + budget r < gap proxy w r := by
  dsimp only
  let proxy : C → ℝ := fun c => seen c + ∑ v ∈ unseen, weight v * predicted v c
  let shift : ℝ := ∑ v ∈ unseen, weight v * common v
  let b := combinedBudget unseen weight radius
  have rebuild (error : V → C → ℝ) :
      (fun c => seen c + ∑ v ∈ unseen, weight v * (predicted v c + common v + error v c)) =
        finished proxy shift (weightedError unseen weight error) := by
    funext c
    exact pooled_completion_formula unseen weight common seen predicted error c
  have nonneg := combined_budget_nonnegative unseen weight radius weightNonneg radiusNonneg
  rw [← canonical_stop_iff_worst_case_margin proxy b shift w nonneg]
  constructor
  · intro good desired bounded
    obtain ⟨error, perView, realizes⟩ := every_combined_error_is_realizable unseen weight radius desired
      weightNonneg radiusNonneg bounded
    have chosen := good error perView
    simpa only [rebuild, realizes] using chosen
  · intro safe error bounded
    rw [rebuild]
    exact safe _ (weighted_error_inside_combined_box unseen weight radius error weightNonneg bounded)

/-- The strict version requires equality to be excluded for every rival. -/
theorem strict_partial_pooling_iff {V C : Type*} (unseen : Finset V)
    (weight common : V → ℝ) (seen : C → ℝ) (predicted radius : V → C → ℝ) (w : C)
    (weightNonneg : ∀ v ∈ unseen, 0 ≤ weight v)
    (radiusNonneg : ∀ v ∈ unseen, ∀ c, 0 ≤ radius v c) :
    let proxy : C → ℝ := fun c => seen c + ∑ v ∈ unseen, weight v * predicted v c
    let budget := combinedBudget unseen weight radius
    (∀ error : V → C → ℝ, (∀ v ∈ unseen, admitted (radius v) (error v)) →
      strictWinner (fun c => seen c + ∑ v ∈ unseen, weight v * (predicted v c + common v + error v c)) w) ↔
        ∀ r ≠ w, budget w + budget r < gap proxy w r := by
  dsimp only
  let proxy : C → ℝ := fun c => seen c + ∑ v ∈ unseen, weight v * predicted v c
  let shift : ℝ := ∑ v ∈ unseen, weight v * common v
  let b := combinedBudget unseen weight radius
  have rebuild (error : V → C → ℝ) :
      (fun c => seen c + ∑ v ∈ unseen, weight v * (predicted v c + common v + error v c)) =
        finished proxy shift (weightedError unseen weight error) := by
    funext c
    exact pooled_completion_formula unseen weight common seen predicted error c
  have nonneg := combined_budget_nonnegative unseen weight radius weightNonneg radiusNonneg
  rw [← strict_stop_iff_worst_case_margin proxy b shift w nonneg]
  constructor
  · intro good desired bounded
    obtain ⟨error, perView, realizes⟩ := every_combined_error_is_realizable unseen weight radius desired
      weightNonneg radiusNonneg bounded
    have chosen := good error perView
    simpa only [rebuild, realizes] using chosen
  · intro safe error bounded
    rw [rebuild]
    exact safe _ (weighted_error_inside_combined_box unseen weight radius error weightNonneg bounded)

theorem unseen_parity_margin_enters_at_half_weight {C : Type*}
    (seen guess hidden : C → ℝ) (w r : C) :
    gap (center seen hidden) w r =
      gap (center seen guess) w r + (gap hidden w r - gap guess w r) / 2 := by
  unfold gap center
  ring

/-- Direct unseen winner-versus-rival margin budgets enter the average
with half their value. This hypothesis need not be a coordinate box. -/
theorem unseen_parity_direct_margin_certificate {C : Type*} [LinearOrder C]
    (seen guess hidden : C → ℝ) (radius : C → ℝ) (w : C)
    (bounded : ∀ r ≠ w, |gap hidden w r - gap guess w r| ≤ radius r)
    (guard : ∀ r ≠ w, if w < r then radius r / 2 ≤ gap (center seen guess) w r
      else radius r / 2 < gap (center seen guess) w r) :
    canonicalWinner (center seen hidden) w := by
  apply (canonical_iff_ordered_gaps _ _).mpr
  intro r rival
  have low := (abs_le.mp (bounded r rival)).1
  have shift := unseen_parity_margin_enters_at_half_weight seen guess hidden w r
  have g := guard r rival
  by_cases later : w < r
  · rw [if_pos later] at g ⊢
    linarith only [low, shift, g]
  · rw [if_neg later] at g ⊢
    linarith only [low, shift, g]


/-- The direct half-weight guard is sharp when exactly the winner-to-rival
margins are bounded. Putting each rival at its allowed worst shift realizes
all those equalities at once. Extra rivalry constraints narrow this model. -/
theorem unseen_parity_direct_margin_guard_iff {C : Type*} [LinearOrder C]
    (seen guess : C → ℝ) (radius : C → ℝ) (w : C)
    (nonneg : ∀ r ≠ w, 0 ≤ radius r) :
    (∀ hidden : C → ℝ, (∀ r ≠ w, |gap hidden w r - gap guess w r| ≤ radius r) →
        canonicalWinner (center seen hidden) w) ↔
      ∀ r ≠ w, if w < r then radius r / 2 ≤ gap (center seen guess) w r
        else radius r / 2 < gap (center seen guess) w r := by
  constructor
  · intro good r rival
    let worst : C → ℝ := fun c => guess c + if c = w then 0 else radius c
    have adverseGap (j : C) (other : j ≠ w) :
        gap worst w j - gap guess w j = -radius j := by
      simp only [gap, worst, if_true, if_neg other]
      ring
    have inside (j : C) (other : j ≠ w) :
        |gap worst w j - gap guess w j| ≤ radius j := by
      rw [adverseGap j other, abs_neg, abs_of_nonneg (nonneg j other)]
    have result := (canonical_iff_ordered_gaps _ _).mp (good worst inside) r rival
    rw [unseen_parity_margin_enters_at_half_weight seen guess worst w r, adverseGap r rival] at result
    by_cases later : w < r
    · rw [if_pos later] at result ⊢
      linarith only [result]
    · rw [if_neg later] at result ⊢
      linarith only [result]
  · intro guard hidden bounded
    exact unseen_parity_direct_margin_certificate seen guess hidden radius w bounded guard

end

end KAM.ParityStoppingCertificate
