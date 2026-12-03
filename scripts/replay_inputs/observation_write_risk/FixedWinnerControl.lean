import IntervalMinimax
import OffsetWorlds

namespace KAM.ObservationWriteRisk

open KAM.RadialSignIdentifiability

noncomputable def fixedWinnerWorld (i : Bool) : ℝ := if i then worldPlus else worldMinus

noncomputable def fixedWinnerWrite (i : Bool) : ℝ :=
  mix (1:ℝ) 0 (heldMass 4 1 (fixedWinnerWorld i))

def fixedWinnerObservation (_ : Bool) : Unit := ()

noncomputable def equalWorldWeight (_ : Bool) : ℝ := 1/2

theorem fixed_winner_world_attestation :
    (∀ i, observesBoth (fixedWinnerWorld i) ∧ fitsStrict ⟨Real.log 4,0,true,false⟩ (fixedWinnerWorld i)) ∧
    fixedWinnerWrite false = 2/3 ∧ fixedWinnerWrite true = 8/9 := by
  have old := fixture_preserved_held_order_and_distinct_writes
  refine ⟨?_, old.2.2.1, old.2.2.2⟩
  intro i
  cases i
  · exact ⟨fixture_worlds_match_all_observed_signs.1,old.1⟩
  · exact ⟨fixture_worlds_match_all_observed_signs.2,old.2.1⟩

private theorem conditional_fixture_mean :
    conditionalMean equalWorldWeight fixedWinnerWrite fixedWinnerObservation () = (7/9 : ℝ) := by
  norm_num [conditionalMean,cellMean,cellMass,observationCell,fixedWinnerObservation,equalWorldWeight,
    fixed_winner_world_attestation.2.1,fixed_winner_world_attestation.2.2,smul_eq_mul]

theorem fixed_winner_pair_loss (guess : Unit → ℝ) :
    squaredRisk equalWorldWeight fixedWinnerWrite (guess ∘ fixedWinnerObservation) =
      1/81 + (guess ()-7/9)^2 := by
  have a := fixed_winner_world_attestation.2.1
  have b := fixed_winner_world_attestation.2.2
  simp only [squaredRisk,Fintype.sum_bool,Function.comp_apply,fixedWinnerObservation,equalWorldWeight,
    a,b,Real.norm_eq_abs,sq_abs]
  ring

theorem fixed_winner_pair_optimal_mean_and_risk :
    conditionalMean equalWorldWeight fixedWinnerWrite fixedWinnerObservation () = 7/9 ∧
    squaredRisk equalWorldWeight fixedWinnerWrite
      (conditionalMean equalWorldWeight fixedWinnerWrite fixedWinnerObservation ∘ fixedWinnerObservation) =
      1/81 := by
  refine ⟨conditional_fixture_mean,?_⟩
  rw [fixed_winner_pair_loss,conditional_fixture_mean]
  norm_num

theorem fixed_winner_pair_minimax_risk (guess : Unit → ℝ) :
    1/81 ≤ max ((guess ()-fixedWinnerWrite false)^2) ((guess ()-fixedWinnerWrite true)^2) ∧
      max (((7/9 : ℝ)-fixedWinnerWrite false)^2) (((7/9 : ℝ)-fixedWinnerWrite true)^2) =
        1/81 := by
  constructor
  · have bound := same_observation_two_world_minimax fixedWinnerObservation fixedWinnerWrite guess false true rfl
    rw [fixed_winner_world_attestation.2.1,fixed_winner_world_attestation.2.2] at bound ⊢
    simp only [fixedWinnerObservation,Real.norm_eq_abs,sq_abs] at bound
    convert bound using 1 <;> ring_nf
  · norm_num [fixed_winner_world_attestation.2.1,fixed_winner_world_attestation.2.2]

private theorem e705_held_group_image :
    heldMass 4 1 '' {α | observesBoth α} = Set.Ioo (1/2 : ℝ) (16/17 : ℝ) := by
  have source : {α | observesBoth α} = openVersion (some (-Real.log 4)) (some (Real.log 4)) := by
    ext α
    exact fixture_observations_give_two_sided_bounds α
  rw [source,exact_held_mass_image 4 1 (by norm_num) (by norm_num)]
  have hlow : Real.exp (-Real.log 4) = 1/4 := by
    rw [Real.exp_neg,Real.exp_log (by norm_num : (0:ℝ) < 4)]
    norm_num
  have hhigh : Real.exp (Real.log 4) = 4 := Real.exp_log (by norm_num)
  norm_num [lowerMass,upperMass,heldMass,hlow,hhigh]

theorem fixed_winner_exact_open_write_interval :
    (fun α => mix (1:ℝ) 0 (heldMass 4 1 α)) '' {α | observesBoth α} =
      Set.Ioo (1/2 : ℝ) (16/17 : ℝ) := by
  have mixId (q : ℝ) : mix (1:ℝ) 0 q = q := by simp [mix,smul_eq_mul]
  simp_rw [mixId]
  exact e705_held_group_image

theorem fixed_winner_open_minimax_risk :
    IsLeast {cap : ℝ | ∃ guess : ℝ, ∀ α, observesBoth α →
      (guess-mix (1:ℝ) 0 (heldMass 4 1 α))^2 ≤ cap} (225/4624 : ℝ) ∧
    (∀ guess : ℝ, (∀ α, observesBoth α → (guess-mix (1:ℝ) 0 (heldMass 4 1 α))^2 ≤ 225/4624) ↔
      guess = 49/68) := by
  have scope (guess cap : ℝ) :
      (∀ α, observesBoth α → (guess-mix (1:ℝ) 0 (heldMass 4 1 α))^2 ≤ cap) ↔
        ∀ q ∈ Set.Ioo (1/2 : ℝ) (16/17 : ℝ), (guess-q)^2 ≤ cap := by
    rw [← fixed_winner_exact_open_write_interval]
    constructor
    · rintro h q ⟨α,hα,rfl⟩
      exact h α hα
    · intro h α hα
      exact h _ ⟨α,hα,rfl⟩
  have equality : ((16/17 : ℝ)-1/2)^2/4 = 225/4624 := by norm_num
  have midpoint : ((1/2 : ℝ)+16/17)/2 = 49/68 := by norm_num
  constructor
  · simp_rw [scope]
    rw [← equality]
    exact open_interval_minimax _ _ (by norm_num)
  · intro guess
    rw [scope,← equality,← midpoint]
    exact open_interval_minimax_unique_midpoint _ _ _ (by norm_num)

end KAM.ObservationWriteRisk
