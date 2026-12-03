import HeldWrite

namespace KAM.RadialSignIdentifiability

noncomputable def worldMinus : ℝ := -Real.log 2
noncomputable def worldPlus : ℝ := Real.log 2

theorem world_offsets_opposite : worldMinus < 0 ∧ 0 < worldPlus := by
  have hp := Real.log_pos (show (1:ℝ) < 2 by norm_num)
  unfold worldMinus worldPlus
  exact ⟨neg_neg_of_pos hp,hp⟩

theorem exact_world_exponentials : Real.exp worldMinus = 1/2 ∧ Real.exp worldPlus = 2 := by
  unfold worldMinus worldPlus
  rw [Real.exp_neg,Real.exp_log (by norm_num : (0:ℝ) < 2)]
  exact ⟨by norm_num,rfl⟩

def observesBoth (α : ℝ) : Prop :=
  fitsStrict ⟨Real.log 4,0,true,false⟩ α ∧ fitsStrict ⟨Real.log 4,0,false,true⟩ α

theorem fixture_observations_give_two_sided_bounds (α : ℝ) :
    observesBoth α ↔ -Real.log 4 < α ∧ α < Real.log 4 := by
  simp only [observesBoth,observed_cross_x_winner,observed_cross_y_winner,zero_sub,sub_zero]

theorem fixture_worlds_match_all_observed_signs : observesBoth worldMinus ∧ observesBoth worldPlus := by
  have hlow : Real.exp (-Real.log 4) = 1/4 := by
    rw [Real.exp_neg,Real.exp_log (by norm_num : (0 : ℝ) < 4)]
    norm_num
  have hhigh : Real.exp (Real.log 4) = 4 := Real.exp_log (by norm_num)
  rcases exact_world_exponentials with ⟨hm,hp⟩
  rw [fixture_observations_give_two_sided_bounds,fixture_observations_give_two_sided_bounds]
  refine ⟨⟨?_,?_⟩,⟨?_,?_⟩⟩
  · apply Real.exp_lt_exp.mp
    rw [hlow,hm]
    norm_num
  · apply Real.exp_lt_exp.mp
    rw [hm,hhigh]
    norm_num
  · apply Real.exp_lt_exp.mp
    rw [hlow,hp]
    norm_num
  · apply Real.exp_lt_exp.mp
    rw [hp,hhigh]
    norm_num

/-- Even the held winner remains fixed when its baseline odds are four to one. -/
theorem fixture_preserved_held_order_and_distinct_writes :
    fitsStrict ⟨Real.log 4,0,true,false⟩ worldMinus ∧
    fitsStrict ⟨Real.log 4,0,true,false⟩ worldPlus ∧
    mix (1:ℝ) 0 (heldMass 4 1 worldMinus) = 2/3 ∧
    mix (1:ℝ) 0 (heldMass 4 1 worldPlus) = 8/9 := by
  have hm := fixture_worlds_match_all_observed_signs.1.1
  have hp := fixture_worlds_match_all_observed_signs.2.1
  refine ⟨hm,hp,?_⟩
  norm_num [mix,smul_eq_mul,heldMass,exact_world_exponentials.1,exact_world_exponentials.2]

theorem fixture_held_order_can_also_reverse :
    fitsStrict ⟨0,0,false,true⟩ worldMinus ∧ fitsStrict ⟨0,0,true,false⟩ worldPlus ∧
    heldMass 1 1 worldMinus = 1/3 ∧ heldMass 1 1 worldPlus = 2/3 := by
  refine ⟨(observed_cross_y_winner 0 0 _).2 (by simpa only [sub_self] using world_offsets_opposite.1),
    (observed_cross_x_winner 0 0 _).2 (by simpa only [sub_self] using world_offsets_opposite.2),?_⟩
  norm_num [heldMass,exact_world_exponentials.1,exact_world_exponentials.2]

theorem fixture_exact_held_uncertainty :
    heldMass 1 1 '' {α | observesBoth α} = Set.Ioo (1/5 : ℝ) (4/5 : ℝ) := by
  have hVersion : {α | observesBoth α} = openVersion (some (-Real.log 4)) (some (Real.log 4)) := by
    ext α
    exact fixture_observations_give_two_sided_bounds α
  rw [hVersion,exact_held_mass_image 1 1 (by norm_num) (by norm_num)]
  have hlow : Real.exp (-Real.log 4) = 1/4 := by
    rw [Real.exp_neg,Real.exp_log (by norm_num : (0 : ℝ) < 4)]
    norm_num
  have hhigh : Real.exp (Real.log 4) = 4 := Real.exp_log (by norm_num)
  norm_num [lowerMass,upperMass,heldMass,hlow,hhigh]

end KAM.RadialSignIdentifiability
