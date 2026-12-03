import OffsetSigns
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.NormNum

namespace KAM.RadialSignIdentifiability

noncomputable def logistic (s : ℝ) : ℝ := Real.exp s / (1 + Real.exp s)

theorem logistic_lt_one_and_positive (s : ℝ) : 0 < logistic s ∧ logistic s < 1 := by
  unfold logistic
  have pos : 0 < 1 + Real.exp s := by positivity
  exact ⟨div_pos (Real.exp_pos s) pos, (div_lt_one pos).2 (by linarith)⟩

theorem logistic_strict_mono : StrictMono logistic := by
  intro a b h
  unfold logistic
  have aPos : 0 < 1+Real.exp a := by positivity
  have bPos : 0 < 1+Real.exp b := by positivity
  apply (div_lt_div_iff₀ aPos bPos).2
  have he := Real.exp_lt_exp.mpr h
  nlinarith only [he]

theorem logistic_stable_positive_branch (s : ℝ) :
    logistic s = 1 / (1+Real.exp (-s)) := by
  have hs := (Real.exp_pos s).ne'
  have ha : 0 < 1+Real.exp s := by positivity
  have hb : 0 < 1+Real.exp (-s) := by positivity
  unfold logistic
  apply (div_eq_div_iff ha.ne' hb.ne').2
  rw [Real.exp_neg, mul_add, mul_one, mul_inv_cancel₀ hs]
  ring

theorem logistic_logit_inverse (q : ℝ) (h0 : 0 < q) (h1 : q < 1) :
    logistic (Real.log (q/(1-q))) = q := by
  have h : 0 < 1-q := by linarith
  unfold logistic
  rw [Real.exp_log (div_pos h0 h)]
  have hp : 0 < 1+q/(1-q) := by positivity
  apply (div_eq_iff hp.ne').2
  field_simp
  ring

theorem logistic_gap_stable (a b : ℝ) :
    logistic b - logistic a = (1-Real.exp (a-b)) * logistic (-a) * logistic b := by
  have h0 : 0 < Real.exp a := Real.exp_pos a
  have h1 : 0 < Real.exp b := Real.exp_pos b
  have ha : 0 < 1+Real.exp a := by positivity
  have hb : 0 < 1+Real.exp b := by positivity
  rw [logistic_stable_positive_branch (-a),neg_neg]
  simp only [logistic,Real.exp_sub]
  field_simp
  ring

noncomputable def heldMass (ZX ZY α : ℝ) : ℝ :=
  Real.exp α * ZX / (Real.exp α * ZX + ZY)

theorem held_mass_is_logistic (ZX ZY α : ℝ) (hX : 0 < ZX) (hY : 0 < ZY) :
    heldMass ZX ZY α = logistic (α+Real.log (ZX/ZY)) := by
  unfold heldMass logistic
  rw [Real.exp_add,Real.exp_log (div_pos hX hY)]
  have hp : 0 < Real.exp α * ZX := mul_pos (Real.exp_pos _) hX
  have hden : Real.exp α * ZX + ZY ≠ 0 := (add_pos hp hY).ne'
  have hden' : 1 + Real.exp α * (ZX/ZY) ≠ 0 := (by positivity : 0 < 1+Real.exp α*(ZX/ZY)).ne'
  apply (div_eq_div_iff hden hden').2
  field_simp
  ring

theorem held_mass_strict_mono (ZX ZY : ℝ) (hX : 0 < ZX) (hY : 0 < ZY) :
    StrictMono (heldMass ZX ZY) := by
  intro a b h
  rw [held_mass_is_logistic ZX ZY a hX hY,held_mass_is_logistic ZX ZY b hX hY]
  exact logistic_strict_mono (add_lt_add_right h _)

theorem held_mass_open_unit (ZX ZY α : ℝ) (hX : 0 < ZX) (hY : 0 < ZY) :
    heldMass ZX ZY α ∈ Set.Ioo (0:ℝ) 1 := by
  rw [held_mass_is_logistic ZX ZY α hX hY]
  exact logistic_lt_one_and_positive _

theorem held_mass_every_interior_value (ZX ZY q : ℝ) (hX : 0 < ZX) (hY : 0 < ZY)
    (hq : q ∈ Set.Ioo (0:ℝ) 1) :
    heldMass ZX ZY (Real.log (q/(1-q))-Real.log (ZX/ZY)) = q := by
  rw [held_mass_is_logistic _ _ _ hX hY, sub_add_cancel]
  exact logistic_logit_inverse q hq.1 hq.2

noncomputable def lowerMass (ZX ZY : ℝ) (l : Option ℝ) : ℝ :=
  l.elim 0 (heldMass ZX ZY)

noncomputable def upperMass (ZX ZY : ℝ) (u : Option ℝ) : ℝ :=
  u.elim 1 (heldMass ZX ZY)

private theorem lower_mass_test (ZX ZY α : ℝ) (hX : 0 < ZX) (hY : 0 < ZY) (l : Option ℝ) :
    lowerTest l α ↔ lowerMass ZX ZY l < heldMass ZX ZY α := by
  cases l with
  | none => simpa only [lowerTest,lowerMass,Option.elim, true_iff] using (held_mass_open_unit ZX ZY α hX hY).1
  | some x => exact (held_mass_strict_mono ZX ZY hX hY).lt_iff_lt.symm

private theorem upper_mass_test (ZX ZY α : ℝ) (hX : 0 < ZX) (hY : 0 < ZY) (u : Option ℝ) :
    upperTest u α ↔ heldMass ZX ZY α < upperMass ZX ZY u := by
  cases u with
  | none => simpa only [upperTest,upperMass,Option.elim, true_iff] using (held_mass_open_unit ZX ZY α hX hY).2
  | some x => exact (held_mass_strict_mono ZX ZY hX hY).lt_iff_lt.symm

private theorem completed_lower_nonneg (ZX ZY : ℝ) (hX : 0 < ZX) (hY : 0 < ZY) (l : Option ℝ) :
    0 ≤ lowerMass ZX ZY l := by
  cases l with
  | none => exact le_rfl
  | some a => exact (held_mass_open_unit ZX ZY a hX hY).1.le

private theorem completed_upper_le_one (ZX ZY : ℝ) (hX : 0 < ZX) (hY : 0 < ZY) (u : Option ℝ) :
    upperMass ZX ZY u ≤ 1 := by
  cases u with
  | none => exact le_rfl
  | some a => exact (held_mass_open_unit ZX ZY a hX hY).2.le

theorem exact_held_mass_image (ZX ZY : ℝ) (hX : 0 < ZX) (hY : 0 < ZY) (l u : Option ℝ) :
    heldMass ZX ZY '' openVersion l u =
      Set.Ioo (lowerMass ZX ZY l) (upperMass ZX ZY u) := by
  ext q
  constructor
  · rintro ⟨α,h,rfl⟩
    exact ⟨(lower_mass_test _ _ _ hX hY _).1 h.1,(upper_mass_test _ _ _ hX hY _).1 h.2⟩
  · intro h
    have interior : q ∈ Set.Ioo (0:ℝ) 1 :=
      ⟨(completed_lower_nonneg _ _ hX hY l).trans_lt h.1,
        h.2.trans_le (completed_upper_le_one _ _ hX hY u)⟩
    let α := Real.log (q/(1-q))-Real.log (ZX/ZY)
    have e : heldMass ZX ZY α = q := held_mass_every_interior_value _ _ _ hX hY interior
    refine ⟨α,⟨(lower_mass_test _ _ _ hX hY l).2 ?_,(upper_mass_test _ _ _ hX hY u).2 ?_⟩,e⟩
    · rw [e]
      exact h.1
    · rw [e]
      exact h.2

theorem finite_held_mass_width_stable (ZX ZY l u : ℝ) (hX : 0 < ZX) (hY : 0 < ZY) :
    heldMass ZX ZY u - heldMass ZX ZY l =
      (1-Real.exp (l-u)) * logistic (-(l+Real.log (ZX/ZY))) * logistic (u+Real.log (ZX/ZY)) := by
  rw [held_mass_is_logistic _ _ _ hX hY,held_mass_is_logistic _ _ _ hX hY,logistic_gap_stable]
  rw [add_sub_add_right_eq_sub]

end KAM.RadialSignIdentifiability
