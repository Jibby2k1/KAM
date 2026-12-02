import Mathlib.Algebra.BigOperators.Module
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.Module.LinearMap.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.NormNum

namespace KAM.AttentionKVInteraction

open scoped BigOperators

variable {J E : Type*} [AddCommGroup E] [Module ℝ E]

def read (sites : Finset J) (p : J → ℝ) (v : J → E) : E := ∑ j ∈ sites, p j • v j

def interaction (sites : Finset J) (p₀ p₁ : J → ℝ) (v₀ v₁ : J → E) : E :=
  (read sites p₁ v₁ - read sites p₁ v₀) - (read sites p₀ v₁ - read sites p₀ v₀)

theorem value_edit (sites : Finset J) (p : J → ℝ) (v₀ v₁ : J → E) :
    read sites p v₁ - read sites p v₀ = read sites p (fun j => v₁ j - v₀ j) := by
  simp only [read, ← Finset.sum_sub_distrib, smul_sub]

theorem key_edit (sites : Finset J) (p₀ p₁ : J → ℝ) (v : J → E) :
    read sites p₁ v - read sites p₀ v = read sites (fun j => p₁ j - p₀ j) v := by
  simp only [read, ← Finset.sum_sub_distrib, sub_smul]

theorem interaction_exact (sites : Finset J) (p₀ p₁ : J → ℝ) (v₀ v₁ : J → E) :
    interaction sites p₀ p₁ v₀ v₁ =
      read sites (fun j => p₁ j - p₀ j) (fun j => v₁ j - v₀ j) := by
  rw [interaction, value_edit, value_edit, key_edit]

theorem interaction_localizes (sites edits : Finset J) (included : edits ⊆ sites)
    (p₀ p₁ : J → ℝ) (v₀ v₁ : J → E)
    (off : ∀ j ∈ sites, j ∉ edits → v₁ j = v₀ j) :
    interaction sites p₀ p₁ v₀ v₁ =
      read edits (fun j => p₁ j - p₀ j) (fun j => v₁ j - v₀ j) := by
  rw [interaction_exact]
  unfold read
  symm
  apply Finset.sum_subset included
  intro j inside outside
  change (p₁ j - p₀ j) • (v₁ j - v₀ j) = 0
  rw [off j inside outside, sub_self, smul_zero]

theorem unchanged_weights_on_edited_slots (sites edits : Finset J) (included : edits ⊆ sites)
    (p₀ p₁ : J → ℝ) (v₀ v₁ : J → E)
    (off : ∀ j ∈ sites, j ∉ edits → v₁ j = v₀ j)
    (on : ∀ j ∈ edits, p₁ j = p₀ j) : interaction sites p₀ p₁ v₀ v₁ = 0 := by
  rw [interaction_localizes sites edits included p₀ p₁ v₀ v₁ off]
  unfold read
  apply Finset.sum_eq_zero
  intro j hj
  change (p₁ j - p₀ j) • (v₁ j - v₀ j) = 0
  rw [on j hj, sub_self, zero_smul]

theorem constant_dose_on_edited_slots (sites edits : Finset J) (included : edits ⊆ sites)
    (p₀ p₁ : J → ℝ) (v₀ v₁ : J → E) (dose : E)
    (off : ∀ j ∈ sites, j ∉ edits → v₁ j = v₀ j)
    (on : ∀ j ∈ edits, v₁ j - v₀ j = dose) :
    interaction sites p₀ p₁ v₀ v₁ = ((∑ j ∈ edits, p₁ j) - ∑ j ∈ edits, p₀ j) • dose := by
  classical
  have helper (s : Finset J) : (∑ j ∈ s, (p₁ j - p₀ j)) • dose = ∑ j ∈ s, (p₁ j - p₀ j) • dose := by
    induction s using Finset.induction_on with
    | empty => simp
    | @insert j rest fresh ih => simp only [Finset.sum_insert fresh, add_smul, ih]
  rw [interaction_localizes sites edits included p₀ p₁ v₀ v₁ off]
  unfold read
  calc
    _ = ∑ j ∈ edits, (p₁ j - p₀ j) • dose := by
      apply Finset.sum_congr rfl
      intro j hj
      change (p₁ j - p₀ j) • (v₁ j - v₀ j) = (p₁ j - p₀ j) • dose
      rw [on j hj]
    _ = _ := by rw [← helper edits, Finset.sum_sub_distrib]

theorem uniform_shift_has_no_interaction (sites : Finset J)
    (p₀ p₁ : J → ℝ) (v₀ v₁ : J → E) (dose : E)
    (same_mass : (∑ j ∈ sites, p₁ j) = ∑ j ∈ sites, p₀ j)
    (every : ∀ j ∈ sites, v₁ j - v₀ j = dose) : interaction sites p₀ p₁ v₀ v₁ = 0 := by
  rw [constant_dose_on_edited_slots sites sites (Finset.Subset.refl sites) p₀ p₁ v₀ v₁ dose
    (fun _ inside outside => False.elim (outside inside)) every, same_mass, sub_self, zero_smul]

theorem scalar_readout_bound (sites edits : Finset J) (included : edits ⊆ sites)
    (p₀ p₁ : J → ℝ) (v₀ v₁ : J → E) (ell : E →ₗ[ℝ] ℝ) (cap : ℝ)
    (off : ∀ j ∈ sites, j ∉ edits → v₁ j = v₀ j)
    (limited : ∀ j ∈ edits, |ell (v₁ j - v₀ j)| ≤ cap) :
    |ell (interaction sites p₀ p₁ v₀ v₁)| ≤ (∑ j ∈ edits, |p₁ j - p₀ j|) * cap := by
  rw [interaction_localizes sites edits included p₀ p₁ v₀ v₁ off]
  simp only [read, map_sum, map_smul, smul_eq_mul]
  calc
    |∑ j ∈ edits, (p₁ j - p₀ j) * ell (v₁ j - v₀ j)| ≤
        ∑ j ∈ edits, |(p₁ j - p₀ j) * ell (v₁ j - v₀ j)| :=
      Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ j ∈ edits, |p₁ j - p₀ j| * cap := by
      apply Finset.sum_le_sum
      intro j hj
      rw [abs_mul]
      exact mul_le_mul_of_nonneg_left (limited j hj) (abs_nonneg _)
    _ = _ := by rw [Finset.sum_mul]

noncomputable def lighterAtFirst (j : Fin 2) : ℝ := if j = 0 then 1/3 else 2/3
noncomputable def heavierAtFirst (j : Fin 2) : ℝ := if j = 0 then 2/3 else 1/3
def oneSlotDose (i j : Fin 2) : ℝ := if j = i then 3 else 0

theorem equal_dose_distinct_interactions :
    interaction Finset.univ lighterAtFirst heavierAtFirst (fun _ => 0) (oneSlotDose 0) = 1 ∧
    interaction Finset.univ lighterAtFirst heavierAtFirst (fun _ => 0) (oneSlotDose 1) = -1 := by
  norm_num [interaction_exact, read, Fin.sum_univ_two, lighterAtFirst, heavierAtFirst, oneSlotDose]

end KAM.AttentionKVInteraction
