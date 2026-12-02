import MaskedB8Packing

/-!
# Pooling mask-compatible layout groups

The width and padded numerical family are already fixed. The statements
count physical B8 batches and make no assertion about floating-point
equivalence when different layouts share a batch.
-/

namespace KAM.MaskedLayoutPooling

open KAM.MaskedB8Packing

theorem pooled_minimum_le_separate (f₁ s₁ f₂ s₂ : ℕ) :
    minimum (f₁ + f₂) (s₁ + s₂) ≤ minimum f₁ s₁ + minimum f₂ s₂ := by
  obtain ⟨ha, hb⟩ := capacity_of_feasible f₁ s₁ _
    (constructive_minimum f₁ s₁).1
  obtain ⟨hc, hd⟩ := capacity_of_feasible f₂ s₂ _
    (constructive_minimum f₂ s₂).1
  apply (feasible_iff_minimum _ _ _).1
  apply feasible_of_capacity <;> omega

theorem occupancy_dominates (f s : ℕ) (h : f ≤ 7 * s) :
    minimum f s = (f + s + 7) / 8 := by
  unfold minimum
  apply max_eq_left
  omega

theorem full_rows_dominate (f s : ℕ) (h : 7 * s ≤ f) :
    minimum f s = (f + 6) / 7 := by
  unfold minimum
  apply max_eq_right
  omega

theorem shared_occupancy_bottleneck_at_most_one_batch (f₁ s₁ f₂ s₂ : ℕ)
    (h₁ : f₁ ≤ 7*s₁) (h₂ : f₂ ≤ 7*s₂) :
    minimum f₁ s₁ + minimum f₂ s₂ ≤ minimum (f₁ + f₂) (s₁ + s₂) + 1 := by
  rw [occupancy_dominates f₁ s₁ h₁, occupancy_dominates f₂ s₂ h₂,
      occupancy_dominates (f₁ + f₂) (s₁ + s₂) (by omega)]
  omega

theorem shared_full_bottleneck_at_most_one_batch (f₁ s₁ f₂ s₂ : ℕ)
    (h₁ : 7*s₁ ≤ f₁) (h₂ : 7*s₂ ≤ f₂) :
    minimum f₁ s₁ + minimum f₂ s₂ ≤ minimum (f₁ + f₂) (s₁ + s₂) + 1 := by
  rw [full_rows_dominate f₁ s₁ h₁, full_rows_dominate f₂ s₂ h₂,
      full_rows_dominate (f₁ + f₂) (s₁ + s₂) (by omega)]
  omega

theorem complementary_layouts_save_arbitrarily_many_batches (k : ℕ) :
    minimum (56*k) 0 + minimum 0 (8*k) = minimum (56*k) (8*k) + k := by
  rw [full_rows_dominate (56*k) 0 (by omega), occupancy_dominates 0 (8*k) (by omega),
      occupancy_dominates (56*k) (8*k) (by omega)]
  omega

end KAM.MaskedLayoutPooling
