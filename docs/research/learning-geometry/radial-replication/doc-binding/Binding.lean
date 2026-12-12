import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace DocBinding

-- Reindex the two assignments so the correct positive cells are the diagonal.
def wins (x y z w t : ℝ) : Prop := t < x ∧ y < t ∧ z < t ∧ t < w

theorem shared (x y z w : ℝ) :
    (∃ t, wins x y z w t) ↔ max y z < min x w := by
  constructor
  · rintro ⟨t, hx, hy, hz, hw⟩
    exact lt_trans (max_lt hy hz) (lt_min hx hw)
  · intro h
    obtain ⟨t, h₁, h₂⟩ := exists_between h
    exact ⟨t, (lt_min_iff.mp h₂).1, (max_lt_iff.mp h₁).1,
      (max_lt_iff.mp h₁).2, (lt_min_iff.mp h₂).2⟩

theorem shared_geometry (u a q b : ℝ) :
    (∃ t, wins (u+a+q+b) (u+a-q-b) (u-a+q-b) (u-a-q+b) t) ↔
    max |a| |q| < b := by
  rw [shared, lt_min_iff, max_lt_iff, max_lt_iff, max_lt_iff, abs_lt, abs_lt]
  constructor
  · rintro ⟨⟨h₁,h₂⟩,h₃,h₄⟩
    exact ⟨⟨by linarith,by linarith⟩,by linarith,by linarith⟩
  · rintro ⟨⟨h₁,h₂⟩,h₃,h₄⟩
    exact ⟨⟨by linarith,by linarith⟩,by linarith,by linarith⟩

theorem per_query (u a q b : ℝ) :
    (∃ s t, s < u+a+q+b ∧ u-a+q-b < s ∧ u+a-q-b < t ∧ t < u-a-q+b) ↔
    |a| < b := by
  rw [abs_lt]
  constructor
  · rintro ⟨s,t,h₁,h₂,h₃,h₄⟩
    constructor <;> linarith
  · rintro ⟨h₁,h₂⟩
    exact ⟨u+q,u-q,by linarith,by linarith,by linarith,by linarith⟩

theorem square_partition (u a q b : ℝ) :
    ((u+a+q+b)^2 + (u+a-q-b)^2 + (u-a+q-b)^2 + (u-a-q+b)^2)/4 =
      u^2 + a^2 + q^2 + b^2 := by ring

theorem response_partition (a b : ℝ) :
    ((a+b)^2 + (a-b)^2)/2 = a^2 + b^2 := by ring

theorem monotone_cannot_rescue (f : ℝ → ℝ) (hf : Monotone f)
    (x y z w t : ℝ) (h : wins (f x) (f y) (f z) (f w) t) :
    ∃ s, wins x y z w s := by
  rw [shared]
  obtain ⟨h₁,h₂,h₃,h₄⟩ := h
  exact lt_min (max_lt (hf.reflect_lt (lt_trans h₂ h₁)) (hf.reflect_lt (lt_trans h₃ h₁)))
    (max_lt (hf.reflect_lt (lt_trans h₂ h₄)) (hf.reflect_lt (lt_trans h₃ h₄)))
end DocBinding
#print axioms DocBinding.shared
#print axioms DocBinding.shared_geometry
#print axioms DocBinding.per_query
#print axioms DocBinding.square_partition
#print axioms DocBinding.response_partition
#print axioms DocBinding.monotone_cannot_rescue
