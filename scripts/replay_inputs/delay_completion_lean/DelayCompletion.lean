import Mathlib.Data.Fintype.Basic
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Abel
import Mathlib.Tactic.Linarith

/-! What can be recovered from observed rows of an additive delay table. -/

namespace KAM.DelayCompletion

variable {H L : Type}

/-- Additive components are identified by a three-corner rectangle. -/
theorem additive_rectangle {G : Type} [AddCommGroup G]
    (high : H → G) (low : L → G) (h h' : H) (l l' : L) :
    high h + low l = (high h + low l') - (high h' + low l') + (high h' + low l) := by
  abel

theorem same_three_corners_same_fourth {G : Type} [AddCommGroup G]
    (hi hi' : H → G) (lo lo' : L → G) (h x : H) (l y : L)
    (first : hi h + lo y = hi' h + lo' y)
    (middle : hi x + lo y = hi' x + lo' y)
    (last : hi x + lo l = hi' x + lo' l) :
    hi h + lo l = hi' h + lo' l := by
  rw [additive_rectangle hi lo h x l y, first, middle, last]
  exact (additive_rectangle hi' lo' h x l y).symm

/-- The three-corner estimate amplifies an absolute corner error by at most three. -/
theorem approximation_bound
    (x y z a b c error : ℝ)
    (dx : |x - a| ≤ error) (dy : |y - b| ≤ error) (dz : |z - c| ≤ error) :
    |(x - y + z) - (a - b + c)| ≤ 3 * error := by
  rw [abs_le] at dx dy dz ⊢
  constructor <;> linarith

theorem approximation_bound_attained (error : ℝ) (nonnegative : 0 ≤ error) :
    |(error - (-error) + error) - (0 - 0 + 0)| = 3 * error := by
  have positive : 0 ≤ (error - (-error) + error) - (0 - 0 + 0) := by linarith
  rw [abs_of_nonneg positive]
  linarith

/-- Loop over the four highs and eight lows used by the held-combination study. -/
def seen (h : Fin 4) (l : Fin 8) : Prop :=
  l.val / 2 ≠ h.val

instance decidableSeen (h : Fin 4) (l : Fin 8) : Decidable (seen h l) := by
  unfold seen
  infer_instance

theorem every_held_code_has_seen_rectangle :
    ∀ (h : Fin 4) (l : Fin 8), ¬ seen h l →
      ∃ (x : Fin 4) (y : Fin 8), seen h y ∧ seen x y ∧ seen x l := by
  decide

theorem all_codes_identified {G : Type} [AddCommGroup G]
    (hi hi' : Fin 4 → G) (lo lo' : Fin 8 → G)
    (known : ∀ h l, seen h l → hi h + lo l = hi' h + lo' l) :
    ∀ h l, hi h + lo l = hi' h + lo' l := by
  intro h l
  by_cases trained : seen h l
  · exact known h l trained
  · obtain ⟨x, y, a, b, c⟩ := every_held_code_has_seen_rectangle h l trained
    exact same_three_corners_same_fourth hi hi' lo lo' h x l y (known h y a) (known x y b) (known x l c)

/-- For unrestricted tables the observed cells cannot rule out a change at a held code. -/
theorem unrestricted_table_can_change_held
    (h0 : Fin 4) (l0 : Fin 8) (held : ¬ seen h0 l0) :
    ∃ f g : Fin 4 → Fin 8 → ℤ,
      (∀ h l, seen h l → f h l = g h l) ∧ f h0 l0 ≠ g h0 l0 := by
  refine ⟨fun _ _ => 0, fun h l => if h = h0 ∧ l = l0 then 1 else 0, ?_, ?_⟩
  · intro h l observed
    have distinct : ¬ (h = h0 ∧ l = l0) := by
      rintro ⟨rfl, rfl⟩
      exact held observed
    simp [distinct]
  · simp

end KAM.DelayCompletion
