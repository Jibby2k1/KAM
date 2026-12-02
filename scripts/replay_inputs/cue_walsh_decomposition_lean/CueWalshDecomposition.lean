import Mathlib.Data.Real.Basic
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace KAM.CueWalshDecomposition

abbrev Pattern := Bool × Bool × Bool × Bool

def neutral : Pattern := (false, false, false, false)

def polarity (bit : Bool) : ℝ := if bit then -1 else 1

/-- A sign bit is true exactly when the corresponding physical sign is negative. -/
def character (mask signs : Pattern) : ℝ :=
  polarity (mask.1 && signs.1) * polarity (mask.2.1 && signs.2.1) *
    polarity (mask.2.2.1 && signs.2.2.1) * polarity (mask.2.2.2 && signs.2.2.2)

def flip (a b : Pattern) : Pattern :=
  (xor a.1 b.1, xor a.2.1 b.2.1, xor a.2.2.1 b.2.2.1, xor a.2.2.2 b.2.2.2)

noncomputable section

def coefficient (f : Pattern → ℝ) (mask : Pattern) : ℝ :=
  (1 / 16) * ∑ signs : Pattern, character mask signs * f signs

def meanInner (f g : Pattern → ℝ) : ℝ :=
  (1 / 16) * ∑ signs : Pattern, f signs * g signs

theorem character_symmetric (a b : Pattern) : character a b = character b a := by
  simp only [character, Bool.and_comm]

theorem character_neutral (a : Pattern) : character neutral a = 1 := by
  simp [neutral, character, polarity]

theorem polarity_flip (selected a b : Bool) :
    polarity (selected && xor a b) = polarity (selected && a) * polarity (selected && b) := by
  cases selected <;> cases a <;> cases b <;> norm_num [polarity, xor]

theorem character_flip (mask a b : Pattern) :
    character mask (flip a b) = character mask a * character mask b := by
  simp only [character, flip, polarity_flip]
  ring

private theorem sum_independent_characters (f g h k : Bool → ℝ) :
    (∑ s : Pattern, f s.1 * (g s.2.1 * (h s.2.2.1 * k s.2.2.2))) =
      (∑ a : Bool, f a) * ((∑ b : Bool, g b) * ((∑ c : Bool, h c) * (∑ d : Bool, k d))) := by
  simp only [Fintype.sum_prod_type, ← Finset.mul_sum, ← Finset.sum_mul]

private theorem bit_orthogonal (u v : Bool) :
    (∑ b : Bool, polarity (u && b) * polarity (v && b)) = if u = v then 2 else 0 := by
  cases u <;> cases v <;> norm_num [Fintype.sum_bool, polarity]

theorem character_orthogonal (u v : Pattern) :
    (∑ s : Pattern, character u s * character v s) = if u = v then 16 else 0 := by
  let f (a b s : Bool) := polarity (a && s) * polarity (b && s)
  calc
    (∑ s : Pattern, character u s * character v s) =
        ∑ s : Pattern, f u.1 v.1 s.1 * (f u.2.1 v.2.1 s.2.1 *
          (f u.2.2.1 v.2.2.1 s.2.2.1 * f u.2.2.2 v.2.2.2 s.2.2.2)) := by
      apply Finset.sum_congr rfl
      intro s _
      dsimp [character, f]
      ring
    _ = if u = v then 16 else 0 := by
      rw [sum_independent_characters]
      dsimp only [f]
      rw [bit_orthogonal, bit_orthogonal, bit_orthogonal, bit_orthogonal]
      rcases u with ⟨a, b, c, d⟩
      rcases v with ⟨w, x, y, z⟩
      by_cases ha : a = w <;> by_cases hb : b = x <;> by_cases hc : c = y <;>
        by_cases hd : d = z <;> norm_num [ha, hb, hc, hd]

theorem dual_orthogonal (u v : Pattern) :
    (∑ s : Pattern, character s u * character s v) = if u = v then 16 else 0 := by
  convert character_orthogonal u v using 1
  exact Finset.sum_congr rfl fun s _ => by rw [character_symmetric s u, character_symmetric s v]

theorem reconstruct (f : Pattern → ℝ) (s : Pattern) :
    (∑ m : Pattern, coefficient f m * character m s) = f s := by
  classical
  calc
    (∑ m : Pattern, coefficient f m * character m s) =
        (1 / 16 : ℝ) * ∑ m : Pattern, ∑ t : Pattern, (character m t * character m s) * f t := by
      simp only [coefficient, Finset.sum_mul, Finset.mul_sum]
      exact Finset.sum_congr rfl fun m _ => Finset.sum_congr rfl fun t _ => by ring
    _ = (1 / 16 : ℝ) * ∑ t : Pattern, (∑ m : Pattern, character m t * character m s) * f t := by
      rw [Finset.sum_comm]
      congr 1
      exact Finset.sum_congr rfl fun t _ => by rw [Finset.sum_mul]
    _ = f s := by
      simp only [dual_orthogonal, ite_mul, zero_mul, Finset.sum_ite_eq', Finset.mem_univ, if_true]
      ring

theorem coefficient_neutral (f : Pattern → ℝ) :
    coefficient f neutral = (1 / 16 : ℝ) * ∑ s : Pattern, f s := by
  simp [coefficient, character_neutral]

theorem inner_equals_coefficients (f g : Pattern → ℝ) :
    meanInner f g = ∑ m : Pattern, coefficient f m * coefficient g m := by
  calc
    meanInner f g = (1 / 16 : ℝ) * ∑ s : Pattern, f s * ∑ m : Pattern, coefficient g m * character m s := by
      simp only [meanInner, reconstruct]
    _ = (1 / 16 : ℝ) * ∑ m : Pattern, ∑ s : Pattern, f s * (coefficient g m * character m s) := by
      simp only [Finset.mul_sum]
      exact Finset.sum_comm
    _ = ∑ m : Pattern, coefficient f m * coefficient g m := by
      rw [Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro m _
      calc
        (1 / 16 : ℝ) * ∑ s : Pattern, f s * (coefficient g m * character m s) =
            ((1 / 16 : ℝ) * ∑ s : Pattern, character m s * f s) * coefficient g m := by
          simp only [Finset.mul_sum, Finset.sum_mul]
          exact Finset.sum_congr rfl fun s _ => by ring
        _ = coefficient f m * coefficient g m := rfl

theorem parseval (f : Pattern → ℝ) :
    ((1 / 16 : ℝ) * ∑ s : Pattern, (f s) ^ 2) = ∑ m : Pattern, (coefficient f m) ^ 2 := by
  simpa only [meanInner, pow_two] using inner_equals_coefficients f f

theorem coefficient_of_expansion (weights : Pattern → ℝ) (m : Pattern) :
    coefficient (fun s => ∑ j : Pattern, weights j * character j s) m = weights m := by
  classical
  calc
    coefficient (fun s => ∑ j : Pattern, weights j * character j s) m =
        (1 / 16 : ℝ) * ∑ s : Pattern, ∑ j : Pattern, weights j * (character j s * character m s) := by
      rw [coefficient]
      congr 1
      apply Finset.sum_congr rfl
      intro s _
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun j _ => by ring
    _ = (1 / 16 : ℝ) * ∑ j : Pattern, weights j * (∑ s : Pattern, character j s * character m s) := by
      rw [Finset.sum_comm]
      congr 1
      exact Finset.sum_congr rfl fun j _ => by rw [Finset.mul_sum]
    _ = weights m := by
      simp only [character_orthogonal, mul_ite, mul_zero, Finset.sum_ite_eq', Finset.mem_univ, if_true]
      ring

theorem flip_involution (a : Pattern) : flip a a = neutral := by
  rcases a with ⟨a, b, c, d⟩
  simp [flip, neutral]

theorem character_squared (mask a : Pattern) : character mask a ^ 2 = 1 := by
  rw [pow_two, ← character_flip, flip_involution, character_symmetric mask neutral, character_neutral]

theorem character_sign (mask a : Pattern) :
    character mask a = 1 ∨ character mask a = -1 := by
  have equation : (character mask a - 1) * (character mask a + 1) = 0 := by
    calc
      (character mask a - 1) * (character mask a + 1) = character mask a ^ 2 - 1 := by ring
      _ = 0 := by rw [character_squared]; norm_num
  rcases mul_eq_zero.mp equation with pos | neg
  · exact Or.inl (sub_eq_zero.mp pos)
  · exact Or.inr (by linarith)

theorem flip_difference_coefficient (f : Pattern → ℝ) (flipped m : Pattern) :
    coefficient (fun v => f (flip flipped v) - f v) m =
      (character m flipped - 1) * coefficient f m := by
  have expansion : (fun v => f (flip flipped v) - f v) = fun s =>
      ∑ j : Pattern, ((character j flipped - 1) * coefficient f j) * character j s := by
    funext s
    rw [← reconstruct f (flip flipped s), ← reconstruct f s, ← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl
    intro j _
    rw [character_flip]
    ring
  rw [expansion, coefficient_of_expansion]

theorem flip_energy (f : Pattern → ℝ) (flipped : Pattern) :
    ((1 / 16 : ℝ) * ∑ s : Pattern, (f (flip flipped s) - f s) ^ 2) =
      4 * ∑ m : Pattern, if character m flipped = -1 then (coefficient f m) ^ 2 else 0 := by
  calc
    _ = ∑ m : Pattern, (coefficient (fun s => f (flip flipped s) - f s) m) ^ 2 :=
      parseval (fun s => f (flip flipped s) - f s)
    _ = _ := by
      rw [Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro m _
      rw [flip_difference_coefficient]
      rcases character_sign m flipped with pos | neg
      · norm_num [pos]
      · norm_num [neg]
        ring

theorem nonconstant_energy (f : Pattern → ℝ) :
    ((1 / 16 : ℝ) * ∑ s : Pattern, (f s) ^ 2) - (coefficient f neutral) ^ 2 =
      ∑ m ∈ Finset.univ.erase neutral, (coefficient f m) ^ 2 := by
  rw [parseval]
  have h := Finset.sum_erase_add Finset.univ (fun m => (coefficient f m) ^ 2) (Finset.mem_univ neutral)
  linarith

theorem coordinate_energies {D : Type*} [Fintype D] (f : Pattern → D → ℝ) :
    (∑ j : D, (1 / 16 : ℝ) * ∑ s : Pattern, (f s j) ^ 2) =
      ∑ m : Pattern, ∑ j : D, (coefficient (fun s => f s j) m) ^ 2 := by
  calc
    _ = ∑ j : D, ∑ m : Pattern, (coefficient (fun s => f s j) m) ^ 2 := by
      exact Finset.sum_congr rfl fun j _ => parseval (fun s => f s j)
    _ = _ := Finset.sum_comm

def firstCue : Pattern := (true, false, false, false)
def secondCue : Pattern := (false, true, false, false)
def firstProduct : Pattern := (true, true, false, false)

theorem direct_product_absent_from_first_cue :
    coefficient (character firstCue) firstProduct = 0 := by
  norm_num [coefficient, character_orthogonal, firstProduct, firstCue]

theorem direct_product_absent_from_second_cue :
    coefficient (character secondCue) firstProduct = 0 := by
  norm_num [coefficient, character_orthogonal, firstProduct, secondCue]

theorem nonlinear_recovery_without_direct_product (s : Pattern) :
    character firstCue s * character secondCue s = character firstProduct s := by
  simp [character, firstCue, secondCue, firstProduct, polarity]

theorem opposite_scalar_contexts_cancel (mask : Pattern) :
    coefficient (character mask) mask + coefficient (fun s => - character mask s) mask = 0 ∧
    (coefficient (character mask) mask) ^ 2 + (coefficient (fun s => - character mask s) mask) ^ 2 = 2 := by
  have pos : coefficient (character mask) mask = 1 := by
    rw [coefficient, character_orthogonal]
    norm_num
  have neg : coefficient (fun s => - character mask s) mask = -1 := by
    calc
      _ = (1 / 16 : ℝ) * (-(∑ s : Pattern, character mask s * character mask s)) := by
        rw [coefficient, ← Finset.sum_neg_distrib]
        congr 1
        exact Finset.sum_congr rfl fun s _ => by ring
      _ = -1 := by
        rw [character_orthogonal]
        norm_num
  norm_num [pos, neg]

end

end KAM.CueWalshDecomposition
