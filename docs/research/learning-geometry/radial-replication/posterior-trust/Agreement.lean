import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

noncomputable section
namespace Agreement

/- The two predictors assign realized likelihoods a and c. A segment
   likelihood can itself be a product over several observations. -/
def half (a c : ℝ) := (a + c) / 2

theorem difference (a₁ c₁ a₂ c₂ : ℝ) :
    half (a₁ * a₂) (c₁ * c₂) - half a₁ c₁ * half a₂ c₂ =
      (c₁ - a₁) * (c₂ - a₂) / 4 := by
  unfold half
  ring

theorem wins (a₁ c₁ a₂ c₂ : ℝ) :
    half a₁ c₁ * half a₂ c₂ < half (a₁ * a₂) (c₁ * c₂) ↔
      (a₁ < c₁ ∧ a₂ < c₂) ∨ (c₁ < a₁ ∧ c₂ < a₂) := by
  rw [← sub_pos, difference, div_pos_iff_of_pos_right (by norm_num : (0 : ℝ) < 4),
      mul_pos_iff, sub_pos, sub_pos, sub_neg, sub_neg]

theorem ties (a₁ c₁ a₂ c₂ : ℝ) :
    half (a₁ * a₂) (c₁ * c₂) = half a₁ c₁ * half a₂ c₂ ↔
      c₁ = a₁ ∨ c₂ = a₂ := by
  rw [← sub_eq_zero, difference]
  simp [sub_eq_zero]

theorem loses (a₁ c₁ a₂ c₂ : ℝ) :
    half (a₁ * a₂) (c₁ * c₂) < half a₁ c₁ * half a₂ c₂ ↔
      (a₁ < c₁ ∧ c₂ < a₂) ∨ (c₁ < a₁ ∧ a₂ < c₂) := by
  rw [← sub_neg, difference, div_lt_iff₀ (by norm_num : (0 : ℝ) < 4), zero_mul,
      mul_neg_iff, sub_pos, sub_neg, sub_neg, sub_pos]

def side (l : List (ℝ × ℝ)) (f : ℝ × ℝ → ℝ) := (l.map f).prod

def fixed (l : List (ℝ × ℝ)) := side l (fun p => half p.1 p.2)

def posterior (l : List (ℝ × ℝ)) := half (side l Prod.fst) (side l Prod.snd)

/- f is the consistently weaker predictor and g the stronger one. -/
theorem ordered (l : List (ℝ × ℝ)) (f g : ℝ × ℝ → ℝ)
    (h : ∀ p ∈ l, 0 ≤ f p ∧ f p ≤ g p) :
    0 ≤ side l f ∧ side l f ≤ side l g ∧
    side l (fun p => half (f p) (g p)) ≤ half (side l f) (side l g) := by
  induction l with
  | nil => norm_num [side, half]
  | cons x xs ih =>
    obtain ⟨hx, hxy⟩ := h x (by simp)
    obtain ⟨hxs, hys, hav⟩ := ih (fun p hp => h p (List.mem_cons_of_mem x hp))
    have hprod := mul_nonneg (sub_nonneg.mpr hxy) (sub_nonneg.mpr hys)
    have hhalf : 0 ≤ half (f x) (g x) := by
      unfold half
      linarith
    have step : half (f x) (g x) * half (side xs f) (side xs g) ≤
        half (f x * side xs f) (g x * side xs g) := by
      rw [← sub_nonneg, difference]
      exact div_nonneg hprod (by norm_num)
    simp only [side, List.map_cons, List.prod_cons]
    exact ⟨mul_nonneg hx hxs, mul_le_mul hxy hys hxs (hx.trans hxy),
      (mul_le_mul_of_nonneg_left hav hhalf).trans step⟩

theorem same_direction (l : List (ℝ × ℝ))
    (h : (∀ p ∈ l, 0 ≤ p.1 ∧ p.1 ≤ p.2) ∨ (∀ p ∈ l, 0 ≤ p.2 ∧ p.2 ≤ p.1)) :
    fixed l ≤ posterior l := by
  rcases h with h | h
  · exact (ordered l Prod.fst Prod.snd h).2.2
  · have he (x y : ℝ) : half y x = half x y := by unfold half; rw [add_comm]
    have hh := (ordered l Prod.snd Prod.fst h).2.2
    rw [he (side l Prod.fst) (side l Prod.snd)] at hh
    have heq : (fun p : ℝ × ℝ => half p.2 p.1) = (fun p => half p.1 p.2) :=
      funext (fun p => he p.1 p.2)
    rw [heq] at hh
    exact hh

end Agreement
end

#print axioms Agreement.difference
#print axioms Agreement.wins
#print axioms Agreement.ties
#print axioms Agreement.loses
#print axioms Agreement.ordered
#print axioms Agreement.same_direction
