import Features

noncomputable section
namespace Frozen
open Finset
variable {I F : Type} [Fintype I] [Fintype F]

def prediction (φ : I → F → ℝ) (a : F → ℝ) (i : I) := prob (linear φ a i)
def loss (w t : I → ℝ) (φ : I → F → ℝ) (a : F → ℝ) := energy soft w t (linear φ a)
def entropy (w t : I → ℝ) := ∑ i, w i * ce (t i) (t i)
def divergence (w q p : I → ℝ) := ∑ i, w i * kl (q i) (p i)

theorem loss_ce (w t : I → ℝ) (φ : I → F → ℝ) (a : F → ℝ) :
    loss w t φ a = ∑ i, w i * ce (t i) (prediction φ a i) := by
  simp only [loss, energy, prediction, ce_formula]

theorem excess (w t : I → ℝ) (φ : I → F → ℝ) (a : F → ℝ) :
    loss w t φ a - entropy w t = divergence w t (prediction φ a) := by
  rw [loss_ce, entropy, divergence, ← sum_sub_distrib]
  apply sum_congr rfl
  intro i _
  obtain ⟨hp, hu⟩ := interior (linear φ a i)
  rw [prediction, kl_ce _ hp hu, mul_sub]

theorem divergence_nonnegative {w q p : I → ℝ} (hw : ∀ i, 0 ≤ w i)
    (hq : ∀ i, 0 ≤ q i ∧ q i ≤ 1) (hp : ∀ i, 0 < p i ∧ p i < 1) :
    0 ≤ divergence w q p := by
  exact sum_nonneg fun i _ =>
    mul_nonneg (hw i) (kl_nonnegative (hq i).1 (hq i).2 (hp i).1 (hp i).2)

theorem divergence_zero {w q p : I → ℝ} (hw : ∀ i, 0 ≤ w i)
    (hq : ∀ i, 0 ≤ q i ∧ q i ≤ 1) (hp : ∀ i, 0 < p i ∧ p i < 1) :
    divergence w q p = 0 ↔ ∀ i, 0 < w i → q i = p i := by
  rw [divergence, sum_eq_zero_iff_of_nonneg (fun i _ =>
    mul_nonneg (hw i) (kl_nonnegative (hq i).1 (hq i).2 (hp i).1 (hp i).2))]
  constructor
  · intro h i hi
    exact (kl_zero (hq i).1 (hq i).2 (hp i).1 (hp i).2).mp
      ((mul_eq_zero.mp (h i (mem_univ _))).resolve_left hi.ne')
  · intro h i _
    rcases (hw i).eq_or_lt with he | he
    · rw [← he, zero_mul]
    rw [(kl_zero (hq i).1 (hq i).2 (hp i).1 (hp i).2).mpr (h i he), mul_zero]

theorem exact_gap (w t : I → ℝ) (φ : I → F → ℝ) (a b : F → ℝ) :
    loss w t φ b - loss w t φ a =
      divergence w (prediction φ a) (prediction φ b) +
      correction w t (prediction φ a) φ a b := by
  have he := potential_identity soft w t (prediction φ a) φ a b
  change loss w t φ b - loss w t φ a = loss w (prediction φ a) φ b -
    loss w (prediction φ a) φ a + _ at he
  have h : loss w (prediction φ a) φ a = entropy w (prediction φ a) :=
    loss_ce _ _ _ _
  rw [h, excess] at he
  exact he

theorem approximate_gap (w t : I → ℝ) (φ : I → F → ℝ) (a b : F → ℝ)
    {ε : ℝ} (h : ∀ f, |score w t (prediction φ a) φ f| ≤ ε) :
    |loss w t φ b - loss w t φ a - divergence w (prediction φ a) (prediction φ b)| ≤
    ε * ∑ f, |b f - a f| := by
  rw [exact_gap, add_sub_cancel_left]
  exact correction_bound h a b

theorem log_projection (w t : I → ℝ) (φ : I → F → ℝ) (a b : F → ℝ)
    (h : stationary w t (prediction φ a) φ) :
    loss w t φ b - loss w t φ a = divergence w (prediction φ a) (prediction φ b) := by
  rw [exact_gap, correction_zero h, add_zero]

theorem kl_projection (w t : I → ℝ) (φ : I → F → ℝ) (a b : F → ℝ)
    (h : stationary w t (prediction φ a) φ) :
    divergence w t (prediction φ b) = divergence w t (prediction φ a) +
      divergence w (prediction φ a) (prediction φ b) := by
  rw [← excess, ← excess w t φ a, ← log_projection w t φ a b h]
  ring

#print axioms loss_ce
#print axioms excess
#print axioms divergence_nonnegative
#print axioms divergence_zero
#print axioms exact_gap
#print axioms approximate_gap
#print axioms log_projection
#print axioms kl_projection

end Frozen
