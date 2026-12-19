import Optimum

noncomputable section
namespace Frozen

variable {I F G : Type} [Fintype I] [Fintype F] [Fintype G]

/-- The wider class can reproduce each old logit vector. -/
def includes (φ : I → F → ℝ) (ψ : I → G → ℝ) : Prop :=
  ∀ a, ∃ c, linear φ a = linear ψ c

theorem exact_fit_iff {w t : I → ℝ} {φ : I → F → ℝ} {a : F → ℝ}
    (hw : ∀ i, 0 ≤ w i) (ht : ∀ i, 0 ≤ t i ∧ t i ≤ 1) (ha : optimum w t φ a) :
    divergence w t (prediction φ a) = 0 ↔
    ∃ b, ∀ i, 0 < w i → t i = prediction φ b i := by
  constructor
  · intro h
    exact ⟨a, (divergence_zero hw ht (fun i => interior (linear φ a i))).mp h⟩
  · rintro ⟨b, hb⟩
    have hz : divergence w t (prediction φ b) = 0 :=
      (divergence_zero hw ht (fun i => interior (linear φ b i))).mpr hb
    apply le_antisymm
    · rw [← excess] at hz ⊢
      linarith [ha b]
    · exact divergence_nonnegative hw ht (fun i => interior (linear φ a i))

theorem nested_gap {w t : I → ℝ} {φ : I → F → ℝ} {ψ : I → G → ℝ}
    (hn : includes φ ψ) {d : G → ℝ} (hd : optimum w t ψ d) (a : F → ℝ) :
    loss w t φ a - loss w t ψ d = divergence w (prediction ψ d) (prediction φ a) := by
  obtain ⟨c, hc⟩ := hn a
  have hp : prediction φ a = prediction ψ c := by
    funext i
    rw [prediction, prediction, hc]
  have hl : loss w t φ a = loss w t ψ c := by rw [loss, loss, hc]
  rw [hp, hl, log_projection w t ψ d c (minimum_stationary hd)]

theorem nested_split {w t : I → ℝ} {φ : I → F → ℝ} {ψ : I → G → ℝ}
    (hn : includes φ ψ) {a : F → ℝ} {d : G → ℝ}
    (ha : optimum w t φ a) (hd : optimum w t ψ d) (b : F → ℝ) :
    loss w t φ b - entropy w t =
      divergence w t (prediction ψ d) +
      divergence w (prediction ψ d) (prediction φ a) +
      divergence w (prediction φ a) (prediction φ b) := by
  rw [← excess w t ψ d, ← nested_gap hn hd a,
    ← log_projection w t φ a b (minimum_stationary ha)]
  ring

/-- A single positive target has no finite optimal intercept. -/
theorem no_finite_optimum :
    ¬∃ a : Unit → ℝ, optimum (fun _ : Unit => 1) (fun _ => 1) (fun _ _ => 1) a := by
  rintro ⟨a, ha⟩
  have h := minimum_stationary ha ()
  simp [score, prediction, linear] at h
  linarith [(interior (a ())).2]

#print axioms exact_fit_iff
#print axioms nested_gap
#print axioms nested_split
#print axioms no_finite_optimum

end Frozen
