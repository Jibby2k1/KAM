import Selection

noncomputable section
namespace Gain
open Finset
variable {Ω J I : Type} [Fintype Ω] [Fintype J] [Fintype I]

def failure (p : Ω → ℝ) (good : Ω → Prop) : ℝ := by
  classical
  exact ∑ o, if good o then 0 else p o

/-- An elementary finite simultaneous bound. Dependence across candidates is allowed. -/
theorem simultaneous (p : Ω → ℝ) (hp : ∀ o, 0 ≤ p o)
    (e : Ω → J → ℝ) (ε : J → ℝ) (hr : ∀ j, 0 < ε j)
    (good : Ω → Prop) (hgood : ∀ o, (∀ j, |e o j| ≤ ε j) → good o) :
    failure p good ≤ ∑ j, power p (fun o => e o j) / (ε j) ^ 2 := by
  classical
  simp only [failure, power, div_eq_mul_inv, sum_mul]
  rw [sum_comm (s := (univ : Finset J)) (t := (univ : Finset Ω))]
  apply sum_le_sum
  intro o _
  have hn (j : J) (_ : j ∈ (univ : Finset J)) :
      0 ≤ p o * (e o j) ^ 2 * ((ε j) ^ 2)⁻¹ :=
    mul_nonneg (mul_nonneg (hp o) (sq_nonneg _)) (inv_nonneg.mpr (sq_nonneg _))
  split
  · exact sum_nonneg hn
  · rename_i hf
    have hx : ¬ ∀ j, |e o j| ≤ ε j := mt (hgood o) hf
    obtain ⟨j, hj⟩ := not_forall.mp hx
    have hh : ε j ^ 2 ≤ e o j ^ 2 := by
      rw [← sq_abs (e o j)]
      exact (sq_le_sq₀ (hr j).le (abs_nonneg _)).mpr (le_of_not_ge hj)
    apply le_trans _ (single_le_sum hn (mem_univ j))
    rw [← div_eq_mul_inv, le_div_iff₀ (pow_pos (hr j) 2)]
    exact mul_le_mul_of_nonneg_left hh (hp o)

/-- A weighted sum of errors with vanishing cross moments. No independence across features. -/
theorem weighted_error_power (p : Ω → ℝ) (a : I → ℝ) (e : Ω → I → ℝ)
    (hc : ∀ i j, i ≠ j → ∑ o, p o * (e o i * e o j) = 0) :
    power p (fun o => ∑ i, a i * e o i) =
      ∑ i, a i ^ 2 * power p (fun o => e o i) := by
  classical
  calc
    _ = ∑ i, ∑ j, a i * a j * (∑ o, p o * (e o i * e o j)) := by
      simp only [power, sq, sum_mul, mul_sum]
      rw [sum_comm (s := (univ : Finset Ω)) (t := (univ : Finset I))]
      apply sum_congr rfl
      intro i _
      rw [sum_comm (s := (univ : Finset Ω)) (t := (univ : Finset I))]
      apply sum_congr rfl
      intro j _
      apply sum_congr rfl
      intro o _
      ring
    _ = _ := by
      apply sum_congr rfl
      intro i _
      rw [sum_eq_single i]
      · simp only [power, sq]
      · intro j _ hji
        rw [hc i j (Ne.symm hji), mul_zero]
      · simp

theorem selector_failure (w q z : I → ℝ) (h : J → I → ℝ) (hw : ∀ i, 0 ≤ w i)
    (p : Ω → ℝ) (hp : ∀ o, 0 ≤ p o) (m : Ω → J → ℝ) (source ε Δ U : J → ℝ)
    (hr : ∀ j, 0 < ε j) (hu : ∀ j, 0 < U j)
    (hd : ∀ j, |source j - moment w q z (h j)| ≤ Δ j)
    (hb : ∀ j, power w (h j) ≤ U j)
    (pick : Ω → J) (hj : ∀ o, chosen (m o) (ε + Δ) U (pick o)) :
    failure p (fun o => ∀ k,
      2 * max (|moment w q z (h k)| - 2 * (ε k + Δ k)) 0 ^ 2 / U k ≤
        saving w q z (h (pick o))
          (safeStep (m o (pick o)) (ε (pick o) + Δ (pick o)) (U (pick o)))) ≤
    ∑ j, power p (fun o => m o j - source j) / (ε j) ^ 2 := by
  apply simultaneous p hp (fun o j => m o j - source j) ε hr
  intro o he k
  have hm (j : J) : |m o j - moment w q z (h j)| ≤ (ε + Δ) j :=
    combined_radius _ _ _ _ _ (he j) (hd j)
  exact chosen_vs_true w q z h hw (m o) (ε + Δ) U hu hm hb (pick o) (hj o) k

#print axioms simultaneous
#print axioms weighted_error_power
#print axioms selector_failure

end Gain
