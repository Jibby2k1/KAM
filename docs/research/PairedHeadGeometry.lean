import Mathlib.Algebra.BigOperators.Field
import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
## What singleton and paired head summaries constrain

Each scenario is a common receiver row in the two heads' comparison. Its
weight may incorporate the nested averaging over receiver rows, mirrors,
worlds and families. The weights are nonnegative and sum to one. The
vectors are the two local write displacements in the same coordinates,
for example the head contributions after applying their own output
projection columns.

The pair summary averages the rowwise norms of the sums. The inequalities
use exact real arithmetic on these geometric summaries. Claims about
causal importance or numerical error require separate evidence.
-/

open scoped BigOperators RealInnerProductSpace

namespace KAM.PairedHeadGeometry

variable {I E : Type*} [NormedAddCommGroup E]

noncomputable def weightedMean (rows : Finset I) (w f : I → ℝ) : ℝ :=
  ∑ i ∈ rows, w i * f i

private theorem weightedMean_add (rows : Finset I) (w f g : I → ℝ) :
    weightedMean rows w (fun i => f i + g i) = weightedMean rows w f + weightedMean rows w g := by
  simp only [weightedMean, mul_add, Finset.sum_add_distrib]

private theorem weightedMean_mono (rows : Finset I) (w f g : I → ℝ)
    (nonnegative : ∀ i ∈ rows, 0 ≤ w i) (bound : ∀ i ∈ rows, f i ≤ g i) :
    weightedMean rows w f ≤ weightedMean rows w g :=
  Finset.sum_le_sum (fun i hi => mul_le_mul_of_nonneg_left (bound i hi) (nonnegative i hi))

/-- The pair's mean norm is between the difference and sum of the singleton means. -/
theorem mean_pair_norm_bounds (rows : Finset I) (w : I → ℝ) (x y : I → E)
    (nonnegative : ∀ i ∈ rows, 0 ≤ w i) :
    |weightedMean rows w (fun i => ‖x i‖) - weightedMean rows w (fun i => ‖y i‖)| ≤
        weightedMean rows w (fun i => ‖x i + y i‖) ∧
      weightedMean rows w (fun i => ‖x i + y i‖) ≤
        weightedMean rows w (fun i => ‖x i‖) + weightedMean rows w (fun i => ‖y i‖) := by
  constructor
  · have hx := weightedMean_mono rows w (fun i => ‖x i‖) (fun i => ‖x i + y i‖ + ‖y i‖)
      nonnegative (fun i _ => by simpa using norm_add_le (x i + y i) (-y i))
    have hy := weightedMean_mono rows w (fun i => ‖y i‖) (fun i => ‖x i + y i‖ + ‖x i‖)
      nonnegative (fun i _ => by simpa [add_comm] using norm_add_le (y i + x i) (-x i))
    rw [weightedMean_add] at hx hy
    exact abs_le.mpr ⟨by linarith, by linarith⟩
  · rw [← weightedMean_add]
    exact weightedMean_mono rows w _ _ nonnegative (fun i _ => norm_add_le (x i) (y i))

private theorem weightedMean_square_le (rows : Finset I) (w f : I → ℝ)
    (nonnegative : ∀ i ∈ rows, 0 ≤ w i) (total : ∑ i ∈ rows, w i = 1) :
    weightedMean rows w f ^ 2 ≤ weightedMean rows w (fun i => f i ^ 2) := by
  let m := weightedMean rows w f
  have variance : 0 ≤ ∑ i ∈ rows, w i * (f i - m) ^ 2 :=
    Finset.sum_nonneg (fun i hi => mul_nonneg (nonnegative i hi) (sq_nonneg _))
  have expansion :
      (∑ i ∈ rows, w i * (f i - m) ^ 2) = weightedMean rows w (fun i => f i ^ 2) - m ^ 2 := by
    calc
      _ = ∑ i ∈ rows, (w i * f i ^ 2 - (2 * m) * (w i * f i) + m ^ 2 * w i) :=
        Finset.sum_congr rfl (fun _ _ => by ring)
      _ = weightedMean rows w (fun i => f i ^ 2) - m ^ 2 := by
        rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.mul_sum, total]
        change weightedMean rows w (fun i => f i ^ 2) - (2 * m) * m + m ^ 2 * 1 = _
        ring
  rw [expansion] at variance
  exact sub_nonneg.mp variance

variable [InnerProductSpace ℝ E]

/-- Averaging squared pair norms retains the cross term in the common coordinate space. -/
theorem mean_pair_energy (rows : Finset I) (w : I → ℝ) (x y : I → E) :
    weightedMean rows w (fun i => ‖x i + y i‖ ^ 2) =
      weightedMean rows w (fun i => ‖x i‖ ^ 2) + weightedMean rows w (fun i => ‖y i‖ ^ 2) +
        2 * weightedMean rows w (fun i => ⟪x i, y i⟫) := by
  unfold weightedMean
  calc
    _ = ∑ i ∈ rows, (w i * ‖x i‖ ^ 2 + w i * ‖y i‖ ^ 2 + 2 * (w i * ⟪x i, y i⟫)) :=
      Finset.sum_congr rfl (fun i _ => by
        change w i * ‖x i + y i‖ ^ 2 = _
        rw [norm_add_sq_real]
        ring)
    _ = _ := by rw [Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.mul_sum]

/-- If `P` is the mean pair norm, `E₁, E₂` are means of squared singleton
row norms, and `C` is the mean row inner product, then
`P² ≤ E₁ + E₂ + 2*C` and `(P² - E₁ - E₂)/2 ≤ C`. -/
theorem mean_pair_cross_bounds (rows : Finset I) (w : I → ℝ) (x y : I → E)
    (nonnegative : ∀ i ∈ rows, 0 ≤ w i) (total : ∑ i ∈ rows, w i = 1) :
    let P := weightedMean rows w (fun i => ‖x i + y i‖)
    let E₁ := weightedMean rows w (fun i => ‖x i‖ ^ 2)
    let E₂ := weightedMean rows w (fun i => ‖y i‖ ^ 2)
    let C := weightedMean rows w (fun i => ⟪x i, y i⟫)
    P ^ 2 ≤ E₁ + E₂ + 2 * C ∧ (P ^ 2 - E₁ - E₂) / 2 ≤ C := by
  have bound := weightedMean_square_le rows w (fun i => ‖x i + y i‖) nonnegative total
  rw [mean_pair_energy rows w x y] at bound
  exact ⟨bound, by linarith⟩

/-- The vectors in each ordered pair belong to one shared key/value group.
For the single weighted scenario, the unique cross-group energy maximizer
chooses the first head of each group. Those writes cancel, while choosing
the second head in each group gives a joint norm of two. -/
theorem energy_preferred_pair_can_cancel :
    let groupA : ℝ × ℝ := (2, 1)
    let groupB : ℝ × ℝ := (-2, 1)
    let energy := fun a b : ℝ => ‖a‖ ^ 2 + ‖b‖ ^ 2
    energy groupA.1 groupB.2 < energy groupA.1 groupB.1 ∧
      energy groupA.2 groupB.1 < energy groupA.1 groupB.1 ∧
      energy groupA.2 groupB.2 < energy groupA.1 groupB.1 ∧
      ‖groupA.1 + groupB.1‖ = 0 ∧ ‖groupA.2 + groupB.2‖ = 2 := by
  norm_num [Real.norm_eq_abs]

end KAM.PairedHeadGeometry
