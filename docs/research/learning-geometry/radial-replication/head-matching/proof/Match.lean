import Mathlib.Analysis.Normed.Operator.NormedSpace
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Module
import Mathlib.Tactic.FieldSimp

/-! Equalizing per-query displacements at a common residual coordinate interface. -/
namespace HeadMatch
noncomputable section
variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

def radius (x y : E) := min ‖x‖ ‖y‖
def unitVec (x : E) := ‖x‖⁻¹ • x
def edit (x y : E) := (radius x y / ‖x‖) • x

omit [NormedSpace ℝ E] in
theorem symmetric (x y : E) : radius x y = radius y x := min_comm _ _
omit [NormedSpace ℝ E] in
theorem nonneg (x y : E) : 0 ≤ radius x y := le_min (norm_nonneg _) (norm_nonneg _)

omit [NormedSpace ℝ E] in
theorem no_amplification (x y : E) :
    0 ≤ radius x y / ‖x‖ ∧ radius x y / ‖x‖ ≤ 1 := by
  refine ⟨div_nonneg (nonneg x y) (norm_nonneg _), ?_⟩
  by_cases e : x = 0
  · simp [e]
  exact (div_le_one (norm_pos_iff.mpr e)).mpr (min_le_left _ _)

theorem edit_norm (x y : E) : ‖edit x y‖ = radius x y := by
  rw [edit, norm_smul, Real.norm_of_nonneg (no_amplification x y).1]
  by_cases e : x = 0
  · simp [e, radius]
  exact div_mul_cancel₀ _ (norm_ne_zero_iff.mpr e)

theorem shorter {x y : E} (h : ‖x‖ ≤ ‖y‖) : edit x y = x := by
  by_cases e : x = 0
  · simp [e, edit]
  rw [edit, radius, min_eq_left h, div_self (norm_ne_zero_iff.mpr e), one_smul]

theorem matched (x y : E) : ‖edit x y‖ = ‖edit y x‖ := by
  rw [edit_norm, edit_norm, symmetric]

theorem vanishes (x y : E) : edit x y = 0 ↔ x = 0 ∨ y = 0 := by
  rw [← norm_eq_zero, edit_norm, radius]
  constructor
  · intro h
    by_contra! hn
    exact (lt_min (norm_pos_iff.mpr hn.1) (norm_pos_iff.mpr hn.2)).ne' h
  · rintro (rfl|rfl)
    · simp
    · simp

theorem normalized (x y : E) : edit x y = radius x y • unitVec x := by
  rw [edit, unitVec, smul_smul, div_eq_mul_inv]

theorem direction {x y : E} (h : 0 < radius x y) : unitVec (edit x y) = unitVec x := by
  rw [unitVec, edit_norm, normalized, inv_smul_smul₀ h.ne']

theorem norm_error (x y a b : E) :
    |‖edit x y + a‖ - ‖edit y x + b‖| ≤ ‖a‖ + ‖b‖ := by
  have f := abs_norm_sub_norm_le (edit x y + a) (edit x y)
  have g := abs_norm_sub_norm_le (edit y x + b) (edit y x)
  rw [add_sub_cancel_left, matched] at f
  rw [add_sub_cancel_left] at g
  refine (abs_sub_le _ ‖edit y x‖ _).trans ?_
  rw [abs_sub_comm ‖edit y x‖]
  exact add_le_add f g

section Orthogonal
variable {D : Type*} [Fintype D]
def rotate (π : Equiv.Perm D) (s x : D → ℝ) (i : D) := s i * x (π i)
def dot (x y : D → ℝ) := ∑ i, x i * y i
def length (x : D → ℝ) := Real.sqrt (dot x x)
def cosine (x y : D → ℝ) := dot x y / (length x * length y)

theorem preserves_dot (π : Equiv.Perm D) {s : D → ℝ} (hs : ∀ i, (s i)^2 = 1) (x y : D → ℝ) :
    dot (rotate π s x) (rotate π s y) = dot x y := by
  unfold dot rotate
  refine Eq.trans ?_ (Equiv.sum_comp π (fun i => x i * y i))
  apply Finset.sum_congr rfl
  intro i _
  rw [show s i * x (π i) * (s i * y (π i)) = (s i)^2 * (x (π i) * y (π i)) by ring,
      hs, one_mul]

theorem shared_geometry (π : Equiv.Perm D) {s : D → ℝ} (hs : ∀ i, (s i)^2 = 1) (x y : D → ℝ) :
    length (rotate π s x) = length x ∧ length (rotate π s y) = length y ∧
    cosine (rotate π s x) (rotate π s y) = cosine x y ∧
    length (rotate π s x - rotate π s y) = length (x-y) := by
  have e : rotate π s x - rotate π s y = rotate π s (x-y) := by
    funext i
    simp [rotate, mul_sub]
  simp only [e, cosine, length, preserves_dot π hs, and_self]

/-- Even a geometry-preserving signed permutation can reverse a fixed linear reader's gap. -/
theorem reversed_reader (g x y : D → ℝ) :
    dot g (rotate (Equiv.refl D) (fun _ => -1) x) -
      dot g (rotate (Equiv.refl D) (fun _ => -1) y) = -(dot g x - dot g y) := by
  simp [dot, rotate, Finset.sum_neg_distrib]
  ring

end Orthogonal

section Sequence
variable {I : Type*} [Fintype I]

def edits (x y : I → E) (i : I) := edit (x i) (y i)
def energy (x y : I → E) := ∑ i, radius (x i) (y i) ^ 2
def projection (g : I → E →L[ℝ] ℝ) (d : I → E) := ∑ i, g i (d i)
def contrast (g : I → E →L[ℝ] ℝ) (x y : I → E) :=
  ∑ i, radius (x i) (y i) * g i (unitVec (x i) - unitVec (y i))
def remainder (F : (I → E) → ℝ) (g : I → E →L[ℝ] ℝ) (d : I → E) :=
  F d - F 0 - projection g d

theorem total_energy (x y : I → E) :
    (∑ i, ‖edits x y i‖^2) = energy x y ∧ (∑ i, ‖edits y x i‖^2) = energy x y := by
  simp only [energy, edits, edit_norm]
  refine ⟨trivial, Finset.sum_congr rfl ?_⟩
  intro i _
  rw [symmetric]

theorem projected_difference (g : I → E →L[ℝ] ℝ) (x y : I → E) :
    projection g (edits x y) - projection g (edits y x) = contrast g x y := by
  rw [projection, projection, contrast, ← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro i _
  simp only [edits, normalized, map_smul, smul_eq_mul, map_sub]
  rw [symmetric (y i) (x i), mul_sub]

theorem exact_gap (F : (I → E) → ℝ) (g : I → E →L[ℝ] ℝ) (x y : I → E) :
    F (edits x y) - F (edits y x) =
    contrast g x y + remainder F g (edits x y) - remainder F g (edits y x) := by
  rw [← projected_difference, remainder, remainder]
  ring

theorem gap_bound (F : (I → E) → ℝ) (g : I → E →L[ℝ] ℝ) (x y : I → E)
    {K L : ℝ} (hx : |remainder F g (edits x y)| ≤ K * ∑ i, ‖edits x y i‖^2)
    (hy : |remainder F g (edits y x)| ≤ L * ∑ i, ‖edits y x i‖^2) :
    |(F (edits x y) - F (edits y x)) - contrast g x y| ≤ (K + L) * energy x y := by
  rw [(total_energy x y).1] at hx
  rw [(total_energy x y).2] at hy
  rw [exact_gap F g, add_mul, show contrast g x y + remainder F g (edits x y)
      - remainder F g (edits y x) - contrast g x y =
      remainder F g (edits x y) - remainder F g (edits y x) by ring]
  exact (abs_sub _ _).trans (add_le_add hx hy)

theorem rounded_gap {A B U V P r a b : ℝ} (h : |A-B-P| ≤ r)
    (hu : |U-A| ≤ a) (hv : |V-B| ≤ b) :
    |U-V-P| ≤ r+a+b := by
  rw [show U-V-P = (A-B-P)+(U-A)-(V-B) by ring]
  exact (abs_sub _ _).trans (add_le_add ((abs_add_le _ _).trans (add_le_add h hu)) hv)

theorem specificity {g s p q r t : ℝ} (hg : |g-p| ≤ r) (hs : |s-q| ≤ t) :
    |(g-s)-(p-q)| ≤ r+t := by
  rw [show g-s-(p-q) = (g-p)-(s-q) by ring]
  exact (abs_sub _ _).trans (add_le_add hg hs)

end Sequence

end
end HeadMatch
#print axioms HeadMatch.symmetric
#print axioms HeadMatch.nonneg
#print axioms HeadMatch.no_amplification
#print axioms HeadMatch.edit_norm
#print axioms HeadMatch.shorter
#print axioms HeadMatch.matched
#print axioms HeadMatch.vanishes
#print axioms HeadMatch.normalized
#print axioms HeadMatch.direction
#print axioms HeadMatch.norm_error
#print axioms HeadMatch.preserves_dot
#print axioms HeadMatch.shared_geometry
#print axioms HeadMatch.reversed_reader
#print axioms HeadMatch.total_energy
#print axioms HeadMatch.projected_difference
#print axioms HeadMatch.exact_gap
#print axioms HeadMatch.gap_bound
#print axioms HeadMatch.rounded_gap
#print axioms HeadMatch.specificity
