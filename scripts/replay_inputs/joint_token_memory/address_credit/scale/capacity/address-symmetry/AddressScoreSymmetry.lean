import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Data.Real.Sqrt
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace AddressScoreSymmetry

noncomputable section

variable {d : Type*} [Fintype d]

def dot (x y : d → ℝ) : ℝ := ∑ i, x i * y i

def cosine (x y : d → ℝ) : ℝ :=
  dot x y / (Real.sqrt (dot x x) * Real.sqrt (dot y y))

def squared (x : d → ℝ) (i : d) : ℝ := x i ^ 2

def productScore (x y : d → ℝ) : ℝ :=
  cosine x y + (1 / 4) * cosine (squared x) (squared y)

/-- Every common linear isometry preserves normalized dot scores. The hypothesis
states precisely the inner-product preservation needed by the proof. -/
theorem cosine_of_dot_isometry (T : (d → ℝ) → (d → ℝ))
    (hT : ∀ x y, dot (T x) (T y) = dot x y) (x y : d → ℝ) :
    cosine (T x) (T y) = cosine x y := by
  simp only [cosine, hT]

def signedPerm (e : d ≃ d) (sign x : d → ℝ) (i : d) : ℝ :=
  sign i * x (e i)

theorem dot_signedPerm (e : d ≃ d) (sign : d → ℝ)
    (hs : ∀ i, sign i ^ 2 = 1) (x y : d → ℝ) :
    dot (signedPerm e sign x) (signedPerm e sign y) = dot x y := by
  unfold dot signedPerm
  calc
    (∑ i, sign i * x (e i) * (sign i * y (e i))) =
        ∑ i, x (e i) * y (e i) := by
      apply Finset.sum_congr rfl
      intro i _
      calc
        _ = sign i ^ 2 * (x (e i) * y (e i)) := by ring
        _ = _ := by rw [hs i, one_mul]
    _ = _ := e.sum_comp (fun i => x i * y i)

/-- The nonlinear score, too, is invariant under common coordinate permutations
and coordinate sign flips. -/
theorem productScore_signedPerm (e : d ≃ d) (sign : d → ℝ)
    (hs : ∀ i, sign i ^ 2 = 1) (x y : d → ℝ) :
    productScore (signedPerm e sign x) (signedPerm e sign y) = productScore x y := by
  have commutes (z : d → ℝ) :
      squared (signedPerm e sign z) = signedPerm e (fun _ => 1) (squared z) := by
    funext i
    simp only [squared, signedPerm, mul_pow, hs, one_mul]
  have hu : ∀ _ : d, (1 : ℝ) ^ 2 = 1 := fun _ => by norm_num
  unfold productScore
  rw [cosine_of_dot_isometry _ (dot_signedPerm e sign hs), commutes x, commutes y,
    cosine_of_dot_isometry _ (dot_signedPerm e (fun _ => 1) hu)]

abbrev Plane := Fin 2 → ℝ

def reflect (x : Plane) : Plane :=
  ![(3 * x 0 + 4 * x 1) / 5, (4 * x 0 - 3 * x 1) / 5]

theorem reflect_isometry (x y : Plane) : dot (reflect x) (reflect y) = dot x y := by
  simp only [dot, Fin.sum_univ_two, reflect, Matrix.cons_val_zero, Matrix.cons_val_one]
  ring

def q : Plane := ![2, 1]
def a : Plane := ![1, 0]
def b : Plane := ![3 / 5, 4 / 5]

theorem reflect_fixture :
    reflect q = q ∧ reflect a = b ∧ reflect b = a := by
  refine ⟨?_, ?_, ?_⟩ <;> funext i <;> fin_cases i <;> norm_num [reflect, q, a, b]

/-- The nonlinear score resolves a dot tie in opposite directions under an
orthogonal reflection. The coefficient is the implementation's 1/4. -/
theorem reflected_product_reverses_order :
    cosine q a = cosine q b ∧
    productScore q b < productScore q a ∧
    productScore (reflect q) (reflect a) < productScore (reflect q) (reflect b) := by
  have hd : cosine q a = cosine q b := by
    norm_num [cosine, dot, Fin.sum_univ_two, q, a, b]
  have h17 : 0 < Real.sqrt 17 := Real.sqrt_pos.2 (by norm_num)
  have h337 : 13 / 25 < Real.sqrt (337 / 625) := by
    have hs : (Real.sqrt (337 / 625)) ^ 2 = (337 / 625 : ℝ) := Real.sq_sqrt (by norm_num)
    have hn : 0 ≤ Real.sqrt (337 / 625) := Real.sqrt_nonneg _
    by_contra! h
    nlinarith [mul_self_le_mul_self hn h]
  have hep : cosine (squared q) (squared b) < cosine (squared q) (squared a) := by
    norm_num [cosine, dot, squared, Fin.sum_univ_two, q, a, b]
    have hp : 0 < Real.sqrt (337 / 625) := by linarith
    rw [← Real.sqrt_div (by norm_num : (0 : ℝ) ≤ 337)]
    rw [div_lt_div_iff₀ (mul_pos h17 hp) h17]
    nlinarith [mul_pos h17 (sub_pos.mpr h337)]
  have horder : productScore q b < productScore q a := by
    unfold productScore
    rw [hd]
    linarith
  obtain ⟨hq, ha, hb⟩ := reflect_fixture
  exact ⟨hd, horder, by simpa only [hq, ha, hb] using horder⟩

#print axioms cosine_of_dot_isometry
#print axioms productScore_signedPerm
#print axioms reflect_isometry
#print axioms reflected_product_reverses_order

end

end AddressScoreSymmetry
