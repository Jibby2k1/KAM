import Average

open Equiv Finset Routing
noncomputable section
namespace Donor
attribute [local instance] Routing.permutations

def binary (x : ℝ) := x = 0 ∨ x = 1
def agree (y p : ℝ) := y * p + (1-y) * (1-p)
def spread (p : ℝ) := p * (1-p)
def loss (y p : ℝ) := (p-y)^2

theorem split {y : ℝ} (hy : binary y) (p : ℝ) :
    loss y p = 1 - agree y p - spread p := by
  rcases hy with h|h <;> rw [h] <;> unfold loss agree spread <;> ring

theorem saving {y : ℝ} (hy : binary y) (p q : ℝ) :
    loss y p - loss y q = (agree y q - agree y p) + (spread q - spread p) := by
  rw [split hy, split hy]
  ring

theorem aggregate {Q : Type*} [Fintype Q] (y p q : Q → ℝ) (hy : ∀ i, binary (y i)) :
    avg (fun i => loss (y i) (p i)) - avg (fun i => loss (y i) (q i)) =
      (avg (fun i => agree (y i) (q i)) - avg (fun i => agree (y i) (p i))) +
      (avg (fun i => spread (q i)) - avg (fun i => spread (p i))) := by
  rw [← avg_sub, ← avg_sub (fun i => agree (y i) (q i)), ← avg_sub (fun i => spread (q i)),
    ← avg_add]
  exact congrArg avg (funext fun i => saving (hy i) (p i) (q i))

theorem square_eq {b : ℝ} (hb : binary b) : b*b = b := by
  rcases hb with h|h <;> simp [h]

variable {I J : Type*} [Fintype I] [Fintype J]

theorem commute (f : I → J → ℝ) :
    avg (fun i => ∑ j, f i j) = ∑ j, avg (fun i => f i j) := by
  simp only [avg, div_eq_mul_inv, ← sum_mul]
  rw [sum_comm]

theorem scale (a : ℝ) (f : I → ℝ) :
    avg (fun i => a * f i) = a * avg f := by
  simp only [avg, ← mul_sum, mul_div_assoc]

def size (I : Type*) [Fintype I] : ℝ := Fintype.card I

theorem sum_rate (b : I → ℝ) : ∑ i, b i = size I * avg b := by
  rcases isEmpty_or_nonempty I with h | h
  · simp [avg]
  · have hcard : 0 < Fintype.card I := Fintype.card_pos
    rw [size, avg]
    field_simp

def product (b : I → ℝ) (i j : I) :=
  avg (fun σ : Perm I => b (σ i) * b (σ j))

theorem diagonal (b : I → ℝ) (hb : ∀ i, binary (b i)) (i : I) :
    product b i i = avg b := by
  unfold product
  simp_rw [square_eq (hb _)]
  exact uniform i b

/-- The distinguished index stays fixed while the other slots are exchanged. -/
theorem same_product (b : I → ℝ) (i j l : I) (hj : i ≠ j) (hl : i ≠ l) :
    product b i j = product b i l := by
  classical
  let e : Perm I ≃ Perm I :=
    { toFun := fun σ => (Equiv.swap l j).trans σ
      invFun := fun σ => (Equiv.swap l j).trans σ
      left_inv := by intro σ; apply Equiv.ext; intro x; simp
      right_inv := by intro σ; apply Equiv.ext; intro x; simp }
  unfold product
  rw [← avg_equiv e (fun σ : Perm I => b (σ i) * b (σ l))]
  simp [e, Equiv.swap_apply_of_ne_of_ne hl hj]

theorem product_sum (b : I → ℝ) (i : I) :
    ∑ j, product b i j = avg b * (size I * avg b) := by
  unfold product
  rw [← commute (fun (σ : Perm I) j => b (σ i) * b (σ j))]
  simp_rw [← mul_sum, Equiv.sum_comp]
  rw [avg_mul, uniform, sum_rate]

def forecast (b w : I → ℝ) (σ : Perm I) := ∑ i, w i * b (σ i)
def concentration (w : I → ℝ) := ∑ i, (w i)^2
def uniformWeights (I : Type*) [Fintype I] := fun _ : I => 1 / size I

theorem uniform_forecast (b : I → ℝ) (σ : Perm I) :
    forecast b (uniformWeights I) σ = avg b := by
  unfold forecast uniformWeights
  rw [← mul_sum, Equiv.sum_comp, avg, size]
  ring

theorem mean_forecast (b w : I → ℝ) (hw : ∑ i, w i = 1) :
    avg (forecast b w) = avg b := by
  unfold forecast
  rw [commute]
  simp_rw [scale, uniform]
  rw [← sum_mul, hw, one_mul]

theorem same_agreement (b w : I → ℝ) (hw : ∑ i, w i = 1) (y : ℝ) :
    avg (fun σ => agree y (forecast b w σ)) = agree y (avg b) := by
  letI : Nonempty (Perm I) := ⟨Equiv.refl I⟩
  unfold agree
  rw [avg_add, scale, scale, avg_sub, avg_const, mean_forecast b w hw]

theorem dispersion (w : I → ℝ) (hk : 1 < size I) (hw : ∑ i, w i = 1) :
    size I * concentration w - 1 =
      size I * (∑ i, (w i - uniformWeights I i)^2) := by
  have hs : 0 < size I := by linarith
  have he (i : I) : (w i - uniformWeights I i)^2 =
      ((w i)^2 - w i * (2/size I)) + (1/size I)^2 := by
    unfold uniformWeights
    ring
  simp_rw [he]
  rw [sum_add_distrib, sum_sub_distrib, ← sum_mul, hw, sum_const, card_univ, nsmul_eq_mul]
  change size I * concentration w - 1 =
    size I * (concentration w - 1 * (2/size I) + size I * (1/size I)^2)
  field_simp
  ring

theorem probability (b : I → ℝ) (hb : ∀ i, binary (b i)) :
    0 ≤ avg b ∧ avg b ≤ 1 := by
  rcases isEmpty_or_nonempty I with h | h
  · simp [avg]
  · constructor
    · apply avg_nonneg
      intro i
      rcases hb i with e | e <;> simp [e]
    · refine le_trans (avg_le (g := fun _ => 1) ?_) (avg_const _).le
      intro i
      rcases hb i with e | e <;> simp [e]

end Donor

#print axioms Donor.split
#print axioms Donor.saving
#print axioms Donor.aggregate
#print axioms Donor.square_eq
#print axioms Donor.commute
#print axioms Donor.scale
#print axioms Donor.sum_rate
#print axioms Donor.diagonal
#print axioms Donor.same_product
#print axioms Donor.product_sum
#print axioms Donor.uniform_forecast
#print axioms Donor.mean_forecast
#print axioms Donor.same_agreement
#print axioms Donor.dispersion
#print axioms Donor.probability
