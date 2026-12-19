import Precision

open Finset
noncomputable section
namespace Roles

variable {I D C : Type*} [LinearOrder I]

def qSum (c : Finset I) (q : I) (f : Term I) :=
  ∑ r ∈ c.erase q, ∑ p ∈ pairs ((c.erase q).erase r), f q r p.1 p.2

theorem total_per_query (c : Finset I) (f : Term I) :
    total c f = ∑ q ∈ c, qSum c q f := by
  have h : c.offDiag = (c ×ˢ c).filter (fun x => x.2 ≠ x.1) := by
    ext x
    simp [mem_offDiag, and_assoc, ne_comm]
  unfold total
  rw [h, sum_filter, sum_product]
  apply sum_congr rfl
  intro q _
  have er : c.erase q = c.filter (fun j => j ≠ q) := by ext j; simp [and_comm]
  rw [qSum]
  conv => rhs; arg 1; rw [er]
  rw [sum_filter]
  rfl

theorem qsum_one (c : Finset I) (q : I) (hq : q ∈ c) :
    qSum c q (fun _ _ _ _ => 1) = (arrangements c.card : ℝ) := by
  rw [← uniform_count c q hq]
  simp [qSum, Nat.cast_sum]

def correction (c : Finset I) (s : MatrixOn I) (u : I → D → ℝ) (q : I) (d : D) :=
  qSum c q (fun i r a b => (prob s i r a b - 1/2) * (u a d - u b d)) /
    (arrangements c.card : ℝ)

variable [Fintype D]

theorem dot_per_query (c : Finset I) (s : MatrixOn I) (u : I → D → ℝ) (q : I) :
    (∑ d, u q d * correction c s u q d) =
      qSum c q (query s (gram u)) / (arrangements c.card : ℝ) := by
  simp only [correction, div_eq_mul_inv, ← mul_assoc, ← Finset.sum_mul]
  congr 1
  simp only [qSum, Finset.mul_sum]
  rw [sum_comm]
  apply sum_congr rfl
  intro r _
  rw [sum_comm]
  apply sum_congr rfl
  intro p _
  simp only [query, gram, ← sum_sub_distrib, Finset.mul_sum]
  apply sum_congr rfl
  intro d _
  ring

theorem train_corrections [Fintype C] (cells : C → Finset I) (s : MatrixOn I) (u : I → D → ℝ) :
    train cells (query s (gram u)) =
    (∑ i, ∑ q ∈ cells i, ∑ d, u q d * correction (cells i) s u q d) /
      (rowCount cells : ℝ) := by
  simp only [train, total_per_query, dot_per_query, div_eq_mul_inv, ← Finset.sum_mul]

#print axioms total_per_query
#print axioms qsum_one
#print axioms dot_per_query
#print axioms train_corrections

end Roles
