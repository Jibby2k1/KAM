import Mathlib.Data.Real.Sqrt
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Data.Fintype.Pi
import Mathlib.Data.Fintype.EquivFin

noncomputable section
namespace RowSigns
open scoped Classical
variable {I J : Type*} [Fintype I]

def gram (A : I → J → ℝ) (j k : J) := ∑ i, A i j * A i k

theorem gram_fixed (s : I → ℝ) (hs : ∀ i, s i * s i = 1)
    (A : I → J → ℝ) :
    gram (fun i j => s i * A i j) = gram A := by
  funext j k
  unfold gram
  refine Finset.sum_congr rfl (fun i _ => ?_)
  rw [mul_mul_mul_comm, hs i, one_mul]

-- One observed head uses a permutation of a balanced vector.
local instance permFinite : Fintype (Equiv.Perm I) :=
  Fintype.ofInjective (fun p : Equiv.Perm I => (p : I → I)) (by
    intro p q h
    exact Equiv.ext (congrFun h))

def avg (f : Equiv.Perm I → ℝ) : ℝ :=
  (∑ p, f p) / Fintype.card (Equiv.Perm I)

theorem avg_one : avg (fun _ : Equiv.Perm I => 1) = 1 := by
  have h : (Fintype.card (Equiv.Perm I) : ℝ) ≠ 0 := by
    exact_mod_cast (Fintype.card_pos (α := Equiv.Perm I)).ne'
  simp [avg, h]

def reindex (e : Equiv.Perm I) : Equiv.Perm (Equiv.Perm I) where
  toFun p := e.trans p
  invFun p := e.symm.trans p
  left_inv p := Equiv.ext (fun i => by simp)
  right_inv p := Equiv.ext (fun i => by simp)

def corr (s : I → ℝ) (i j : I) := avg (fun p => s (p i) * s (p j))

theorem equal_off (s : I → ℝ) (i j k : I) (ij : i ≠ j) (ik : i ≠ k) :
    corr s i j = corr s i k := by
  classical
  unfold corr avg
  congr 1
  refine Fintype.sum_equiv (reindex (Equiv.swap j k)) _ _ (fun p => ?_)
  change s (p i) * s (p j) = s (p ((Equiv.swap j k) i)) * s (p ((Equiv.swap j k) k))
  rw [Equiv.swap_apply_of_ne_of_ne ij ik, Equiv.swap_apply_right]

theorem sum_zero (s : I → ℝ) (h : ∑ i, s i = 0) (i : I) :
    ∑ j, corr s i j = 0 := by
  unfold corr avg
  simp only [div_eq_mul_inv, ← Finset.sum_mul]
  rw [Finset.sum_comm]
  simp only [← Finset.mul_sum, Equiv.sum_comp, h, mul_zero, Finset.sum_const_zero, zero_mul]

theorem diagonal (s : I → ℝ) (hs : ∀ i, s i * s i = 1) (i : I) :
    corr s i i = 1 := by
  simp only [corr, hs, avg_one]

theorem balanced64 (s : I → ℝ) (hs : ∀ i, s i * s i = 1) (h : ∑ i, s i = 0)
    (hn : Fintype.card I = 64) (i j : I) (ij : i ≠ j) : corr s i j = -1 / 63 := by
  classical
  have f (k : I) : corr s i k = corr s i j +
      (if i = k then 1 - corr s i j else 0) := by
    by_cases e : i = k
    · subst k
      rw [diagonal s hs i, if_pos rfl]
      ring
    · rw [if_neg e, add_zero]
      exact equal_off s i k j e ij
  have a := sum_zero s h i
  rw [Finset.sum_congr rfl (fun k (_ : k ∈ Finset.univ) => f k)] at a
  simp only [Finset.sum_add_distrib, Fintype.sum_ite_eq, Finset.sum_const,
    Finset.card_univ, hn, nsmul_eq_mul] at a
  norm_num at a
  linarith

-- B may be the matrix of pairwise Fisher inner products of row contributions.
def quadratic (B : I → I → ℝ) (v : I → ℝ) :=
  ∑ i, ∑ j, v i * v j * B i j

theorem average_quadratic (s : I → ℝ) (B : I → I → ℝ) :
    avg (fun p => quadratic B (fun i => s (p i))) =
      ∑ i, ∑ j, corr s i j * B i j := by
  unfold quadratic corr avg
  rw [Finset.sum_comm]
  simp only [div_eq_mul_inv, Finset.sum_mul]
  refine Finset.sum_congr rfl (fun i _ => ?_)
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl (fun j _ => ?_)
  refine Finset.sum_congr rfl (fun p _ => ?_)
  ring

theorem mean64 (s : I → ℝ) (hs : ∀ i, s i * s i = 1) (h : ∑ i, s i = 0)
    (hn : Fintype.card I = 64) (B : I → I → ℝ) :
    avg (fun p => quadratic B (fun i => s (p i))) =
      (64 * (∑ i, B i i) - (∑ i, ∑ j, B i j)) / 63 := by
  have term (i j : I) : corr s i j * B i j =
      (if i = j then (64 / 63 : ℝ) * B i j else 0) - (1 / 63 : ℝ) * B i j := by
    by_cases e : i = j
    · subst j
      rw [diagonal s hs i, if_pos rfl]
      ring
    · rw [if_neg e, balanced64 s hs h hn i j e]
      ring
  rw [average_quadratic]
  simp only [term, Finset.sum_sub_distrib, Fintype.sum_ite_eq, ← Finset.mul_sum]
  ring

-- Linear logits with probabilities 1/2, 1/2 at the midpoint.
def binaryFisher (a b : ℝ) :=
  ((a - (a+b)/2)^2 / 2 + (b - (a+b)/2)^2 / 2) / 2

theorem binary_formula (a b : ℝ) : binaryFisher a b = (a-b)^2 / 8 := by
  unfold binaryFisher
  ring

theorem counterexample (A : Bool → Unit → ℝ) (ha : ∀ i, A i () = 1) :
    let s := fun i : Bool => if i then (1 : ℝ) else -1
    gram (fun i j => s i * A i j) = gram A ∧
    binaryFisher (A true ()) (A false ()) = 0 ∧
    binaryFisher (s true * A true ()) (s false * A false ()) = 1/2 := by
  refine ⟨gram_fixed _ (by intro i; cases i <;> norm_num) _, ?_, ?_⟩ <;>
    norm_num [ha, binary_formula]

#print axioms gram_fixed
theorem mean_zero64 (s : I → ℝ) (h : ∑ i, s i = 0)
    (hn : Fintype.card I = 64) (i : I) : avg (fun p => s (p i)) = 0 := by
  have e (k : I) : avg (fun p => s (p k)) = avg (fun p => s (p i)) := by
    unfold avg
    congr 1
    refine Fintype.sum_equiv (reindex (Equiv.swap k i)) _ _ (fun p => ?_)
    change s (p k) = s (p ((Equiv.swap k i) i))
    rw [Equiv.swap_apply_right]
  have z : ∑ k, avg (fun p => s (p k)) = 0 := by
    unfold avg
    simp only [div_eq_mul_inv, ← Finset.sum_mul]
    rw [Finset.sum_comm]
    simp only [Equiv.sum_comp, h, Finset.sum_const_zero, zero_mul]
  rw [Finset.sum_congr rfl (fun k (_ : k ∈ Finset.univ) => e k), Finset.sum_const,
    Finset.card_univ, hn, nsmul_eq_mul] at z
  norm_num at z
  exact z

theorem separate_heads (s : I → ℝ) (h : ∑ i, s i = 0)
    (hn : Fintype.card I = 64) (i j : I) :
    avg (fun p => avg (fun q => s (p i) * s (q j))) = 0 := by
  have e (p : Equiv.Perm I) : avg (fun q => s (p i) * s (q j)) = 0 := by
    rw [show avg (fun q => s (p i) * s (q j)) = s (p i) * avg (fun q => s (q j)) by
      simp only [avg, ← Finset.mul_sum, mul_div_assoc], mean_zero64 s h hn j, mul_zero]
  simp only [e]
  simp [avg]

#print axioms mean_zero64
#print axioms separate_heads
#print axioms avg_one
#print axioms equal_off
#print axioms sum_zero
#print axioms diagonal
#print axioms balanced64
#print axioms average_quadratic
#print axioms mean64
#print axioms binary_formula
#print axioms counterexample
end RowSigns
