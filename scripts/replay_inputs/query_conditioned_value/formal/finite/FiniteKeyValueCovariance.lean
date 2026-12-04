import Mathlib.Data.Real.Basic
import Mathlib.LinearAlgebra.Matrix.Rank
import Mathlib.LinearAlgebra.FiniteDimensional.Lemmas
import Mathlib.Tactic.Ring

/-! Finite-bank identities over exact real arithmetic. -/

namespace FiniteKeyValueCovariance

open scoped BigOperators Matrix

variable {ι α β : Type*} [Fintype ι]

noncomputable def avg (p f : ι → ℝ) : ℝ :=
  ∑ i, p i * f i

private theorem avg_add (p f g : ι → ℝ) :
    avg p (fun i => f i + g i) = avg p f + avg p g := by
  simp only [avg, mul_add, Finset.sum_add_distrib]

private theorem avg_sub (p f g : ι → ℝ) :
    avg p (fun i => f i - g i) = avg p f - avg p g := by
  simp only [avg, mul_sub, Finset.sum_sub_distrib]

private theorem avg_mul (p f : ι → ℝ) (c : ℝ) :
    avg p (fun i => f i * c) = avg p f * c := by
  simp only [avg, ← mul_assoc, Finset.sum_mul]

private theorem mul_avg (p f : ι → ℝ) (c : ℝ) :
    avg p (fun i => c * f i) = c * avg p f := by
  rw [show (fun i => c * f i) = (fun i => f i * c) from funext (fun i => mul_comm _ _)]
  rw [avg_mul, mul_comm]

private theorem avg_const (p : ι → ℝ) (hp : ∑ i, p i = 1) (c : ℝ) :
    avg p (fun _ => c) = c := by
  rw [avg, ← Finset.sum_mul, hp, one_mul]

private theorem centered_scalar (p x y : ι → ℝ) (hp : ∑ i, p i = 1) :
    avg p (fun i => (x i - avg p x) * (y i - avg p y)) =
      avg p (fun i => x i * y i) - avg p x * avg p y := by
  calc
    _ = avg p (fun i => x i * y i - x i * avg p y - avg p x * y i + avg p x * avg p y) := by
      congr 1
      funext i
      ring
    _ = _ := by
      rw [avg_add, avg_sub, avg_sub, avg_mul, mul_avg, avg_const p hp]
      ring

private theorem pairwise_scalar (p x y : ι → ℝ) (hp : ∑ i, p i = 1) :
    avg p (fun i => avg p (fun j => (x i - x j) * (y i - y j))) =
      2 * (avg p (fun i => x i * y i) - avg p x * avg p y) := by
  have hpoint (i : ι) :
      avg p (fun j => (x i - x j) * (y i - y j)) =
        x i * y i - x i * avg p y - avg p x * y i + avg p (fun j => x j * y j) := by
    calc
      _ = avg p (fun j => x i * y i - x i * y j - x j * y i + x j * y j) := by
        congr 1
        funext j
        ring
      _ = _ := by rw [avg_add, avg_sub, avg_sub, avg_const p hp, mul_avg, avg_mul]
  simp only [hpoint]
  rw [avg_add, avg_sub, avg_sub, avg_mul, mul_avg, avg_const p hp]
  ring

/-- Covariance between the key and value coordinates, with slots as the finite index. -/
noncomputable def covariance (p : ι → ℝ) (keys : ι → α → ℝ) (values : ι → β → ℝ) :
    Matrix α β ℝ :=
  fun a b =>
    avg p (fun i => keys i a * values i b) - avg p (fun i => keys i a) * avg p (fun i => values i b)

theorem covariance_eq_centered_outer
    (p : ι → ℝ) (keys : ι → α → ℝ) (values : ι → β → ℝ)
    (hp : ∑ i, p i = 1) (a : α) (b : β) :
    covariance p keys values a b =
      ∑ i, p i * ((keys i a - avg p (fun j => keys j a)) *
        (values i b - avg p (fun j => values j b))) := by
  exact (centered_scalar p (fun i => keys i a) (fun i => values i b) hp).symm

theorem covariance_eq_pairwise_outer
    (p : ι → ℝ) (keys : ι → α → ℝ) (values : ι → β → ℝ)
    (hp : ∑ i, p i = 1) (a : α) (b : β) :
    covariance p keys values a b =
      (1 / 2 : ℝ) * (∑ i, ∑ j, p i * p j * ((keys i a - keys j a) * (values i b - values j b))) := by
  let x : ι → ℝ := fun i => keys i a
  let y : ι → ℝ := fun i => values i b
  have hexpand :
      avg p (fun i => avg p (fun j => (x i - x j) * (y i - y j))) =
        ∑ i, ∑ j, p i * p j * ((x i - x j) * (y i - y j)) := by
    unfold avg
    refine Finset.sum_congr rfl (fun i _ => ?_)
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl (fun j _ => by simp only [mul_assoc])
  have h := pairwise_scalar p x y hp
  rw [hexpand] at h
  change avg p (fun i => x i * y i) - avg p x * avg p y =
    (1 / 2 : ℝ) * (∑ i, ∑ j, p i * p j * ((x i - x j) * (y i - y j)))
  rw [h]
  ring

/-- Columns indexed by records, centered using the same weights as the covariance. -/
noncomputable def centeredColumns (p : ι → ℝ) (x : ι → α → ℝ) : Matrix α ι ℝ :=
  fun a i => x i a - avg p (fun j => x j a)

/-- Transposed centered value columns with a record weight on each row. -/
noncomputable def weightedCenteredRows (p : ι → ℝ) (x : ι → β → ℝ) : Matrix ι β ℝ :=
  fun i b => p i * (x i b - avg p (fun j => x j b))

theorem covariance_eq_product
    (p : ι → ℝ) (keys : ι → α → ℝ) (values : ι → β → ℝ) (hp : ∑ i, p i = 1) :
    covariance p keys values = centeredColumns p keys * weightedCenteredRows p values := by
  ext a b
  rw [covariance_eq_centered_outer p keys values hp, Matrix.mul_apply]
  apply Finset.sum_congr rfl
  intro i _
  dsimp [centeredColumns, weightedCenteredRows]
  ring

theorem centeredColumns_mulVec_weights (p : ι → ℝ) (keys : ι → α → ℝ) (hp : ∑ i, p i = 1) :
    centeredColumns p keys *ᵥ p = 0 := by
  funext a
  let x : ι → ℝ := fun i => keys i a
  change (∑ i, (x i - avg p x) * p i) = 0
  calc
    _ = avg p (fun i => x i - avg p x) := by
      unfold avg
      exact Finset.sum_congr rfl (fun i _ => mul_comm _ _)
    _ = 0 := by rw [avg_sub, avg_const p hp, sub_self]

theorem covariance_rank_le_card_sub_one [Fintype β]
    (p : ι → ℝ) (keys : ι → α → ℝ) (values : ι → β → ℝ) (hp : ∑ i, p i = 1) :
    (covariance p keys values).rank ≤ Fintype.card ι - 1 := by
  classical
  let A := centeredColumns p keys
  rw [covariance_eq_product p keys values hp]
  refine (Matrix.rank_mul_le_left A _).trans ?_
  have hp_ne : p ≠ 0 := by
    intro h
    rw [h] at hp
    simp at hp
  have hmem : p ∈ LinearMap.ker A.mulVecLin :=
    centeredColumns_mulVec_weights p keys hp
  have hker : LinearMap.ker A.mulVecLin ≠ ⊥ := by
    intro h
    exact hp_ne (by simpa [h] using hmem)
  have hpos : 0 < Module.finrank ℝ (LinearMap.ker A.mulVecLin) :=
    Nat.pos_of_ne_zero (fun h => hker (Submodule.finrank_eq_zero.mp h))
  have hr := A.mulVecLin.finrank_range_add_finrank_ker
  change A.rank + Module.finrank ℝ (LinearMap.ker A.mulVecLin) = Module.finrank ℝ (ι → ℝ) at hr
  rw [Module.finrank_fintype_fun_eq_card] at hr
  omega

theorem covariance_top_four_rank [Fintype β]
    (p : Fin 4 → ℝ) (keys : Fin 4 → α → ℝ) (values : Fin 4 → β → ℝ)
    (hp : ∑ i, p i = 1) :
    (covariance p keys values).rank ≤ 3 := by
  simpa using covariance_rank_le_card_sub_one p keys values hp

theorem covariance_two_record_factor
    (p : ℝ) (keys : Fin 2 → α → ℝ) (values : Fin 2 → β → ℝ) (a : α) (b : β) :
    covariance (fun i => if i = 0 then p else 1 - p) keys values a b =
      p * (1 - p) * (keys 0 a - keys 1 a) * (values 0 b - values 1 b) := by
  simp [covariance, avg, Fin.sum_univ_two]
  ring

end FiniteKeyValueCovariance

#print axioms FiniteKeyValueCovariance.covariance_eq_centered_outer
#print axioms FiniteKeyValueCovariance.covariance_eq_pairwise_outer
#print axioms FiniteKeyValueCovariance.covariance_eq_product
#print axioms FiniteKeyValueCovariance.centeredColumns_mulVec_weights
#print axioms FiniteKeyValueCovariance.covariance_rank_le_card_sub_one
#print axioms FiniteKeyValueCovariance.covariance_top_four_rank
#print axioms FiniteKeyValueCovariance.covariance_two_record_factor
