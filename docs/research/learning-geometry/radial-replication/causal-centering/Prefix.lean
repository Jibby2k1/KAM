import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/- Prior-mean centering, with the first correction anchored at zero.
   Index i is zero-based. The state mean x i contains exactly i past inputs. -/
noncomputable section
namespace Prefix
open Finset

def mean (x : ℕ → ℝ) (n : ℕ) := (∑ i ∈ range n, x i) / (n : ℝ)

def change (x : ℕ → ℝ) (i : ℕ) := if i = 0 then 0 else x i - mean x i

def weight (i : ℕ) := (i : ℝ) / ((i : ℝ) + 1)

def offline (x : ℕ → ℝ) (n : ℕ) := ∑ i ∈ range n, (x i - mean x n)^2

def online (x : ℕ → ℝ) (n : ℕ) := ∑ i ∈ range n, (change x i)^2

theorem reconstruct (x : ℕ → ℝ) (n : ℕ) :
    (n : ℝ) * mean x n = ∑ i ∈ range n, x i := by
  by_cases hn : n = 0
  · simp [hn]
  · unfold mean
    have h : (n : ℝ) ≠ 0 := by exact_mod_cast hn
    field_simp

theorem update (x : ℕ → ℝ) (n : ℕ) :
    mean x (n+1) = mean x n + (x n - mean x n) / ((n : ℝ) + 1) := by
  have h := reconstruct x (n+1)
  rw [sum_range_succ, ← reconstruct x n, Nat.cast_add, Nat.cast_one] at h
  have hp : (n : ℝ) + 1 ≠ 0 := by positivity
  field_simp
  nlinarith only [h]

theorem causal (x y : ℕ → ℝ) (i : ℕ) (h : ∀ j ≤ i, x j = y j) :
    change x i = change y i := by
  have he : mean x i = mean y i := by
    unfold mean
    rw [sum_congr (s₁ := range i) (s₂ := range i) (f := x) (g := y) rfl
      (fun j hj => h j (mem_range.mp hj).le)]
  unfold change
  rw [he,h i le_rfl]

theorem translate (x : ℕ → ℝ) (b : ℝ) (i : ℕ) :
    change (fun j => x j + b) i = change x i := by
  by_cases hi : i = 0
  · simp [change,hi]
  · have h : (i : ℝ) ≠ 0 := by exact_mod_cast hi
    simp only [change,if_neg hi,mean,sum_add_distrib,sum_const,card_range,nsmul_eq_mul]
    field_simp
    ring

theorem energy_identity (x : ℕ → ℝ) (n : ℕ) :
    offline x n = (∑ i ∈ range n, (x i)^2) - (n : ℝ) * (mean x n)^2 := by
  simp only [offline,sub_sq,sum_add_distrib,sum_sub_distrib,sum_const,
    card_range,nsmul_eq_mul,← sum_mul,← mul_sum,← reconstruct x n]
  ring

theorem incremental (x : ℕ → ℝ) (n : ℕ) :
    offline x (n+1) = offline x n + weight n * (change x n)^2 := by
  by_cases hn : n = 0
  · simp [hn,offline,mean,weight]
  rw [energy_identity,energy_identity,update,sum_range_succ,Nat.cast_add,Nat.cast_one]
  simp only [weight,change,if_neg hn]
  have hp : (n : ℝ) + 1 ≠ 0 := by positivity
  field_simp
  ring

theorem weighted (x : ℕ → ℝ) (n : ℕ) :
    offline x n = ∑ i ∈ range n, weight i * (change x i)^2 := by
  induction n with
  | zero => simp [offline]
  | succ n ih => rw [incremental,ih,sum_range_succ]

theorem bounds (x : ℕ → ℝ) (n : ℕ) :
    offline x n ≤ online x n ∧ online x n ≤ 2 * offline x n := by
  rw [weighted,online,mul_sum]
  constructor
  · apply sum_le_sum
    intro i _
    have h : weight i ≤ 1 := (div_le_one (by positivity : (0:ℝ) < i+1)).mpr (by linarith)
    exact mul_le_of_le_one_left (sq_nonneg _) h
  · apply sum_le_sum
    intro i _
    by_cases hi : i = 0
    · simp [hi,change]
    have h : (1 : ℝ) ≤ i := by exact_mod_cast Nat.one_le_iff_ne_zero.mpr hi
    have hw : (1:ℝ)/2 ≤ weight i := by
      unfold weight
      apply (div_le_div_iff₀ (by norm_num) (by positivity)).mpr
      linarith
    rw [← mul_assoc]
    exact le_mul_of_one_le_left (sq_nonneg _) (by linarith)

theorem sharp :
    ∃ (x : ℕ → ℝ), 0 < offline x 2 ∧ online x 2 = 2 * offline x 2 := by
  refine ⟨fun i => i, ?_⟩
  norm_num [offline,online,mean,change,sum_range_succ]

theorem excess (x : ℕ → ℝ) (n : ℕ) :
    online x n - offline x n =
      ∑ i ∈ range n, (change x i)^2 / ((i : ℝ) + 1) := by
  rw [weighted,online,← sum_sub_distrib]
  apply sum_congr rfl
  intro i _
  unfold weight
  have hp : (i : ℝ) + 1 ≠ 0 := by positivity
  field_simp
  ring

theorem causal_increments (x : ℕ → ℝ) (n : ℕ) (hn : n ≠ 0) :
    mean x (n+1) = mean x n + change x n / ((n : ℝ) + 1) := by
  rw [update]
  simp only [change,if_neg hn]

theorem covariation (x y : ℕ → ℝ) (n : ℕ) :
    ∑ i ∈ range n, (x i - mean x n) * (y i - mean y n) =
      ∑ i ∈ range n, weight i * change x i * change y i := by
  let z := fun i => x i + y i
  have hmean (k : ℕ) : mean z k = mean x k + mean y k := by
    simp only [z,mean,sum_add_distrib,add_div]
  have hchange (i : ℕ) : change z i = change x i + change y i := by
    simp only [change,hmean]
    split
    · simp
    · dsimp [z]
      ring
  have h1 : offline z n = offline x n + offline y n +
      2 * ∑ i ∈ range n, (x i - mean x n) * (y i - mean y n) := by
    unfold offline
    rw [hmean,mul_sum,← sum_add_distrib,← sum_add_distrib]
    exact sum_congr rfl fun i _ => by dsimp [z]; ring
  have h2 : offline z n = offline x n + offline y n +
      2 * ∑ i ∈ range n, weight i * change x i * change y i := by
    rw [weighted,weighted,weighted,mul_sum,← sum_add_distrib,← sum_add_distrib]
    exact sum_congr rfl fun i _ => by rw [hchange]; ring
  linarith only [h1,h2]

end Prefix
end

#print axioms Prefix.reconstruct
#print axioms Prefix.update
#print axioms Prefix.causal
#print axioms Prefix.translate
#print axioms Prefix.energy_identity
#print axioms Prefix.incremental
#print axioms Prefix.weighted
#print axioms Prefix.bounds
#print axioms Prefix.sharp
#print axioms Prefix.excess
#print axioms Prefix.causal_increments
#print axioms Prefix.covariation
