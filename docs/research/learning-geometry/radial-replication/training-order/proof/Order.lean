import Mathlib.Tactic.FieldSimp
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

noncomputable section
namespace OrderCross
open Finset

variable {I J : Type*} [Fintype I] [Fintype J]

def mean (f : I → ℝ) := (∑ i, f i) / Fintype.card I

theorem centered [Nonempty I] (f : I → ℝ) : ∑ i, (f i - mean f) = 0 := by
  have hn : (Fintype.card I : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
  rw [sum_sub_distrib, sum_const, card_univ, nsmul_eq_mul]
  unfold mean
  rw [mul_div_cancel₀ _ hn, sub_self]

variable (x : I → J → ℝ)
def grand := mean (fun i => mean (x i))
def seed (i : I) := mean (x i) - grand x
def order (j : J) := mean (fun i => x i j) - grand x
def interaction (i : I) (j : J) := x i j - grand x - seed x i - order x j

theorem grand_swap : grand x = mean (fun j => mean fun i => x i j) := by
  unfold grand mean
  simp only [div_eq_mul_inv, ← sum_mul]
  rw [sum_comm, mul_right_comm]

theorem seed_sum [Nonempty I] : ∑ i, seed x i = 0 :=
  centered (fun i => mean (x i))

theorem order_sum [Nonempty J] : ∑ j, order x j = 0 := by
  unfold order
  rw [grand_swap]
  exact centered (fun j => mean fun i => x i j)

theorem row_sum [Nonempty J] (i : I) : ∑ j, interaction x i j = 0 := by
  have h (j : J) : interaction x i j = (x i j - mean (x i)) - order x j := by
    unfold interaction seed
    ring
  simp_rw [h]
  rw [sum_sub_distrib, centered, order_sum, sub_zero]

theorem col_sum [Nonempty I] (j : J) : ∑ i, interaction x i j = 0 := by
  have h (i : I) : interaction x i j = (x i j - mean (fun k => x k j)) - seed x i := by
    unfold interaction order
    ring
  simp_rw [h]
  rw [sum_sub_distrib, centered (fun k => x k j), seed_sum, sub_zero]

theorem reconstruct (i : I) (j : J) :
    x i j - grand x = seed x i + order x j + interaction x i j := by
  unfold interaction
  ring

theorem sum_squares [Nonempty I] [Nonempty J] :
    (∑ i, ∑ j, (x i j - grand x)^2) =
      (Fintype.card J : ℝ) * (∑ i, seed x i ^ 2) +
      (Fintype.card I : ℝ) * (∑ j, order x j ^ 2) +
      ∑ i, ∑ j, interaction x i j ^ 2 := by
  have h (i : I) (j : J) : (x i j - grand x)^2 =
      seed x i ^ 2 + order x j ^ 2 + interaction x i j ^ 2 +
      (2 * seed x i) * order x j +
      (2 * seed x i) * interaction x i j +
      (2 * order x j) * interaction x i j := by
    rw [reconstruct]
    ring
  have ho : (∑ i, ∑ j, 2 * order x j * interaction x i j) = 0 := by
    rw [sum_comm]
    simp only [← mul_sum, col_sum, mul_zero, sum_const_zero]
  simp only [h, sum_add_distrib, ho, ← mul_sum, order_sum, row_sum, mul_zero, add_zero,
    sum_const, card_univ, nsmul_eq_mul]

/-- A single crossed resample uses product weights on the original table. -/
theorem crossed_draw (u : I → ℝ) (v : J → ℝ)
    (hu : ∑ i, u i = 1) (hv : ∑ j, v j = 1) :
    (∑ i, ∑ j, u i * v j * x i j) - grand x =
      (∑ i, u i * seed x i) + (∑ j, v j * order x j) +
      ∑ i, ∑ j, u i * v j * interaction x i j := by
  have h (i : I) (j : J) : u i * v j * x i j =
      u i * v j * grand x + u i * seed x i * v j + u i * (v j * order x j) +
        u i * v j * interaction x i j := by
    unfold interaction
    ring
  simp only [h, sum_add_distrib, ← mul_sum, ← sum_mul, hu, hv, mul_one, one_mul]
  ring

/-- Uniform resampling with replacement has this second moment for every
test function, where a is the reciprocal of the number of draws. -/
def Moment {S : Type*} [Fintype S] (p : S → ℝ) (u : S → I → ℝ) (a : ℝ) :=
  ∀ f : I → ℝ, (∑ s, p s * (∑ i, u s i * f i)^2) =
    (1-a) * (mean f)^2 + a * mean (fun i => f i ^ 2)

theorem mean_exchange {S : Type*} [Fintype S] (w : S → ℝ) (f : S → I → ℝ) :
    (∑ s, w s * mean (f s)) = mean (fun i => ∑ s, w s * f s i) := by
  simp only [mean, div_eq_mul_inv, ← mul_assoc, ← sum_mul, mul_sum]
  rw [sum_comm]

theorem mean_combo (a b : ℝ) (f g : I → ℝ) :
    mean (fun i => a * f i + b * g i) = a * mean f + b * mean g := by
  simp only [mean, sum_add_distrib, ← mul_sum, div_eq_mul_inv]
  ring

theorem center_mean [Nonempty I] (f : I → ℝ) (b : ℝ) :
    mean (fun i => f i - b) = mean f - b := by
  have hn : (Fintype.card I : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
  unfold mean
  rw [sum_sub_distrib, sum_const, card_univ, nsmul_eq_mul, sub_div, mul_div_cancel_left₀ _ hn]

theorem square_mean [Nonempty I] [Nonempty J] :
    mean (fun i => mean (fun j => (x i j - grand x)^2)) =
    mean (fun i => seed x i ^ 2) + mean (fun j => order x j ^ 2) +
    mean (fun i => mean (fun j => interaction x i j ^ 2)) := by
  have hi : (Fintype.card I : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
  have hj : (Fintype.card J : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
  simp only [mean, div_eq_mul_inv, ← sum_mul, sum_squares]
  field_simp

theorem crossed_second_moment [Nonempty I] [Nonempty J]
    {S T : Type*} [Fintype S] [Fintype T]
    {p : S → ℝ} {q : T → ℝ} {u : S → I → ℝ} {v : T → J → ℝ} {a b : ℝ}
    (hs : Moment p u a) (ht : Moment q v b) :
    (∑ s, p s * ∑ t, q t *
      (∑ j, v t j * ∑ i, u s i * (x i j - grand x))^2) =
    a * mean (fun i => seed x i ^ 2) + b * mean (fun j => order x j ^ 2) +
    a*b * mean (fun i => mean (fun j => interaction x i j ^ 2)) := by
  have hz : mean (seed x) = 0 := by
    unfold mean
    rw [seed_sum, zero_div]
  have h (s : S) :
      mean (fun j => ∑ i, u s i * (x i j - grand x)) = ∑ i, u s i * seed x i := by
    rw [← mean_exchange (u s) (fun i j => x i j - grand x)]
    simp only [center_mean, seed]
  have hswap : mean (fun j => mean (fun i => (x i j - grand x)^2)) =
      mean (fun i => mean (fun j => (x i j - grand x)^2)) :=
    (grand_swap (fun i j => (x i j - grand x)^2)).symm
  have hg (j : J) : mean (fun i => x i j - grand x) = order x j := by
    rw [center_mean]; rfl
  unfold Moment at hs ht
  simp_rw [ht, h, mul_add, ← mul_assoc]
  rw [sum_add_distrib]
  simp_rw [mul_comm (p _) (1-b), mul_comm (p _) b, mul_assoc]
  rw [← mul_sum, ← mul_sum, hs, hz, mean_exchange]
  simp_rw [hs, hg]
  rw [mean_combo, hswap, square_mean]
  ring

#print axioms centered
#print axioms grand_swap
#print axioms seed_sum
#print axioms order_sum
#print axioms row_sum
#print axioms col_sum
#print axioms reconstruct
#print axioms sum_squares
#print axioms crossed_draw
#print axioms mean_exchange
#print axioms mean_combo
#print axioms center_mean
#print axioms square_mean
#print axioms crossed_second_moment

/-- Represent an ordered resample by a function from draw positions to indices. -/
def drawTotal (f : I → ℝ) {k : ℕ} (s : Fin k → I) := ∑ l, f (s l)

theorem uniform_step {k : ℕ} (f : I → ℝ) (g : ℝ → ℝ) :
    mean (fun s : Fin (k+1) → I => g (drawTotal f s)) =
    mean (fun i => mean (fun t : Fin k → I => g (f i + drawTotal f t))) := by
  let e : I × (Fin k → I) ≃ (Fin (k+1) → I) := Fin.consEquiv (fun _ => I)
  have hs : (∑ s : Fin (k+1) → I, g (drawTotal f s)) =
      ∑ p : I × (Fin k → I), g (f p.1 + drawTotal f p.2) := by
    symm
    apply Fintype.sum_equiv e
    intro p
    change g (f p.1 + drawTotal f p.2) = g (drawTotal f (Fin.cons (α := fun _ => I) p.1 p.2))
    unfold drawTotal
    rw [Fin.sum_univ_succ, Fin.cons_zero]
    simp only [Fin.cons_succ]
  unfold mean
  rw [hs, Fintype.sum_prod_type, ← Fintype.card_congr e, Fintype.card_prod, Nat.cast_mul]
  simp only [div_eq_mul_inv, ← sum_mul, mul_inv_rev, mul_assoc]

theorem avg_const [Nonempty I] (c : ℝ) : mean (fun _ : I => c) = c := by
  have hn : (Fintype.card I : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
  simp only [mean, sum_const, card_univ, nsmul_eq_mul, mul_div_cancel_left₀ _ hn]

theorem avg_add (f g : I → ℝ) :
    mean (fun i => f i + g i) = mean f + mean g := by
  simp only [mean, sum_add_distrib, add_div]

theorem avg_scale (c : ℝ) (f : I → ℝ) :
    mean (fun i => c * f i) = c * mean f := by
  simp only [mean, ← mul_sum, mul_div_assoc]

theorem total_first [Nonempty I] (f : I → ℝ) (k : ℕ) :
    mean (fun s : Fin k → I => drawTotal f s) = (k : ℝ) * mean f := by
  induction k with
  | zero => simp [drawTotal, avg_const]
  | succ k ih =>
    rw [uniform_step f (fun z => z)]
    simp only [avg_add, avg_const, ih, Nat.cast_succ]
    ring

theorem avg_scale_right (c : ℝ) (f : I → ℝ) :
    mean (fun i => f i * c) = mean f * c := by
  simp only [mean, ← sum_mul, div_eq_mul_inv, mul_right_comm _ c]

theorem total_second [Nonempty I] (f : I → ℝ) (k : ℕ) :
    mean (fun s : Fin k → I => drawTotal f s ^ 2) =
      (k : ℝ) * mean (fun i => f i ^ 2) + k * ((k : ℝ) - 1) * (mean f)^2 := by
  induction k with
  | zero => simp [drawTotal, avg_const]
  | succ k ih =>
    rw [uniform_step f (fun z => z ^ 2)]
    simp only [add_sq, avg_add, avg_const, avg_scale, avg_scale_right, total_first, ih, Nat.cast_succ]
    ring

def frequency {k : ℕ} (s : Fin k → I) (i : I) : ℝ := by
  classical
  exact (∑ l, if s l = i then (1 : ℝ) else 0) / k

theorem weighted_total {k : ℕ} (s : Fin k → I) (f : I → ℝ) :
    ∑ i, frequency s i * f i = drawTotal f s / k := by
  classical
  simp only [frequency, div_eq_mul_inv, sum_mul, ite_mul,
    one_mul, zero_mul]
  rw [sum_comm]
  simp only [Fintype.sum_ite_eq, ← mul_sum, drawTotal]
  ring

theorem frequency_sum {k : ℕ} (hk : k ≠ 0) (s : Fin k → I) :
    ∑ i, frequency s i = 1 := by
  simpa [drawTotal, div_self (Nat.cast_ne_zero.mpr hk : (k : ℝ) ≠ 0)] using
    weighted_total s (fun _ => 1)

def uniform (S : Type*) [Fintype S] (_ : S) : ℝ := (Fintype.card S : ℝ)⁻¹

theorem iid_moment [Nonempty I] {k : ℕ} (hk : k ≠ 0) :
    Moment (uniform (Fin k → I)) frequency (k : ℝ)⁻¹ := by
  intro f
  have hn : (k : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hk
  have h (g : (Fin k → I) → ℝ) :
      (∑ s, uniform (Fin k → I) s * g s) = mean g := by
    rw [show uniform (Fin k → I) = fun _ => (Fintype.card (Fin k → I) : ℝ)⁻¹ from rfl]
    simp only [← mul_sum, mean, div_eq_mul_inv]
    ring
  rw [h]
  simp_rw [weighted_total, div_eq_mul_inv, mul_pow, avg_scale_right, total_second]
  field_simp
  ring

/-- Exact bootstrap mean square about the empirical grand mean.
Both draw lengths can differ from the size of the corresponding index set. -/
theorem iid_crossed [Nonempty I] [Nonempty J] {m n : ℕ} (hm : m ≠ 0) (hn : n ≠ 0) :
    (∑ s : Fin m → I, uniform (Fin m → I) s *
      ∑ t : Fin n → J, uniform (Fin n → J) t *
        (∑ j, frequency t j * ∑ i, frequency s i * (x i j - grand x))^2) =
    (m : ℝ)⁻¹ * mean (fun i => seed x i ^ 2) +
    (n : ℝ)⁻¹ * mean (fun j => order x j ^ 2) +
    (m : ℝ)⁻¹ * (n : ℝ)⁻¹ * mean (fun i => mean (fun j => interaction x i j ^ 2)) :=
  crossed_second_moment x (iid_moment hm) (iid_moment hn)

#print axioms uniform_step
#print axioms avg_const
#print axioms avg_add
#print axioms avg_scale
#print axioms total_first
#print axioms avg_scale_right
#print axioms total_second
#print axioms weighted_total
#print axioms frequency_sum
#print axioms iid_moment
#print axioms iid_crossed
end OrderCross
