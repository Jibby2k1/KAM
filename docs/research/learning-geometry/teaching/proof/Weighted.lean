import Contrast

noncomputable section
namespace ByKey
open Finset SetMass Gain

variable {I G : Type} [Fintype I] [Fintype G] [DecidableEq G]

def cell (g : I → G) (k : G) := univ.filter fun i => g i = k

def mass (g : I → G) (w : I → ℝ) (k : G) := ∑ i ∈ cell g k, w i

def mean (g : I → G) (w x : I → ℝ) (k : G) :=
  (∑ i ∈ cell g k, w i * x i) / mass g w k

def dev (g : I → G) (w x : I → ℝ) (i : I) := x i - mean g w x (g i)

def across (g : I → G) (w e h : I → ℝ) :=
  ∑ k, mass g w k * mean g w e k * mean g w h k

def inside (g : I → G) (w e h : I → ℝ) :=
  ∑ i, w i * dev g w e i * dev g w h i

omit [Fintype G] in
theorem weighted_total (g : I → G) (w x : I → ℝ) (k : G) (hw : ∀ i, 0 ≤ w i) :
    (∑ i ∈ cell g k, w i * x i) = mass g w k * mean g w x k := by
  by_cases hz : mass g w k = 0
  · rw [hz, zero_mul]
    have h0 := (sum_eq_zero_iff_of_nonneg (s := cell g k) (f := w)
      (fun i _ => hw i)).mp hz
    exact sum_eq_zero fun i hi => by rw [h0 i hi, zero_mul]
  rw [mean, mul_div_cancel₀ _ hz]

theorem by_cell (g : I → G) (w x : I → ℝ) (b : G → ℝ) (hw : ∀ i, 0 ≤ w i) :
    (∑ i, w i * x i * b (g i)) = ∑ k, mass g w k * mean g w x k * b k := by
  rw [← sum_fiberwise univ g]
  apply sum_congr rfl
  intro k _
  rw [← weighted_total _ _ _ _ hw, sum_mul]
  exact sum_congr rfl fun i hi => by rw [(mem_filter.mp hi).2]

theorem weighted_center (g : I → G) (w e h : I → ℝ) (hw : ∀ i, 0 ≤ w i) :
    (∑ i, w i * e i * dev g w h i) = inside g w e h := by
  have hz : ∑ i, w i * dev g w h i * mean g w e (g i) = 0 := by
    rw [← sum_fiberwise univ g]
    apply sum_eq_zero
    intro k _
    calc
      _ = ∑ i ∈ cell g k, w i * (h i - mean g w h k) * mean g w e k := by
        exact sum_congr rfl fun i hi => by rw [dev, (mem_filter.mp hi).2]
      _ = 0 := by
        simp only [← sum_mul, mul_sub, sum_sub_distrib]
        rw [weighted_total g w h k hw]
        simp [mass]
  calc
    _ = (∑ i, w i * e i * dev g w h i) -
        ∑ i, w i * dev g w h i * mean g w e (g i) := by rw [hz,sub_zero]
    _ = inside g w e h := by
      rw [← sum_sub_distrib, inside]
      apply sum_congr rfl
      intro i _
      unfold dev
      ring

theorem weighted_split (g : I → G) (w e h : I → ℝ) (hw : ∀ i, 0 ≤ w i) :
    (∑ i, w i * e i * h i) = across g w e h + inside g w e h := by
  rw [across, ← by_cell g w e (mean g w h) hw, ← weighted_center g w e h hw,
    ← sum_add_distrib]
  apply sum_congr rfl
  intro i _
  unfold dev
  ring

variable {V : Type} [Fintype V] [DecidableEq V]

theorem weighted_gain (g : I → G) (r : I → Row V) (w h : I → ℝ)
    (hw : ∀ i, 0 ≤ w i) (t : ℝ) :
    categorical r w h t =
    t * (across g w (err r) h + inside g w (err r) h) - penalty w (logits r) h t := by
  rw [exact_change, ← weighted_split g w _ h hw]
  rfl

theorem weighted_direction (g : I → G) (r : I → Row V) (w h : I → ℝ)
    (hw : ∀ i, 0 ≤ w i) :
    (∃ t, 0 < t ∧ 0 < categorical r w (dev g w h) t) ↔
      0 < inside g w (err r) h := by
  rw [positive_iff _ _ _ hw, ← weighted_center g w _ h hw]
  rfl

#print axioms weighted_total
#print axioms by_cell
#print axioms weighted_center
#print axioms weighted_split
#print axioms weighted_gain
#print axioms weighted_direction
end ByKey
