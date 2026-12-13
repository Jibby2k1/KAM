import Mathlib.Data.Real.Sqrt
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

noncomputable section
namespace KeyGradient
abbrev Vec (D : Type*) := D → ℝ
variable {D I : Type*} [Fintype D] [Fintype I]
def dot (x y : Vec D) := ∑ i, x i * y i
def sq (x : Vec D) := dot x x
def times (c : ℝ) (x : Vec D) : Vec D := fun i => c * x i
def edit (x k : Vec D) (b : ℝ) : Vec D := x - times b k

theorem dot_sym (x y : Vec D) : dot x y = dot y x := by
  simp only [dot, mul_comm]
theorem dot_sub (x y z : Vec D) : dot (x - y) z = dot x z - dot y z := by
  simp only [dot, Pi.sub_apply, sub_mul, Finset.sum_sub_distrib]
theorem dot_times (x y : Vec D) (c : ℝ) : dot (times c x) y = c * dot x y := by
  simp only [dot, times, mul_assoc, Finset.mul_sum]
theorem dot_edit (x k u : Vec D) (b : ℝ) : dot (edit x k b) u = dot x u - b * dot k u := by
  rw [edit, dot_sub, dot_times]
theorem sq_times (x : Vec D) (c : ℝ) : sq (times c x) = c ^ 2 * sq x := by
  rw [sq, dot_times, dot_sym, dot_times, sq]
  ring
theorem sq_edit (x k : Vec D) (b : ℝ) :
    sq (edit x k b) = sq x - 2*b*dot x k + b^2*sq k := by
  rw [sq, dot_edit, dot_sym x, dot_edit, dot_sym k (edit x k b), dot_edit,
    dot_sym k x, sq, sq]
  ring

section Signal
variable (q : I → Vec D) (g : I → ℝ) (k : Vec D)
def stop (q : I → Vec D) (g : I → ℝ) : Vec D := fun j => ∑ i, g i * q i j
def live (q : I → Vec D) (g : I → ℝ) (k : Vec D) : Vec D :=
  fun j => ∑ i, g i * (q i j - k j)
def signal (q : I → Vec D) (g : I → ℝ) (k : Vec D) :=
  ∑ i, g i * (dot (q i) k - sq k / 2)

omit [Fintype D] in
theorem live_formula : live q g k = edit (stop q g) k (∑ i, g i) := by
  ext j
  simp only [live, edit, stop, times, Pi.sub_apply, mul_sub, Finset.sum_sub_distrib,
    Finset.sum_mul]

theorem stop_dot (h : Vec D) : dot (stop q g) h = ∑ i, g i * dot (q i) h := by
  simp only [stop, dot, Finset.sum_mul, Finset.mul_sum, mul_assoc]
  exact Finset.sum_comm

theorem signal_expansion (h : Vec D) :
    signal q g (k + h) - signal q g k =
      dot (live q g k) h - (∑ i, g i) * sq h / 2 := by
  have add (x y z : Vec D) : dot (x+y) z = dot x z + dot y z := by
    simp only [dot, Pi.add_apply, add_mul, Finset.sum_add_distrib]
  have aux (x : Vec D) : dot x (k+h) = dot x k + dot x h := by
    rw [dot_sym, add, dot_sym k, dot_sym h]
  rw [live_formula, dot_edit, stop_dot]
  simp only [signal, sq, aux, add, dot_sym h k, mul_sub, Finset.sum_sub_distrib,
    mul_add, Finset.sum_add_distrib, ← Finset.sum_mul]
  ring

omit [Fintype D] in
theorem shift_live (u : Vec D) : live (fun i => q i + u) g (k+u) = live q g k := by
  ext j
  simp only [live, Pi.add_apply, add_sub_add_right_eq_sub]
omit [Fintype D] in
theorem shift_stop (u : Vec D) :
    stop (fun i => q i + u) g = stop q g + times (∑ i, g i) u := by
  ext j
  simp only [stop, times, Pi.add_apply, mul_add, Finset.sum_add_distrib, Finset.sum_mul]
end Signal

section Plane
variable (x k u : Vec D) (b : ℝ)
theorem tangent (hu : dot k u = 0) : dot (edit x k b) u = dot x u := by
  rw [dot_edit,hu,mul_zero,sub_zero]
theorem scale_change :
    sq (edit x k b) - sq x = b * (b * sq k - 2 * dot x k) := by
  rw [sq_edit]
  ring

def coeff (x k : Vec D) := dot x k / sq k
def tangential (x k : Vec D) := edit x k (coeff x k)
def reflect (x k : Vec D) := edit x k (2 * coeff x k)
theorem perpendicular (hk : sq k ≠ 0) : dot (tangential x k) k = 0 := by
  rw [tangential, dot_edit, coeff, ← sq, div_mul_cancel₀ _ hk, sub_self]
theorem radial_shift (hk : sq k ≠ 0) :
    coeff (edit x k b) k = coeff x k - b := by
  rw [coeff, dot_edit, ← sq, coeff]
  field_simp
theorem tangent_same (hk : sq k ≠ 0) :
    tangential (edit x k b) k = tangential x k := by
  rw [tangential,radial_shift x k b hk]
  ext j
  simp only [tangential,edit,times,Pi.sub_apply]
  ring
theorem mirror_radial (hk : sq k ≠ 0) : coeff (reflect x k) k = -coeff x k := by
  rw [reflect,radial_shift x k _ hk]
  ring
theorem mirror_tangent (hk : sq k ≠ 0) :
    tangential (reflect x k) k = tangential x k := tangent_same x k _ hk
theorem mirror_alternatives (hk : sq k ≠ 0) :
    sq (edit x k b) = sq x ↔ b = 0 ∨ b = 2 * coeff x k := by
  rw [← sub_eq_zero,scale_change,mul_eq_zero,sub_eq_zero,coeff]
  exact or_congr Iff.rfl (by rw [← mul_div_assoc, eq_div_iff hk])
theorem mirror_energy (hk : sq k ≠ 0) : sq (reflect x k) = sq x :=
  (mirror_alternatives x k _ hk).mpr (Or.inr rfl)
end Plane

section Swap
variable (x y k u : Vec D) (b : ℝ)
def len (x : Vec D) := Real.sqrt (sq x)
def swap (x y : Vec D) := times (len y / len x) x

theorem square_len : len x ^ 2 = sq x :=
  Real.sq_sqrt (Finset.sum_nonneg fun _ _ => mul_self_nonneg _)
theorem swap_energy (hx : len x ≠ 0) : sq (swap x y) = sq y := by
  rw [swap, sq_times, div_pow, ← square_len x, div_mul_cancel₀ _ (pow_ne_zero 2 hx),
    square_len]
theorem swap_self (hx : len x ≠ 0) : swap x x = x := by
  ext j
  simp only [swap, div_self hx, times, one_mul]
theorem swap_pair (hx : len x ≠ 0) (hy : len y ≠ 0) :
    dot (swap x y) (swap y x) = dot x y := by
  rw [swap, swap, dot_times, dot_sym x, dot_times, dot_sym y]
  field_simp
theorem tangent_swaps (hu : dot k u = 0) :
    dot (swap x (edit x k b)) u = len (edit x k b) / len x * dot x u ∧
    dot (swap (edit x k b) x) u = len x / len (edit x k b) * dot x u := by
  simp only [swap, dot_times, tangent x k u b hu, and_self]
theorem factorial_interaction (hx : len x ≠ 0) (hy : len y ≠ 0) :
    y - swap y x - swap x y + x =
      times (len y - len x) (times (1 / len y) y - times (1 / len x) x) := by
  ext j
  simp only [swap, times, Pi.sub_apply, Pi.add_apply]
  field_simp
  ring
theorem alignment_deficit (hx : len x ≠ 0) :
    2 * (sq y - dot (swap x y) y) = sq (y - swap x y) := by
  have h := swap_energy x y hx
  unfold sq at h ⊢
  rw [dot_sub, dot_sym y (y - swap x y), dot_sub, dot_sym (swap x y) (y - swap x y), dot_sub, h,
    dot_sym y (swap x y)]
  ring
theorem area_formula :
    sq x * sq (edit x k b) - (dot (edit x k b) x)^2 =
      b^2 * (sq x * sq k - (dot k x)^2) := by
  rw [sq_edit, dot_edit, dot_sym k x]
  unfold sq
  ring

theorem distance_split (hx : len x ≠ 0) (hy : len y ≠ 0) :
    sq (y - x) = (len y - len x)^2 + (len x / len y) * sq (y - swap x y) := by
  have aux : sq (y - x) = sq y + sq x - 2 * dot x y := by
    unfold sq
    rw [dot_sub, dot_sym y (y - x), dot_sub, dot_sym x (y - x), dot_sub, dot_sym y x]
    ring
  rw [aux, ← alignment_deficit x y hx, swap, dot_times, ← square_len y, ← square_len x]
  field_simp
  ring

theorem penalty_split (hx : len x ≠ 0) (hy : len (edit x k b) ≠ 0) :
    b^2 * sq k = (len (edit x k b) - len x)^2 +
      (len x / len (edit x k b)) * sq (edit x k b - swap x (edit x k b)) := by
  rw [← distance_split x _ hx hy]
  have rel : edit x k b - x = times (-b) k := by
    ext i
    simp only [Pi.sub_apply,edit,times]
    ring
  rw [rel,sq_times,neg_sq]

def safeSwap (x y : Vec D) : Vec D := if len x = 0 then y else swap x y
theorem safe_energy : sq (safeSwap x y) = sq y := by
  unfold safeSwap
  split
  · rfl
  · exact swap_energy _ _ (by assumption)

theorem reflection_alignment (hk : sq k ≠ 0) :
    dot (reflect y k) y * sq k = sq y * sq k - 2 * (dot y k)^2 := by
  rw [reflect, dot_edit, dot_sym k y, coeff, ← sq]
  field_simp
theorem reflection_negative (hk : 0 < sq k) :
    dot (reflect y k) y < 0 ↔ sq y * sq k < 2 * (dot y k)^2 := by
  rw [← mul_lt_mul_iff_of_pos_right hk, zero_mul, reflection_alignment _ _ hk.ne', sub_neg]
end Swap
end KeyGradient
#print axioms KeyGradient.dot_sym
#print axioms KeyGradient.dot_sub
#print axioms KeyGradient.dot_times
#print axioms KeyGradient.dot_edit
#print axioms KeyGradient.sq_times
#print axioms KeyGradient.sq_edit
#print axioms KeyGradient.live_formula
#print axioms KeyGradient.stop_dot
#print axioms KeyGradient.signal_expansion
#print axioms KeyGradient.shift_live
#print axioms KeyGradient.shift_stop
#print axioms KeyGradient.tangent
#print axioms KeyGradient.scale_change
#print axioms KeyGradient.perpendicular
#print axioms KeyGradient.radial_shift
#print axioms KeyGradient.tangent_same
#print axioms KeyGradient.mirror_radial
#print axioms KeyGradient.mirror_tangent
#print axioms KeyGradient.mirror_alternatives
#print axioms KeyGradient.mirror_energy
#print axioms KeyGradient.square_len
#print axioms KeyGradient.swap_energy
#print axioms KeyGradient.swap_self
#print axioms KeyGradient.swap_pair
#print axioms KeyGradient.tangent_swaps
#print axioms KeyGradient.factorial_interaction
#print axioms KeyGradient.alignment_deficit
#print axioms KeyGradient.area_formula
#print axioms KeyGradient.distance_split
#print axioms KeyGradient.penalty_split
#print axioms KeyGradient.safe_energy
#print axioms KeyGradient.reflection_alignment
#print axioms KeyGradient.reflection_negative
