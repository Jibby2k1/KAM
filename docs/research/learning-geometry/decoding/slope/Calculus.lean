import Slope

noncomputable section
namespace Broad
open Finset Filter
variable {X F : Type} [Fintype X] [Fintype F]

def first (v : X → ℝ) (φ : X → F → ℝ) (s : ℝ) :=
  pair v (fun x y => Real.exp (-s * distance φ x y) * (-distance φ x y))

theorem slope_at (v : X → ℝ) (φ : X → F → ℝ) (s : ℝ) :
    HasDerivAt (kernelSum v φ) (first v φ s) s := by
  unfold first pair
  apply HasDerivAt.fun_sum
  intro x _
  apply HasDerivAt.fun_sum
  intro y _
  have h := ((((hasDerivAt_id' s).neg).mul_const (distance φ x y)).exp).const_mul
    (v x * v y)
  simpa only [Pi.neg_apply, neg_mul, one_mul] using h

theorem second_at_zero (v : X → ℝ) (φ : X → F → ℝ) :
    HasDerivAt (first v φ) (pair v (fun x y => distance φ x y ^ 2)) 0 := by
  unfold pair
  apply HasDerivAt.fun_sum
  intro x _
  apply HasDerivAt.fun_sum
  intro y _
  have h := (((((hasDerivAt_id' (0 : ℝ)).neg).mul_const
    (distance φ x y)).exp).mul_const (-distance φ x y)).const_mul (v x * v y)
  simpa only [Pi.neg_apply, neg_zero, zero_mul, Real.exp_zero, one_mul, neg_mul,
    mul_neg, neg_neg, sq] using h

/-- At zero numerator and slope the denominator and outer log contribute only scaling. -/
theorem normalized_second (n d n' d' : ℝ → ℝ) (u v : ℝ)
    (hn : ∀ x, HasDerivAt n (n' x) x) (hd : ∀ x, HasDerivAt d (d' x) x)
    (hnn : HasDerivAt n' u 0) (hdd : HasDerivAt d' v 0)
    (hz : n 0 = 0) (hs : n' 0 = 0) (hpos : d 0 ≠ 0) :
    HasDerivAt (deriv (fun s => Real.log (1 + n s / d s))) (u / d 0) 0 := by
  let r := fun s => 1 + n s / d s
  let q := fun s => (n' s * d s - n s * d' s) / d s ^ 2
  have hr (x : ℝ) (hx : d x ≠ 0) : HasDerivAt r (q x) x :=
    ((hn x).fun_div (hd x) hx).const_add 1
  have hrz : r 0 = 1 := by simp [r, hz]
  have hqz : q 0 = 0 := by simp [q, hz, hs]
  have hq : HasDerivAt q (u / d 0) 0 := by
    have he := ((hnn.mul (hd 0)).sub ((hn 0).mul hdd)).fun_div ((hd 0).pow 2)
      (by exact pow_ne_zero 2 hpos)
    simp only [Pi.pow_apply, Pi.mul_apply, Pi.sub_apply, hs, hz, zero_mul, sub_zero, add_zero] at he
    convert he using 1
    field_simp
  have he := hq.fun_div (hr 0 hpos) (by rw [hrz]; exact one_ne_zero)
  rw [hqz, hrz, mul_one, zero_mul, sub_zero, one_pow, div_one] at he
  apply he.congr_of_eventuallyEq
  filter_upwards [(hd 0).continuousAt.eventually_ne hpos,
    (hr 0 hpos).continuousAt.eventually_ne (by rw [hrz]; exact one_ne_zero)] with x dx rx
  exact ((hr x dx).log rx).deriv

#print axioms slope_at
#print axioms second_at_zero
#print axioms normalized_second

end Broad
