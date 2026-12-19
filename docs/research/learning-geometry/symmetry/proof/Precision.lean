import Training
open Real Finset
noncomputable section
namespace Roles
variable {I C D : Type*}

def gram [Fintype D] (u : I → D → ℝ) (i j : I) := ∑ d, u i d * u j d
def distSq (g : MatrixOn I) (i j : I) := g i i + g j j - 2 * g i j

theorem dist_identity [Fintype D] (u : I → D → ℝ) (i j : I) :
    distSq (gram u) i j = ∑ d, (u i d - u j d)^2 := by
  simp only [distSq, gram, Finset.mul_sum, ← sum_add_distrib, ← sum_sub_distrib]
  apply sum_congr rfl
  intro d _
  ring

def ratio (p x y v w t : ℝ) :=
  4 / 5 + (p * (exp (t * (-x)) + exp (t * (-y))) +
    (1-p) * (exp (t * (-v)) + exp (t * (-w)))) / 10

theorem ratio_zero (p x y v w : ℝ) : ratio p x y v w 0 = 1 := by
  simp only [ratio, zero_mul, exp_zero]
  ring

theorem edge_derivative (x : ℝ) :
    HasDerivAt (fun t : ℝ => exp (t * (-x))) (-x) 0 := by
  simpa using ((hasDerivAt_id' (0 : ℝ)).mul_const (-x)).exp

theorem ratio_derivative (p x y v w : ℝ) :
    HasDerivAt (ratio p x y v w) ((p * (-x - y) + (1-p) * (-v - w)) / 10) 0 := by
  have h := ((edge_derivative x).fun_add (edge_derivative y)).const_mul p
  have k := ((edge_derivative v).fun_add (edge_derivative w)).const_mul (1-p)
  simpa only [ratio, sub_eq_add_neg] using
    (((h.fun_add k).div_const 10).const_add (4/5))

theorem log_derivative (p x y v w : ℝ) :
    HasDerivAt (fun t => log (ratio p x y v w t))
      ((p * (-x - y) + (1-p) * (-v - w)) / 10) 0 := by
  have hn : ratio p x y v w 0 ≠ 0 := by rw [ratio_zero]; exact one_ne_zero
  simpa only [ratio_zero, div_one] using (ratio_derivative p x y v w).log hn

def saving (s g : MatrixOn I) (t : ℝ) (q r a b : I) :=
  let x := distSq g q a
  let y := distSq g r b
  let v := distSq g q b
  let w := distSq g r a
  log (ratio (prob s q r a b) x y v w t) - log (ratio (1/2) x y v w t)

theorem slope_at_zero (s g : MatrixOn I) (q r a b : I) :
    HasDerivAt (fun t => saving s g t q r a b)
      ((1/5) * (query s g q r a b + reference s g q r a b)) 0 := by
  let h := fun p => log_derivative p (distSq g q a) (distSq g r b)
      (distSq g q b) (distSq g r a)
  refine ((h (prob s q r a b)).fun_sub (h (1/2))).congr_deriv ?_
  unfold query reference distSq
  ring

variable [LinearOrder I] [Fintype C]

theorem training_derivative (cells : C → Finset I) (f : ℝ → Term I) (d : Term I)
    (hf : ∀ q r a b, HasDerivAt (fun t => f t q r a b) (d q r a b) 0) :
    HasDerivAt (fun t => train cells (f t)) (train cells d) 0 := by
  have per (c : Finset I) :
      HasDerivAt (fun t => total c (f t)) (total c d) 0 := by
    exact HasDerivAt.fun_sum (u := c.offDiag) fun x _ =>
      HasDerivAt.fun_sum (u := candidates c x) fun y _ =>
        hf x.1 x.2 y.1 y.2
  exact (HasDerivAt.fun_sum (u := univ) fun i _ =>
    (per (cells i)).div_const (arrangements (cells i).card : ℝ)).div_const (rowCount cells : ℝ)

theorem train_add (cells : C → Finset I) (f g : Term I) :
    train cells (fun q r a b => f q r a b + g q r a b) =
      train cells f + train cells g := by
  simp only [train, total, sum_add_distrib, add_div]

theorem train_scale (cells : C → Finset I) (f : Term I) (x : ℝ) :
    train cells (fun q r a b => x * f q r a b) = x * train cells f := by
  simp only [train, total, ← Finset.mul_sum, mul_div_assoc]

theorem training_slope (cells : C → Finset I) (s g : MatrixOn I) :
    HasDerivAt (fun t => train cells (saving s g t))
      ((2 / 5) * train cells (query s g)) 0 := by
  refine (training_derivative cells (saving s g)
    (fun q r a b => (1/5) * (query s g q r a b + reference s g q r a b))
    (slope_at_zero s g)).congr_deriv ?_
  rw [train_scale, train_add, train_equal]
  ring

#print axioms dist_identity
#print axioms ratio_zero
#print axioms edge_derivative
#print axioms ratio_derivative
#print axioms log_derivative
#print axioms slope_at_zero
#print axioms training_derivative
#print axioms train_add
#print axioms train_scale
#print axioms training_slope

end Roles
