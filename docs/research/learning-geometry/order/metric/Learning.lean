import Expectation
open Real Finset
noncomputable section
namespace DonorMetric
variable {J V : Type*} [Fintype J] [Fintype V]

def mix (u : J → V → ℝ) (s : J → ℝ) (v : V) := mean s (fun j => u j v)
def offset (u : J → V → ℝ) (v : V) := (∑ j, u j v) / (Fintype.card J : ℝ)
def innovation (u : J → V → ℝ) (s : J → ℝ) (j : J) (v : V) := u j v - mix u s v
def logits (b : V → ℝ) (u : J → V → ℝ) (a : ℝ) (s : J → ℝ) (v : V) :=
  b v + a * (mix u s v - offset u v)
def gain (b : V → ℝ) (u : J → V → ℝ) (a : ℝ) (y : V) (s : J → ℝ) :=
  log (soft (logits b u a s) y) - log (soft b y)
def grad (b : V → ℝ) (u : J → V → ℝ) (a : ℝ) (y : V) (s : J → ℝ) (j : J) :=
  a * soft s j * excess (logits b u a s) y (innovation u s j)

variable (b : V → ℝ) (u : J → V → ℝ) (a : ℝ) (y : V)

theorem gain_shift (s : J → ℝ) (c : ℝ) :
    gain b u a y (fun j => s j + c) = gain b u a y s := by
  have he : logits b u a (fun j => s j + c) = logits b u a s := by
    funext v
    simp only [logits, mix, mean, shift_invariant]
  rw [gain, gain, he]

theorem grad_formula [DecidableEq V] (s : J → ℝ) (j : J) :
    grad b u a y s j = a * soft s j *
      ∑ v, ((if v = y then 1 else 0) - soft (logits b u a s) v) *
        (u j v - mix u s v) := by
  rw [grad, dot_residual]
  rfl

variable [Nonempty J]

theorem zero_sum (s : J → ℝ) : ∑ j, grad b u a y s j = 0 := by
  have hm (v : V) : ∑ j, a * soft s j * innovation u s j v = 0 := by
    simp only [mul_assoc, ← Finset.mul_sum, innovation, mix]
    rw [centered_mean s (fun j => u j v), mul_zero]
  unfold grad
  rw [← excess_linear (logits b u a s) y (fun j => a * soft s j) (innovation u s)]
  simp only [hm, excess, mean, mul_zero, sum_const_zero, sub_self]

theorem identical (s : J → ℝ) (z : V → ℝ) (j : J) :
    grad b (fun _ => z) a y s j = 0 := by
  simp [grad, innovation, mix, mean, excess, ← sum_mul, soft_sum]

theorem uniform_baseline (c : ℝ) : gain b u a y (fun _ => c) = 0 := by
  have h : mix u (fun _ => c) = offset u := by
    funext v
    simp only [mix, mean, offset, soft, mass, sum_const, card_univ, nsmul_eq_mul, ← mul_sum]
    have hn : (Fintype.card J : ℝ) ≠ 0 := (Nat.cast_pos.mpr Fintype.card_pos).ne'
    have he := (exp_pos c).ne'
    field_simp
  have ht : logits b u a (fun _ => c) = b := by funext v; simp [logits, h]
  rw [gain, ht, sub_self]

variable {s : ℝ → J → ℝ} {d : J → ℝ} {x : ℝ}

omit [Fintype V] in
theorem logits_deriv (h : ∀ j, HasDerivAt (fun t => s t j) (d j) x) (v : V) :
    HasDerivAt (fun t => logits b u a (s t) v)
      (∑ j, (a * soft (s x) j * d j) * innovation u (s x) j v) x := by
  have hm := mean_deriv h (fun j => u j v)
  refine (((hm.sub_const (offset u v)).const_mul a).const_add (b v)).congr_deriv ?_
  rw [mul_sum]
  apply sum_congr rfl
  intro j _
  unfold innovation mix
  ring

variable [Nonempty V]

theorem gain_path (h : ∀ j, HasDerivAt (fun t => s t j) (d j) x) :
    HasDerivAt (fun t => gain b u a y (s t)) (∑ j, grad b u a y (s x) j * d j) x := by
  have hd := log_deriv (s := fun t => logits b u a (s t)) (logits_deriv b u a h) y
  refine (hd.sub_const (log (soft b y))).congr_deriv ?_
  rw [excess_linear _ y (fun j => a * soft (s x) j * d j) (innovation u (s x))]
  apply sum_congr rfl
  intro j _
  unfold grad
  ring

theorem score_deriv [DecidableEq J] (z : J → ℝ) (i : J) :
    HasDerivAt (fun t => gain b u a y (along z (fun j => if j = i then 1 else 0) t))
      (grad b u a y z i) 0 := by
  refine (gain_path b u a y (along_deriv z (fun j => if j = i then 1 else 0) 0)).congr_deriv ?_
  simp [along_zero, mul_ite]

end DonorMetric
#print axioms DonorMetric.gain_shift
#print axioms DonorMetric.grad_formula
#print axioms DonorMetric.zero_sum
#print axioms DonorMetric.identical
#print axioms DonorMetric.uniform_baseline
#print axioms DonorMetric.logits_deriv
#print axioms DonorMetric.gain_path
#print axioms DonorMetric.score_deriv
