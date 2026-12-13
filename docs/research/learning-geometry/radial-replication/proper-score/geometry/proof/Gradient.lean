import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Calculus.Deriv.Inverse
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp

/-! A reversible map between score gradients on the zero-sum tangent space. -/
namespace Gradient
noncomputable section
open Real

variable {I : Type*} [Fintype I]
abbrev Vec (I : Type*) := I → ℝ

structure Law (x : Vec I) : Prop where
  pos : ∀ i, 0 < x i
  total : ∑ i, x i = 1

def tangent (x : Vec I) := ∑ i, x i = 0
def mean (w z x : Vec I) := ∑ i, w i * (x i / z i)
def change (w z : Vec I) (m : ℝ) (x : Vec I) (i : I) :=
  w i * (x i / z i - mean w z x / m)

def forward (p c v : Vec I) := change p (p+c) 1 v
def inverse (p c g : Vec I) := change (p+c) p 2 g
variable {p c v g w z : Vec I} {m n : ℝ}

theorem total_change (hw : ∑ i, w i = m) (hm : 0 < m) (z x : Vec I) :
    tangent (change w z m x) := by
  unfold tangent change
  simp only [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, hw,
    mul_div_cancel₀ _ hm.ne']
  exact sub_self _

theorem swapped_mean (hw : ∀ i, 0 < w i) (hz : ∀ i, 0 < z i)
    (hn : ∑ i, z i = n) (hx : tangent v) :
    mean z w (change w z m v) = - n * (mean w z v / m) := by
  have h (i : I) :
      z i * (change w z m v i / w i) = v i - z i * (mean w z v / m) := by
    unfold change
    rw [mul_div_cancel_left₀ _ (hw i).ne', mul_sub, mul_div_cancel₀ _ (hz i).ne']
  unfold tangent at hx
  unfold mean
  simp only [h, Finset.sum_sub_distrib, ← Finset.sum_mul, hn, hx]
  unfold mean
  ring

theorem swap_twice (hw : ∀ i, 0 < w i) (hz : ∀ i, 0 < z i)
    (hn : ∑ i, z i = n) (hnp : 0 < n) (hx : tangent v) :
    change z w n (change w z m v) = v := by
  funext i
  rw [change, swapped_mean hw hz hn hx, change, mul_div_cancel_left₀ _ (hw i).ne',
      neg_mul, neg_div, mul_div_cancel_left₀ _ hnp.ne']
  rw [sub_neg_eq_add, sub_add_cancel, mul_div_cancel₀ _ (hz i).ne']

theorem combined (hp : Law p) (hc : Law c) :
    (∀ i, 0 < (p+c) i) ∧ ∑ i, (p+c) i = 2 := by
  refine ⟨fun i => add_pos (hp.pos i) (hc.pos i), ?_⟩
  simp only [Pi.add_apply, Finset.sum_add_distrib, hp.total, hc.total]
  norm_num

theorem forward_sum (hp : Law p) (c v : Vec I) : tangent (forward p c v) :=
  total_change hp.total one_pos _ _

theorem inverse_sum (hp : Law p) (hc : Law c) (g : Vec I) : tangent (inverse p c g) :=
  total_change (combined hp hc).2 (by norm_num) _ _

theorem recover (hp : Law p) (hc : Law c) (hv : tangent v) :
    inverse p c (forward p c v) = v :=
  swap_twice hp.pos (combined hp hc).1 (combined hp hc).2 (by norm_num) hv

theorem restore (hp : Law p) (hc : Law c) (hg : tangent g) :
    forward p c (inverse p c g) = g :=
  swap_twice (combined hp hc).1 hp.pos hp.total one_pos hg

def energy (p v : Vec I) := ∑ i, (v i)^2 / p i

theorem energy_balance (hp : Law p) (c v : Vec I) :
    energy p (forward p c v) =
      (∑ i, p i * (v i / (p i+c i))^2) - (mean p (p+c) v)^2 := by
  let a := mean p (p+c) v
  have h (i : I) :
      (forward p c v i)^2 / p i =
        p i*(v i/(p i+c i))^2 - 2*a*(p i*(v i/(p i+c i))) + p i*a^2 := by
    change (p i * (v i / (p i+c i) - a / 1))^2 / p i = _
    rw [div_one, mul_pow, mul_div_right_comm, sq (p i), mul_div_cancel_right₀ _ (hp.pos i).ne']
    ring
  unfold energy
  simp only [h, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum,
    ← Finset.sum_mul, hp.total]
  have ha : ∑ i, p i * (v i/(p i+c i)) = a := rfl
  rw [ha]
  change _ = _ - a^2
  ring

theorem coordinate {x y t : ℝ} (hx : 0 < x) (hy : 0 < y) (ht : t ≠ 0) :
    x*(t/(x+y))^2 < t^2/x := by
  have hxy := add_pos hx hy
  rw [div_pow, ← mul_div_assoc, div_lt_div_iff₀ (sq_pos_of_pos hxy) hx]
  have sq : x^2 < (x+y)^2 := by nlinarith [mul_pos hx hy]
  nlinarith [mul_lt_mul_of_pos_left sq (sq_pos_of_ne_zero ht)]

theorem strict_attenuation (hp : Law p) (hc : Law c) (hv : v ≠ 0) :
    energy p (forward p c v) < energy p v := by
  rw [energy_balance hp]
  apply lt_of_le_of_lt (sub_le_self _ (sq_nonneg _))
  apply Finset.sum_lt_sum
  · intro i _
    by_cases h : v i = 0
    · simp [h]
    exact (coordinate (hp.pos i) (hc.pos i) h).le
  obtain ⟨i, hi⟩ := Function.ne_iff.mp hv
  exact ⟨i, Finset.mem_univ i, coordinate (hp.pos i) (hc.pos i) hi⟩

/-- Shift a model's logits along d, using p as the base softmax probabilities. -/
def numer (p d : Vec I) (i : I) (t : ℝ) := p i * exp (t * d i)
def normalizer (p d : Vec I) (t : ℝ) := ∑ i, numer p d i t
def prob (p d : Vec I) (i : I) (t : ℝ) := numer p d i t / normalizer p d t
def dot (p d : Vec I) := ∑ i, p i * d i

theorem prob_zero (hp : Law p) (d : Vec I) (i : I) :
    prob p d i 0 = p i := by
  simp [prob, normalizer, numer, hp.total]

theorem prob_deriv (hp : Law p) (d : Vec I) (i : I) :
    HasDerivAt (prob p d i) (p i*(d i - dot p d)) 0 := by
  have hn (j : I) : HasDerivAt (numer p d j) (p j * d j) 0 := by
    have line := (hasDerivAt_id' (0:ℝ)).mul_const (d j)
    have e := ((hasDerivAt_exp _).comp (0:ℝ) line).const_mul (p j)
    simpa [numer,Function.comp_def] using e
  have hz : HasDerivAt (normalizer p d) (dot p d) 0 :=
    HasDerivAt.fun_sum (fun j _ => hn j)
  have one : normalizer p d 0 = 1 := by simp [normalizer,numer,hp.total]
  have e := (hn i).div hz (by rw [one]; norm_num)
  convert e using 1
  rw [one]
  simp [numer,mul_sub]

theorem positive_log {x : ℝ} (hx : 0 < x) : HasDerivAt log x⁻¹ x := by
  have he : HasDerivAt exp x (log x) := by
    simpa only [exp_log hx] using hasDerivAt_exp (log x)
  apply HasDerivAt.of_local_left_inverse (continuousAt_log hx.ne') he hx.ne'
  exact (lt_mem_nhds hx).mono (fun _ h => exp_log h)

/-- Twice the cross entropy of the smoothed target with smoothed predictions. -/
def score (p c q d : Vec I) (t : ℝ) :=
  ∑ i, -(q i+c i)*log ((prob p d i t+c i)/2)

variable {q : Vec I}

theorem score_deriv (hp : Law p) (hc : Law c) (q d : Vec I) :
    HasDerivAt (score p c q d) (dot (forward p c (p-q)) d) 0 := by
  let f (i : I) (t : ℝ) := -(q i+c i)*log ((prob p d i t+c i)/2)
  let r (i : I) := p i * ((p i-q i)/(p i+c i))
  have hi (i : I) : HasDerivAt (f i) ((r i-p i)*(d i-dot p d)) 0 := by
    have h := add_pos (hp.pos i) (hc.pos i)
    have hlog := positive_log (half_pos h)
    rw [← prob_zero hp d i] at hlog
    have line := ((prob_deriv hp d i).add_const (c i)).div_const 2
    have e := (hlog.comp (0:ℝ) line).const_mul (-(q i+c i))
    convert e using 1
    rw [prob_zero hp]
    unfold r
    field_simp
    ring
  have heq : dot (forward p c (p-q)) d = ∑ i, (r i-p i)*(d i-dot p d) := by
    have left (i : I) : forward p c (p-q) i * d i =
        r i * d i - (∑ j, r j)*(p i*d i) := by
      change p i * ((p i-q i)/(p i+c i) - (∑ j, r j)/1) * d i = _
      unfold r
      ring
    unfold dot
    simp only [left, Finset.sum_sub_distrib, ← Finset.mul_sum]
    simp only [sub_mul, mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, hp.total]
    ring
  rw [heq]
  exact HasDerivAt.fun_sum (fun i _ => hi i)

/-- A contrast confined to a single reference-to-model ratio is an eigenvector. -/
theorem ratio_mode (hp : Law p) (hv : tangent v) {k : ℝ} (hk : 0 ≤ k)
    (h : ∀ i, v i ≠ 0 → c i = k*p i) :
    forward p c v = fun i => v i/(1+k) := by
  have eq (i : I) : p i * (v i / (p+c) i) = v i/(1+k) := by
    by_cases hz : v i = 0
    · simp [hz]
    rw [Pi.add_apply, h i hz, show p i + k*p i = (1+k)*p i by ring]
    have hpi := hp.pos i
    have h1 : 0 < 1+k := by linarith
    field_simp
  have hm : mean p (p+c) v = 0 := by
    unfold tangent at hv
    unfold mean
    simp only [eq]
    simp only [div_eq_mul_inv, ← Finset.sum_mul, hv, zero_mul]
  funext i
  rw [forward, change, hm, zero_div, sub_zero, eq]

variable [DecidableEq I]
def label (y : I) (i : I) : ℝ := if i = y then 1 else 0

theorem residual_sum (hp : Law p) (y : I) : tangent (p-label y) := by
  simp [tangent,label,Finset.sum_sub_distrib,hp.total]

theorem observed_deriv (hp : Law p) (hc : Law c) (d : Vec I) (y : I) :
    HasDerivAt (score p c (label y) d) (dot (forward p c (p-label y)) d) 0 ∧
    inverse p c (forward p c (p-label y)) = p-label y :=
  ⟨score_deriv hp hc _ _, recover hp hc (residual_sum hp y)⟩

theorem ordinary_deriv (hp : Law p) (d : Vec I) (y : I) :
    HasDerivAt (fun t => -log (prob p d y t)) (dot (p-label y) d) 0 := by
  have hlog := positive_log (hp.pos y)
  rw [← prob_zero hp d y] at hlog
  have e := (hlog.comp (0:ℝ) (prob_deriv hp d y)).neg
  convert e using 1
  rw [prob_zero hp, ← mul_assoc, inv_mul_cancel₀ (hp.pos y).ne', one_mul]
  simp [dot,label,sub_mul,Finset.sum_sub_distrib,ite_mul]

theorem corrected_ordinary (hp : Law p) (hc : Law c) (d : Vec I) (y : I) :
    HasDerivAt (fun t => -log (prob p d y t))
      (dot (inverse p c (forward p c (p-label y))) d) 0 := by
  rw [recover hp hc (residual_sum hp y)]
  exact ordinary_deriv hp d y

end
end Gradient
#print axioms Gradient.total_change
#print axioms Gradient.swapped_mean
#print axioms Gradient.swap_twice
#print axioms Gradient.combined
#print axioms Gradient.forward_sum
#print axioms Gradient.inverse_sum
#print axioms Gradient.recover
#print axioms Gradient.restore
#print axioms Gradient.energy_balance
#print axioms Gradient.coordinate
#print axioms Gradient.strict_attenuation
#print axioms Gradient.prob_zero
#print axioms Gradient.prob_deriv
#print axioms Gradient.positive_log
#print axioms Gradient.score_deriv
#print axioms Gradient.residual_sum
#print axioms Gradient.observed_deriv
#print axioms Gradient.ordinary_deriv
#print axioms Gradient.corrected_ordinary
#print axioms Gradient.ratio_mode
