import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/- Fixed binary event probabilities at the scalar baseline. A score change is
   applied to every logit in the event. All losses use natural logarithms.
   No differentiation or small-step assumption is required. -/
noncomputable section
namespace Context
open Real Finset

def kl (p q : ℝ) :=
  p * log (p/q) + (1-p) * log ((1-p)/(1-q))

theorem root_bound (p q : ℝ) (hp : 0 < p) (hq : 0 < q) :
    (√p - √q)^2 ≤ p * log (p/q) + q - p := by
  have hu := Real.sqrt_pos.mpr hp
  have hv := Real.sqrt_pos.mpr hq
  have h := mul_le_mul_of_nonneg_left (log_le_sub_one_of_pos (div_pos hv hu)) hp.le
  have hlog : log (√q / √p) = -(log (p/q))/2 := by
    rw [log_div hv.ne' hu.ne', log_sqrt hq.le, log_sqrt hp.le, log_div hp.ne' hq.ne']
    ring
  have hprod : p * (√q / √p) = √p * √q := by
    field_simp
    exact (sq_sqrt hp.le).symm
  rw [hlog,mul_sub,hprod] at h
  nlinarith only [h,sq_sqrt hp.le,sq_sqrt hq.le]

theorem kl_bound (p q : ℝ) (hp : 0 < p) (hp' : 0 < 1-p)
    (hq : 0 < q) (hq' : 0 < 1-q) : (p-q)^2 ≤ kl p q := by
  let a := √p
  let b := √(1-p)
  let c := √q
  let d := √(1-q)
  have ha : a^2 = p := sq_sqrt hp.le
  have hb : b^2 = 1-p := sq_sqrt hp'.le
  have hc : c^2 = q := sq_sqrt hq.le
  have hd : d^2 = 1-q := sq_sqrt hq'.le
  have cross : (a-c)*(a+c) - (b-d)*(b+d) = 2*(p-q) := by
    linarith only [ha,hb,hc,hd]
  have norm : (a+c)^2 + (b+d)^2 ≤ 4 := by
    nlinarith only [ha,hb,hc,hd,sq_nonneg (a-c),sq_nonneg (b-d)]
  have cs : ((a-c)*(a+c) - (b-d)*(b+d))^2 ≤
      ((a-c)^2+(b-d)^2) * ((a+c)^2+(b+d)^2) := by
    nlinarith only [sq_nonneg ((a-c)*(b+d)+(b-d)*(a+c))]
  rw [cross] at cs
  have h1 := cs.trans (mul_le_mul_of_nonneg_left norm
    (add_nonneg (sq_nonneg (a-c)) (sq_nonneg (b-d))))
  unfold kl
  change (2*(p-q))^2 ≤ ((√p-√q)^2 + (√(1-p)-√(1-q))^2)*4 at h1
  linarith only [h1,root_bound p q hp hq,root_bound (1-p) (1-q) hp' hq']

def Z (p u : ℝ) := p * exp u + (1-p)
def shift (p u : ℝ) := p * exp u / Z p u
def saving (p y u : ℝ) := y * u - log (Z p u)

theorem exact_gain (p y u : ℝ) (hp : 0 < p) (hn : 0 < 1-p) :
    saving p y u = (y-p)*u - kl p (shift p u) := by
  have hZ : 0 < Z p u := add_pos (mul_pos hp (exp_pos u)) hn
  have hq : 0 < shift p u := div_pos (mul_pos hp (exp_pos u)) hZ
  have eq : 1-shift p u = (1-p)/Z p u := by
    unfold shift
    field_simp
    unfold Z
    ring
  have hqn : 0 < 1-shift p u := eq.symm ▸ div_pos hn hZ
  unfold saving kl
  rw [log_div hp.ne' hq.ne',log_div hn.ne' hqn.ne',eq,log_div hn.ne' hZ.ne',
    shift,log_div (mul_pos hp (exp_pos u)).ne' hZ.ne',log_mul hp.ne' (exp_pos u).ne',log_exp]
  ring

theorem gain_bounds (p y u : ℝ) (hp : 0 < p) (hn : 0 < 1-p) :
    (y-p)*u - u^2/4 ≤ saving p y u ∧ saving p y u ≤ (y-p)*u := by
  let q := shift p u
  have hZ : 0 < Z p u := add_pos (mul_pos hp (exp_pos u)) hn
  have hq : 0 < q := div_pos (mul_pos hp (exp_pos u)) hZ
  have eq : 1-q = (1-p)/Z p u := by
    unfold q shift
    field_simp
    unfold Z
    ring
  have hqn : 0 < 1-q := eq.symm ▸ div_pos hn hZ
  have lq : log q = log p + u - log (Z p u) := by
    unfold q shift
    rw [log_div (mul_pos hp (exp_pos u)).ne' hZ.ne', log_mul hp.ne' (exp_pos u).ne', log_exp]
  have ln : log (1-q) = log (1-p) - log (Z p u) := by
    rw [eq,log_div hn.ne' hZ.ne']
  have h1 := kl_bound q p hq hqn hp hn
  have h2 := kl_bound p q hp hn hq hqn
  unfold kl at h1 h2
  rw [log_div hq.ne' hp.ne',log_div hqn.ne' hn.ne',lq,ln] at h1
  rw [log_div hp.ne' hq.ne',log_div hn.ne' hqn.ne',lq,ln] at h2
  unfold saving
  constructor
  · linarith only [h1,sq_nonneg (q-p-u/2)]
  · linarith only [h2,sq_nonneg (p-q)]

variable {I : Type} [Fintype I] (p y x : I → ℝ)

def signal := ∑ i, (y i - p i) * x i
def energy := ∑ i, (x i)^2
def gain (a : ℝ) := ∑ i, saving (p i) (y i) (a*x i)

theorem mean_split (m : ℝ) :
    signal p y x = signal p y (fun i => x i - m) + (∑ i, y i - ∑ i, p i)*m := by
  unfold signal
  simp only [mul_sub,sum_sub_distrib,← sum_mul]
  ring

theorem centered (h : ∑ i, y i = ∑ i, p i) (m : ℝ) :
    signal p y (fun i => x i - m) = signal p y x := by
  unfold signal
  simp only [mul_sub,sum_sub_distrib,← sum_mul,h,sub_self,zero_mul,sub_zero]

theorem energy_centered (h : ∑ i, (x i - m) = 0) :
    energy (fun i => x i - m) + ∑ _i : I, m^2 = energy x := by
  have hx : (∑ i, (x i - m) * (2*m)) = 0 := by rw [← sum_mul,h,zero_mul]
  unfold energy
  rw [← add_zero (∑ i, (x i - m)^2), ← hx, ← sum_add_distrib, ← sum_add_distrib]
  exact sum_congr rfl fun _ _ => by ring

variable (h : ∀ i, 0 < p i ∧ 0 < 1-p i)
include h
theorem exact_context (b a m : ℝ) :
    (∑ i, saving (p i) (y i) (b + a*x i)) =
    a * signal p y (fun i => x i - m) + (∑ i, y i - ∑ i, p i)*(b+a*m) -
    ∑ i, kl (p i) (shift (p i) (b+a*x i)) := by
  have eq := sum_congr (s₁ := univ) rfl (fun i _ =>
    exact_gain (p i) (y i) (b+a*x i) (h i).1 (h i).2)
  rw [eq,sum_sub_distrib]
  congr 1
  have e : signal p y (fun i => x i - m) =
      signal p y x - (∑ i, y i - ∑ i, p i)*m := by
    linarith only [mean_split p y x m]
  rw [e]
  have hr : ∑ i, (y i-p i)*(b+a*x i) =
      (∑ i, y i - ∑ i, p i)*b + a*signal p y x := by
    unfold signal
    simp only [mul_add,sum_add_distrib,← sum_mul,sum_sub_distrib]
    rw [mul_sum]
    congr 1
    exact sum_congr rfl fun _ _ => by ring
  rw [hr]
  ring

theorem bracket (a : ℝ) :
    a * signal p y x - (a^2/4) * energy x ≤ gain p y x a ∧
    gain p y x a ≤ a * signal p y x := by
  unfold signal energy gain
  rw [mul_sum,mul_sum,← sum_sub_distrib]
  constructor
  · apply sum_le_sum
    intro i _
    linarith only [(gain_bounds (p i) (y i) (a*x i) (h i).1 (h i).2).1]
  · apply sum_le_sum
    intro i _
    linarith only [(gain_bounds (p i) (y i) (a*x i) (h i).1 (h i).2).2]

theorem no_gain (hz : signal p y x = 0) (a : ℝ) : gain p y x a ≤ 0 := by
  simpa only [hz,mul_zero] using (bracket p y x h a).2

theorem certified_step (he : 0 < energy x) :
    (signal p y x)^2 / energy x ≤ gain p y x (2 * signal p y x / energy x) := by
  refine le_trans ?_ (bracket p y x h _).1
  apply le_of_eq
  field_simp
  ring

theorem improves_iff (he : 0 < energy x) :
    (∃ a : ℝ, 0 < gain p y x a) ↔ signal p y x ≠ 0 := by
  constructor
  · rintro ⟨a,ha⟩ hz
    exact (not_lt_of_ge (no_gain p y x h hz a)) ha
  · intro hn
    exact ⟨_,lt_of_lt_of_le (div_pos (sq_pos_of_ne_zero hn) he) (certified_step p y x h he)⟩

theorem intercept_context (hc : ∑ i, y i = ∑ i, p i) (b a : ℝ) :
    (∑ i, saving (p i) (y i) (b + a*x i)) ≤ a * signal p y x := by
  have ht : ∑ i, (y i - p i)*(b+a*x i) = a * signal p y x := by
    unfold signal
    simp only [mul_add,sum_add_distrib,← sum_mul,sum_sub_distrib,hc,sub_self,zero_mul,zero_add]
    rw [mul_sum]
    exact sum_congr rfl fun _ _ => by ring
  rw [← ht]
  exact sum_le_sum fun i _ => (gain_bounds (p i) (y i) _ (h i).1 (h i).2).2

end Context
end

#print axioms Context.root_bound
#print axioms Context.kl_bound
#print axioms Context.gain_bounds
#print axioms Context.centered
#print axioms Context.energy_centered
#print axioms Context.bracket
#print axioms Context.no_gain
#print axioms Context.certified_step
#print axioms Context.improves_iff
#print axioms Context.intercept_context
#print axioms Context.exact_gain
#print axioms Context.mean_split
#print axioms Context.exact_context
