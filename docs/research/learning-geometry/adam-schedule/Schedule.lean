import History
import Mathlib.Algebra.Order.BigOperators.Group.Finset
namespace Schedule
noncomputable section
open History Real Finset

theorem common (β a v : ℝ) (g : ℕ → ℝ) (t : ℕ) :
    second β g (a*v) t = second β g v t - (1-a)*β^t*v := by
  unfold second
  linarith only [inheritance β v (a*v) (fun j => g j ^ 2) t]

theorem moment (β a v : ℝ) (g : ℕ → ℝ) (t : ℕ) (hb : 0 ≤ β) (hb' : β ≤ 1)
    (ha' : a ≤ 1) (hv : 0 ≤ v) :
    0 ≤ second β g v t ∧ a*second β g v t ≤ second β g (a*v) t ∧
    second β g (a*v) t ≤ second β g v t := by
  unfold second
  induction t with
  | zero => exact ⟨hv,le_rfl,mul_le_of_le_one_left hv ha'⟩
  | succ t ih =>
    rw [ema,ema]
    have h : 0 ≤ (1-β)*(g t)^2 := mul_nonneg (sub_nonneg.mpr hb') (sq_nonneg _)
    refine ⟨add_nonneg (mul_nonneg hb ih.1) h,?_,add_le_add_right (mul_le_mul_of_nonneg_left ih.2.2 hb) _⟩
    linarith only [mul_le_mul_of_nonneg_left ih.2.1 hb,mul_le_of_le_one_left h ha']

def factor (v w ε : ℝ) := (√v+ε)/(√w+ε)

theorem multiplier (v w ε m : ℝ) (d : 0 < √v+ε) :
    normalized m w ε = factor v w ε * normalized m v ε := by
  unfold normalized factor
  rw [div_mul_div_comm,mul_comm (√v+ε),mul_div_mul_right _ _ d.ne']

theorem bounds (v w ε k : ℝ) (hk : 0 < k) (hk' : k ≤ 1) (he : 0 ≤ ε)
    (hl : k^2*v ≤ w) (hu : w ≤ v) (d : 0 < √w+ε) :
    1 ≤ factor v w ε ∧ factor v w ε ≤ 1/k := by
  have h := sqrt_le_sqrt hl
  rw [Real.sqrt_mul (sq_nonneg k), Real.sqrt_sq hk.le] at h
  unfold factor
  refine ⟨(one_le_div d).mpr (by linarith only [sqrt_le_sqrt hu]),(div_le_div_iff₀ d hk).mpr ?_⟩
  linarith only [h,mul_le_of_le_one_left he hk']

theorem corrected (v w c ε : ℝ) (hc : 0 < c)
    (hl : (49/2500)*v ≤ w) (hu : w ≤ v) (he : 0 < ε) :
    1 ≤ factor (v/c) (w/c) ε ∧ factor (v/c) (w/c) ε ≤ 50/7 := by
  have h : (7/50)^2*(v/c) ≤ w/c := by
    rw [← mul_div_assoc]
    apply div_le_div_of_nonneg_right _ hc.le
    linarith
  have s := bounds (v/c) (w/c) ε (7/50) (by norm_num) (by norm_num) he.le
    h (div_le_div_of_nonneg_right hu hc.le)
    (add_pos_of_nonneg_of_pos (sqrt_nonneg _) he)
  norm_num at s ⊢
  exact s

variable {I : Type*} [Fintype I]
def energy (x : I → ℝ) := ∑ i, (x i)^2

theorem norm (x f : I → ℝ) (K : ℝ) (hk : 0 ≤ K) (h : ∀ i, 1 ≤ f i ∧ f i ≤ K) :
    √(energy x) ≤ √(energy (fun i => f i*x i)) ∧
    √(energy (fun i => f i*x i)) ≤ K*√(energy x) := by
  constructor
  · apply sqrt_le_sqrt
    apply sum_le_sum
    intro i _
    rw [mul_pow]
    exact le_mul_of_one_le_left (sq_nonneg _) (by nlinarith [(h i).1])
  · rw [← sqrt_sq hk,← Real.sqrt_mul (sq_nonneg K)]
    apply sqrt_le_sqrt
    unfold energy
    rw [mul_sum]
    apply sum_le_sum
    intro i _
    rw [mul_pow]
    exact mul_le_mul_of_nonneg_right (by nlinarith [(h i).1,(h i).2]) (sq_nonneg _)

theorem angle (x f : I → ℝ) (K : ℝ) (hk : 0 ≤ K) (h : ∀ i, 1 ≤ f i ∧ f i ≤ K) :
    2*√K*√(energy x)*√(energy (fun i => f i*x i)) ≤
      (K+1)*∑ i, x i*(f i*x i) := by
  have h1 : K*energy x+energy (fun i => f i*x i) ≤ (K+1)*∑ i, x i*(f i*x i) := by
    unfold energy
    rw [mul_sum, mul_sum,← sum_add_distrib]
    apply sum_le_sum
    intro i _
    linarith only [mul_nonneg (mul_nonneg (sub_nonneg.mpr (h i).1)
      (sub_nonneg.mpr (h i).2)) (sq_nonneg (x i))]
  have hn (a : I → ℝ) : 0 ≤ energy a := sum_nonneg (fun _ _ => sq_nonneg _)
  apply le_trans _ h1
  have t := sq_nonneg (√K*√(energy x)-√(energy (fun i => f i*x i)))
  rw [sub_sq,mul_pow,sq_sqrt hk,sq_sqrt (hn _),sq_sqrt (hn _)] at t
  linarith only [t]

/-- Finite weighted paths. The only required stochastic input is constant
    weighted squared-gradient power at each step. No independence is required. -/
theorem mean (β μ : ℝ) (p v : I → ℝ) (g : I → ℕ → ℝ)
    (h : ∀ t, ∑ i, p i * (g i t)^2 = μ) (t : ℕ) :
    ∑ i, p i * second β (g i) (v i) t =
      β^t*(∑ i, p i*v i)+(1-β^t)*μ := by
  unfold second
  induction t with
  | zero => simp [ema]
  | succ t ih =>
    simp only [ema,mul_add,sum_add_distrib,pow_succ β t]
    simp_rw [mul_left_comm (p _) β,mul_left_comm (p _) (1-β)]
    rw [← mul_sum,← mul_sum,ih,h]
    ring

def ratio (β a : ℝ) (T t : ℕ) :=
  1-(1-a)*β^t*(1-β^T)/(1-β^(T+t))

theorem stationary (β a μ : ℝ) (T t : ℕ) (p v : I → ℝ) (g : I → ℕ → ℝ)
    (h : ∀ s, ∑ i, p i * (g i s)^2 = μ)
    (h0 : ∑ i, p i*v i = (1-β^T)*μ) (hc : 1-β^(T+t) ≠ 0) :
    (∑ i, p i * second β (g i) (v i) t)/(1-β^(T+t)) = μ ∧
    (∑ i, p i * second β (g i) (a*v i) t)/(1-β^(T+t)) = ratio β a T t*μ := by
  rw [mean β μ p v g h,mean β μ p (fun i => a*v i) g h,h0]
  have hai : ∑ i, p i * (a*v i) = a*((1-β^T)*μ) := by
    rw [← h0,mul_sum]
    exact sum_congr rfl (fun _ _ => by ring)
  rw [hai]
  unfold ratio
  constructor <;> field_simp <;> rw [pow_add] <;> ring

theorem rangeRatio (β a : ℝ) (T t : ℕ) (hb : 0 ≤ β) (hb' : β ≤ 1)
    (ha : a ≤ 1) (hc : 0 < 1-β^(T+t)) :
    a ≤ ratio β a T t ∧ ratio β a T t ≤ 1 := by
  have h : β^t*(1-β^T) ≤ 1-β^(T+t) := by
    rw [pow_add]
    linarith only [pow_le_one₀ hb hb' (n := t)]
  have pos := mul_nonneg (mul_nonneg (sub_nonneg.mpr ha) (pow_nonneg hb t))
    (sub_nonneg.mpr (pow_le_one₀ hb hb' (n := T)))
  unfold ratio
  constructor
  · have h' : (1-a)*β^t*(1-β^T)/(1-β^(T+t)) ≤ 1-a := by
      apply (div_le_iff₀ hc).mpr
      rw [mul_assoc]
      exact mul_le_mul_of_nonneg_left h (sub_nonneg.mpr ha)
    linarith only [h']
  · exact sub_le_self _ (div_nonneg pos hc.le)

theorem monotoneRatio (β a : ℝ) (T t : ℕ) (hb : 0 ≤ β) (hb' : β ≤ 1)
    (ha : a ≤ 1) (hc : 0 < 1-β^(T+t)) :
    ratio β a T t ≤ ratio β a T (t+1) := by
  have prod : 0 ≤ (1-a)*(1-β^T) :=
    mul_nonneg (sub_nonneg.mpr ha) (sub_nonneg.mpr (pow_le_one₀ hb hb'))
  have h1 := mul_le_of_le_one_right (pow_nonneg hb t) hb'
  have h2 := mul_le_of_le_one_right (pow_nonneg hb (T+t)) hb'
  unfold ratio
  rw [← Nat.add_assoc,pow_succ β t,pow_succ β (T+t)]
  apply sub_le_sub_left
  apply div_le_div₀
  · exact mul_nonneg (mul_nonneg (sub_nonneg.mpr ha) (pow_nonneg hb t)) (sub_nonneg.mpr (pow_le_one₀ hb hb'))
  · linarith only [mul_le_mul_of_nonneg_left h1 prod]
  · exact hc
  · linarith

theorem decreasing (β a : ℝ) (T t : ℕ) (hb : 0 ≤ β) (hb' : β ≤ 1)
    (ha : 0 < a) (ha' : a ≤ 1) (hc : 0 < 1-β^(T+t)) :
    1 / √(ratio β a T (t+1)) ≤ 1 / √(ratio β a T t) := by
  exact one_div_le_one_div_of_le
    (sqrt_pos_of_pos (ha.trans_le (rangeRatio β a T t hb hb' ha' hc).1))
    (sqrt_le_sqrt (monotoneRatio β a T t hb hb' ha' hc))

theorem epsilon (ρ σ ε : ℝ) (hs : 0 < σ) (hp : 0 < ρ) :
    factor (σ^2) (ρ*σ^2) ε = (σ+ε)/(σ*√ρ+ε) ∧
    factor (σ^2) (ρ*σ^2) 0 = 1/√ρ := by
  unfold factor
  rw [Real.sqrt_mul hp.le,Real.sqrt_sq hs.le,mul_comm (√ρ)]
  simp only [add_zero]
  refine ⟨trivial,?_⟩
  have h := sqrt_pos_of_pos hp
  field_simp

/-- A constant multiplier matching energy of the scalar sequence can
    still give different adaptive movement on a fixed proposal tape. -/
theorem weighted (f L : I → ℝ) (r d : ℝ)
    (h : ∑ i, (f i)^2 = ∑ _i : I, r^2) :
    (∑ i, (f i*L i)^2) - (∑ i, (r*L i)^2) =
    ∑ i, ((f i)^2-r^2)*((L i)^2-d) := by
  have e : (∑ i, ((f i)^2-r^2)*d) = 0 := by
    rw [← sum_mul,sum_sub_distrib,h,sub_self,zero_mul]
  rw [← sub_zero ((∑ i, (f i*L i)^2) - (∑ i, (r*L i)^2)), ← e,
      ← sum_sub_distrib, ← sum_sub_distrib]
  apply sum_congr rfl
  intro i _
  ring

theorem reversed (a b x y : ℝ) :
    ((a*x)^2+(b*y)^2)-((b*x)^2+(a*y)^2) = (a^2-b^2)*(x^2-y^2) := by ring

end
end Schedule
#print axioms Schedule.common
#print axioms Schedule.moment
#print axioms Schedule.multiplier
#print axioms Schedule.bounds
#print axioms Schedule.corrected
#print axioms Schedule.norm
#print axioms Schedule.angle
#print axioms Schedule.mean
#print axioms Schedule.stationary
#print axioms Schedule.monotoneRatio
#print axioms Schedule.epsilon
#print axioms Schedule.rangeRatio
#print axioms Schedule.decreasing
#print axioms Schedule.weighted
#print axioms Schedule.reversed
