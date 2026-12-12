import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
Finite changes of a two-component gate. The reference share is interior.
The fixed components may vanish separately on their union of supports.
All logarithms are natural.
-/
namespace CueFiniteFisher
noncomputable section
open Finset
variable {I : Type*} [Fintype I]

def Law (p : I → ℝ) := (∀ i, 0 ≤ p i) ∧ ∑ i, p i = 1
def Positive (p : I → ℝ) := (∀ i, 0 < p i) ∧ ∑ i, p i = 1
def mixed (p c : I → ℝ) (g : ℝ) (i : I) := (1-g)*p i + g*c i
def variance (g : ℝ) := g*(1-g)
def post (p c : I → ℝ) (g : ℝ) (i : I) := g*c i / mixed p c g i
def info (p c : I → ℝ) (g : ℝ) :=
  ∑ i, mixed p c g i * (post p c g i - g)^2
def pearson (a b : I → ℝ) := ∑ i, (a i-b i)^2/b i
def kl (a b : I → ℝ) := ∑ i, a i * Real.log (a i/b i)

variable {p c a b : I → ℝ} {g h : ℝ}

theorem mix_law (hp : Law p) (hc : Law c) (hg : 0 ≤ g) (hg' : g ≤ 1) :
    Law (mixed p c g) := by
  constructor
  · intro i
    exact add_nonneg (mul_nonneg (sub_nonneg.mpr hg') (hp.1 i)) (mul_nonneg hg (hc.1 i))
  · unfold mixed
    rw [sum_add_distrib, ← mul_sum, ← mul_sum, hp.2, hc.2]
    ring

theorem mix_positive (hp : Law p) (hc : Law c) (support : ∀ i, 0 < p i + c i)
    (hg : 0 < g) (hg' : g < 1) : Positive (mixed p c g) := by
  refine ⟨fun i => ?_, (mix_law hp hc hg.le hg'.le).2⟩
  rcases (hp.1 i).eq_or_lt with e|h
  · have ht := support i
    rw [← e, zero_add] at ht
    rw [mixed, ← e, mul_zero, zero_add]
    exact mul_pos hg ht
  exact add_pos_of_pos_of_nonneg (mul_pos (sub_pos.mpr hg') h) (mul_nonneg hg.le (hc.1 i))

theorem posterior_mean (hc : Law c) (hq : Positive (mixed p c g)) :
    ∑ i, mixed p c g i * post p c g i = g := by
  calc
    _ = ∑ i, g*c i := sum_congr rfl fun i _ => mul_div_cancel₀ _ (hq.1 i).ne'
    _ = g := by rw [← mul_sum, hc.2, mul_one]

theorem variance_split (hc : Law c) (hq : Positive (mixed p c g)) :
    info p c g + ∑ i, mixed p c g i * (post p c g i * (1-post p c g i)) = variance g := by
  unfold info
  rw [← sum_add_distrib]
  calc
    _ = ∑ i, ((1-2*g)*(mixed p c g i * post p c g i) + g^2*mixed p c g i) :=
      sum_congr rfl fun _ _ => by ring
    _ = _ := by
      rw [sum_add_distrib, ← mul_sum, ← mul_sum, posterior_mean hc hq, hq.2, variance]
      ring

theorem info_bounds (hp : Law p) (hc : Law c) (hq : Positive (mixed p c g))
    (hg : 0 ≤ g) (hg' : g ≤ 1) : 0 ≤ info p c g ∧ info p c g ≤ variance g := by
  constructor
  · exact sum_nonneg fun i _ => mul_nonneg (hq.1 i).le (sq_nonneg _)
  rw [← variance_split hc hq]
  apply le_add_of_nonneg_right
  apply sum_nonneg
  intro i _
  have hn : 0 ≤ post p c g i := div_nonneg (mul_nonneg hg (hc.1 i)) (hq.1 i).le
  have hl : post p c g i ≤ 1 := by
    rw [post, div_le_one (hq.1 i)]
    exact le_add_of_nonneg_left (mul_nonneg (sub_nonneg.mpr hg') (hp.1 i))
  exact mul_nonneg (hq.1 i).le (mul_nonneg hn (sub_nonneg.mpr hl))

theorem centered_posterior (hq : Positive (mixed p c g)) (i : I) :
    post p c g i-g = variance g * (c i-p i)/mixed p c g i := by
  have h := (hq.1 i).ne'
  unfold post
  field_simp
  unfold mixed variance
  ring

theorem relative_change (hq : Positive (mixed p c g)) (hg : 0 < g) (hg' : g < 1)
    (h : ℝ) (i : I) :
    (mixed p c h i-mixed p c g i)/mixed p c g i =
      ((h-g)/variance g)*(post p c g i-g) := by
  have hv : 0 < variance g := mul_pos hg (sub_pos.mpr hg')
  rw [centered_posterior hq]
  have hi := (hq.1 i).ne'
  field_simp
  unfold mixed
  ring

theorem exact_pearson (hq : Positive (mixed p c g)) (hg : 0 < g) (hg' : g < 1) (h : ℝ) :
    pearson (mixed p c h) (mixed p c g) = ((h-g)/variance g)^2 * info p c g := by
  unfold pearson info
  rw [mul_sum]
  apply sum_congr rfl
  intro i _
  have hi := (hq.1 i).ne'
  calc
    _ = mixed p c g i * ((mixed p c h i-mixed p c g i)/mixed p c g i)^2 := by field_simp
    _ = _ := by rw [relative_change hq hg hg']; ring

variable {x y : ℝ}

theorem term_bounds (hx : 0 ≤ x) (hy : 0 < y) :
    x-y ≤ x*Real.log (x/y) ∧ x*Real.log (x/y) ≤ (x-y)^2/y + (x-y) := by
  rcases hx.eq_or_lt with e|h
  · subst x
    simp only [zero_mul, zero_sub, neg_sq]
    constructor
    · exact neg_nonpos.mpr hy.le
    · field_simp
      linarith
  constructor
  · have ht := mul_le_mul_of_nonneg_left (Real.one_sub_inv_le_log_of_pos (div_pos h hy)) h.le
    refine le_trans (le_of_eq ?_) ht
    field_simp
  · have ht := mul_le_mul_of_nonneg_left (Real.log_le_sub_one_of_pos (div_pos h hy)) h.le
    refine le_trans ht (le_of_eq ?_)
    field_simp
    ring

theorem kl_bounds (ha : Law a) (hb : Positive b) : 0 ≤ kl a b ∧ kl a b ≤ pearson a b := by
  have zero : ∑ i, (a i - b i) = 0 := by rw [sum_sub_distrib, ha.2, hb.2, sub_self]
  constructor
  · rw [← zero]
    exact sum_le_sum (fun i _ => (term_bounds (ha.1 i) (hb.1 i)).1)
  · calc
      kl a b ≤ ∑ i, ((a i - b i)^2/b i + (a i-b i)) :=
        sum_le_sum (fun i _ => (term_bounds (ha.1 i) (hb.1 i)).2)
      _ = pearson a b := by rw [sum_add_distrib, zero, add_zero, pearson]

theorem switch_kl (hp : Law p) (hc : Law c) (hq : Positive (mixed p c g))
    (hg : 0 < g) (hg' : g < 1) (hh : 0 ≤ h) (hh' : h ≤ 1) :
    kl (mixed p c h) (mixed p c g) ≤ ((h-g)/variance g)^2 * info p c g := by
  rw [← exact_pearson hq hg hg']
  exact (kl_bounds (mix_law hp hc hh hh') hq).2


/-- The centered integrand in KL. -/
def phi (u : ℝ) := u*Real.log u - u + 1
def large (u : ℝ) := (u-1)^2 - 2*phi u
def small (u : ℝ) := 2*phi u - (u-1)^2*u⁻¹

theorem positive_log (hx : 0 < x) : HasDerivAt Real.log x⁻¹ x := by
  have he : HasDerivAt Real.exp x (Real.log x) := by
    simpa only [Real.exp_log hx] using Real.hasDerivAt_exp (Real.log x)
  apply HasDerivAt.of_local_left_inverse (Real.continuousAt_log hx.ne') he hx.ne'
  exact (lt_mem_nhds hx).mono (fun _ h => Real.exp_log h)

theorem phi_deriv (hx : 0 < x) : HasDerivAt phi (Real.log x) x := by
  have d := hasDerivAt_id' x
  have v := ((d.fun_mul (positive_log hx)).fun_sub d).add_const 1
  convert v using 1
  field_simp
  ring

theorem large_deriv (hx : 0 < x) :
    HasDerivAt large (2*(x-1-Real.log x)) x := by
  have line := (hasDerivAt_id' x).sub_const 1
  have d := line.fun_mul line
  have v := d.fun_sub ((phi_deriv hx).const_mul 2)
  rw [show large = fun u => (u-1)*(u-1)-2*phi u by funext u; rw [large, sq]]
  convert v using 1
  ring

theorem small_deriv (hx : 0 < x) :
    HasDerivAt small (2*Real.log x-1+(x⁻¹)^2) x := by
  have line := (hasDerivAt_id' x).sub_const 1
  have d := line.fun_mul line
  have v := ((phi_deriv hx).const_mul 2).fun_sub (d.fun_mul ((hasDerivAt_id' x).fun_inv hx.ne'))
  rw [show small = fun u => 2*phi u-(u-1)*(u-1)*u⁻¹ by funext u; rw [small, sq]]
  convert v using 1
  field_simp
  ring

theorem nonnegative_small_slope (hx : 0 < x) : 0 ≤ 2*Real.log x-1+(x⁻¹)^2 := by
  have h := Real.log_le_sub_one_of_pos (pow_pos (inv_pos.mpr hx) 2)
  rw [Real.log_pow, Real.log_inv] at h
  push_cast at h
  linarith

theorem remainders_monotone :
    MonotoneOn large (Set.Ioi 0) ∧ MonotoneOn small (Set.Ioi 0) := by
  constructor
  · apply monotoneOn_of_hasDerivWithinAt_nonneg (convex_Ioi (0:ℝ))
      (f' := fun u => 2*(u-1-Real.log u))
    · exact fun _ hu => (large_deriv hu).continuousAt.continuousWithinAt
    · exact fun _ hu => (large_deriv (Set.mem_Ioi.mp (interior_subset hu))).hasDerivWithinAt
    · exact fun _ hu => mul_nonneg (by norm_num)
        (sub_nonneg.mpr (Real.log_le_sub_one_of_pos (Set.mem_Ioi.mp (interior_subset hu))))
  · apply monotoneOn_of_hasDerivWithinAt_nonneg (convex_Ioi (0:ℝ))
      (f' := fun u => 2*Real.log u-1+(u⁻¹)^2)
    · exact fun _ hu => (small_deriv hu).continuousAt.continuousWithinAt
    · exact fun _ hu => (small_deriv (Set.mem_Ioi.mp (interior_subset hu))).hasDerivWithinAt
    · exact fun _ hu => nonnegative_small_slope (Set.mem_Ioi.mp (interior_subset hu))

theorem scalar_envelope (hx : 0 < x) :
    (x-1)^2/max 1 x ≤ 2*phi x ∧ 2*phi x ≤ (x-1)^2/min 1 x := by
  have u := remainders_monotone.1
  have v := remainders_monotone.2
  have h1 : large 1 = 0 := by simp [large, phi]
  have h2 : small 1 = 0 := by simp [small, phi]
  have a := Set.mem_Ioi.mpr hx
  have b := Set.mem_Ioi.mpr (show (0:ℝ)<1 by norm_num)
  rcases le_total x 1 with h|h
  · have h3 := u a b h
    have h4 := v a b h
    rw [h1, large, sub_nonpos] at h3
    rw [h2, small, sub_nonpos] at h4
    rw [max_eq_left h, min_eq_right h, div_one, div_eq_mul_inv]
    exact ⟨h3,h4⟩
  have h3 := u b a h
  have h4 := v b a h
  rw [h1, large, sub_nonneg] at h3
  rw [h2, small, sub_nonneg] at h4
  rw [max_eq_right h, min_eq_left h, div_one, div_eq_mul_inv]
  exact ⟨h4,h3⟩

variable {ε : ℝ}
theorem ratio_envelope (h0 : 0 ≤ ε) (h1 : ε < 1) (hx : |x-1| ≤ ε) :
    (x-1)^2/(1+ε) ≤ 2*phi x ∧ 2*phi x ≤ (x-1)^2/(1-ε) := by
  obtain ⟨hlo,hhi⟩ := abs_le.mp hx
  have lo : 1-ε ≤ min 1 x := le_min (by linarith) (by linarith)
  have hi : max 1 x ≤ 1+ε := max_le (by linarith) (by linarith)
  have p := scalar_envelope (show 0 < x by linarith)
  exact ⟨(div_le_div_of_nonneg_left (sq_nonneg _) (lt_of_lt_of_le zero_lt_one (le_max_left 1 x)) hi).trans p.1,
    p.2.trans (div_le_div_of_nonneg_left (sq_nonneg _) (sub_pos.mpr h1) lo)⟩


theorem center_kl (ha : Law a) (hb : Positive b) :
    ∑ i, b i*(2*phi (a i/b i)) = 2*kl a b := by
  calc
    _ = ∑ i, 2*(a i*Real.log (a i/b i) - a i + b i) := by
      apply sum_congr rfl
      intro i _
      have hn := (hb.1 i).ne'
      unfold phi
      field_simp
    _ = _ := by
      rw [← mul_sum, sum_add_distrib, sum_sub_distrib, ha.2, hb.2, sub_add_cancel, kl]

theorem ratio_sum (hb : Positive b) (a : I → ℝ) (d : ℝ) :
    (∑ i, b i * ((a i/b i-1)^2/d)) = pearson a b / d := by
  simp only [pearson, div_eq_mul_inv, sum_mul]
  apply sum_congr rfl
  intro i _
  rw [← mul_assoc]
  congr 1
  have hn := (hb.1 i).ne'
  field_simp

theorem second_order (ha : Law a) (hb : Positive b)
    (h0 : 0 ≤ ε) (h1 : ε < 1) (step : ∀ i, |a i/b i-1| ≤ ε) :
    pearson a b / (2*(1+ε)) ≤ kl a b ∧ kl a b ≤ pearson a b / (2*(1-ε)) := by
  have low := sum_le_sum (s := univ) (fun i _ =>
    mul_le_mul_of_nonneg_left (ratio_envelope h0 h1 (step i)).1 (hb.1 i).le)
  have high := sum_le_sum (s := univ) (fun i _ =>
    mul_le_mul_of_nonneg_left (ratio_envelope h0 h1 (step i)).2 (hb.1 i).le)
  rw [ratio_sum hb, center_kl ha hb] at low
  rw [ratio_sum hb, center_kl ha hb] at high
  have eq (t : ℝ) : pearson a b/(2*t) = pearson a b/t/2 := by
    simp only [div_eq_mul_inv, mul_inv]
    ring
  rw [eq, eq]
  constructor <;> linarith

theorem local_switch_kl (hp : Law p) (hc : Law c) (hq : Positive (mixed p c g))
    (hg : 0 < g) (hg' : g < 1) (hh : 0 ≤ h) (hh' : h ≤ 1)
    (h0 : 0 ≤ ε) (h1 : ε < 1)
    (step : ∀ i, |mixed p c h i / mixed p c g i-1| ≤ ε) :
    ((h-g)/variance g)^2 * info p c g / (2*(1+ε)) ≤ kl (mixed p c h) (mixed p c g) ∧
    kl (mixed p c h) (mixed p c g) ≤ ((h-g)/variance g)^2 * info p c g / (2*(1-ε)) := by
  rw [← exact_pearson hq hg hg']
  exact second_order (mix_law hp hc hh hh') hq h0 h1 step

def sigmoid (t : ℝ) := Real.exp t/(1+Real.exp t)

theorem sigmoid_derivative (t : ℝ) :
    HasDerivAt sigmoid (variance (sigmoid t)) t := by
  have d := Real.hasDerivAt_exp t
  have ht := add_pos one_pos (Real.exp_pos t)
  have e := d.fun_mul ((d.const_add 1).fun_inv ht.ne')
  simp only [sigmoid, div_eq_mul_inv]
  convert e using 1
  unfold variance
  field_simp
  ring

theorem logit_score (t : ℝ) (hq : Positive (mixed p c (sigmoid t))) (i : I) :
    HasDerivAt (fun u => Real.log (mixed p c (sigmoid u) i))
      (post p c (sigmoid t) i-sigmoid t) t := by
  have s := sigmoid_derivative t
  have d := ((s.const_sub 1).mul_const (p i)).fun_add (s.mul_const (c i))
  have v := (positive_log (hq.1 i)).comp t d
  rw [centered_posterior hq]
  convert v using 1
  rw [div_eq_mul_inv]
  ring

#print axioms mix_law
#print axioms mix_positive
#print axioms posterior_mean
#print axioms variance_split
#print axioms info_bounds
#print axioms centered_posterior
#print axioms relative_change
#print axioms exact_pearson
#print axioms term_bounds
#print axioms kl_bounds
#print axioms switch_kl
#print axioms positive_log
#print axioms phi_deriv
#print axioms large_deriv
#print axioms small_deriv
#print axioms nonnegative_small_slope
#print axioms remainders_monotone
#print axioms scalar_envelope
#print axioms ratio_envelope
#print axioms center_kl
#print axioms ratio_sum
#print axioms second_order
#print axioms local_switch_kl
#print axioms sigmoid_derivative
#print axioms logit_score
end
end CueFiniteFisher
