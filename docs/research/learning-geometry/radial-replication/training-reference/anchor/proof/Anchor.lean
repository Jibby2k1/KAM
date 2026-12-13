import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp

/-! Exact finite-simplex solution for equally weighted neural and deployed half-mixture NLL. -/
namespace Anchor
noncomputable section
open Real
variable {I : Type*} [Fintype I]

structure Law (p : I → ℝ) : Prop where
  nonneg : ∀ i, 0 ≤ p i
  total : ∑ i, p i = 1

def covers (q p : I → ℝ) := ∀ i, 0 < q i → 0 < p i
def neural (q p : I → ℝ) := ∑ i, -(q i * log (p i))
def blend (c p : I → ℝ) (i : I) := (p i+c i)/2
def deployed (q c p : I → ℝ) := neural q (blend c p)
def value (q c p : I → ℝ) := (neural q p + deployed q c p)/2

/-- For nonnegative counts the ordinary term determines coverage of the joint objective. -/
def loss (q c p : I → ℝ) : WithTop ℝ := by
  classical
  exact if covers q p then ↑(value q c p) else ⊤

def optimal (q c p : I → ℝ) :=
  Law p ∧ ∀ z, Law z → loss q c p ≤ loss q c z

def root (x b : ℝ) := x - b/2 + √(x^2 + (b/2)^2)
def solution (q c : I → ℝ) (t : ℝ) (i : I) := root (t*q i) (c i)
def mass (q c : I → ℝ) (t : ℝ) := ∑ i, solution q c t i

variable {q c p z : I → ℝ} {t u x b : ℝ}

theorem root_bounds (hx : 0 ≤ x) (hb : 0 ≤ b) :
    x ≤ root x b ∧ root x b ≤ 2*x := by
  have h : 0 ≤ x^2 + (b/2)^2 := by nlinarith
  have a := (le_sqrt (by linarith : 0 ≤ b/2) h).mpr (by nlinarith)
  have d : √(x^2 + (b/2)^2) ≤ x+b/2 := sqrt_le_iff.mpr ⟨by linarith, by nlinarith⟩
  unfold root
  constructor <;> linarith

theorem root_equation (x b : ℝ) :
    root x b * (root x b+b) = x * (2*root x b+b) := by
  have e := sq_sqrt (show 0 ≤ x^2+(b/2)^2 by nlinarith)
  unfold root
  nlinarith only [e]

theorem root_lower (x b : ℝ) : (9/5)*x - b/5 ≤ root x b := by
  have h : 0 ≤ x^2+(b/2)^2 := by nlinarith
  have f : 4/5*x+3/10*b ≤ √(x^2+(b/2)^2) := by
    rcases le_total 0 (4/5*x+3/10*b) with pos|neg
    · exact (le_sqrt pos h).mpr (by nlinarith [sq_nonneg (3*x-2*b)])
    · exact neg.trans (sqrt_nonneg _)
  unfold root
  linarith

theorem exists_scale (hq : Law q) (hc : Law c) :
    ∃ t ∈ Set.Icc (1/2:ℝ) (2/3), mass q c t = 1 := by
  have lo : mass q c (1/2) ≤ 1 := by
    refine le_trans ?_ hq.total.le
    apply Finset.sum_le_sum
    intro i _
    exact (root_bounds (mul_nonneg (by norm_num) (hq.nonneg i)) (hc.nonneg i)).2.trans
      (le_of_eq (by ring))
  have hi : 1 ≤ mass q c (2/3) := by
    calc
      1 = ∑ i, ((9/5)*((2/3)*q i) - c i/5) := by
        simp only [Finset.sum_sub_distrib, div_eq_mul_inv, ← Finset.mul_sum, ← Finset.sum_mul,
          hq.total, hc.total]
        norm_num
      _ ≤ mass q c (2/3) := Finset.sum_le_sum (fun _ _ => root_lower _ _)
  have cont : Continuous (mass q c) := by
    apply continuous_finset_sum
    intro i _
    unfold solution root
    have f : Continuous (fun t : ℝ => t*q i) := continuous_id.mul continuous_const
    exact (f.sub continuous_const).add (continuous_sqrt.comp ((f.pow 2).add continuous_const))
  exact intermediate_value_Icc (by norm_num : (1/2:ℝ) ≤ 2/3) cont.continuousOn ⟨lo, hi⟩

theorem unique_scale (hq : Law q)
    (ht : 0 ≤ t) (hu : 0 ≤ u) (mt : mass q c t = 1) (mu : mass q c u = 1) : t = u := by
  have cmp (a d : ℝ) (ha : 0 ≤ a) (had : a ≤ d) :
      mass q c a + (d-a) ≤ mass q c d := by
    have e : ∑ i, (d-a)*q i = d-a := by rw [← Finset.mul_sum, hq.total, mul_one]
    rw [← e, mass, ← Finset.sum_add_distrib]
    apply Finset.sum_le_sum
    intro i _
    have he := pow_le_pow_left₀ (mul_nonneg ha (hq.nonneg i))
      (mul_le_mul_of_nonneg_right had (hq.nonneg i)) 2
    have hs := sqrt_le_sqrt (add_le_add_right he ((c i / 2)^2))
    unfold solution root
    nlinarith only [hs]
  rcases le_total t u with h|h
  · linarith [cmp t u ht h]
  · linarith [cmp u t hu h]

theorem sandwich (hq : Law q) (hc : Law c) (ht : t ∈ Set.Icc (1/2:ℝ) (2/3)) (i : I) :
    q i / 2 ≤ solution q c t i ∧ solution q c t i ≤ 4*q i/3 := by
  have ht0 : 0 < t := by linarith [ht.1]
  have h := root_bounds (mul_nonneg ht0.le (hq.nonneg i)) (hc.nonneg i)
  unfold solution
  constructor <;> nlinarith [h.1, h.2, ht.1, ht.2, hq.nonneg i]

theorem solution_valid (hq : Law q) (hc : Law c) (ht : t ∈ Set.Icc (1/2:ℝ) (2/3))
    (hm : mass q c t = 1) : Law (solution q c t) ∧ covers q (solution q c t) := by
  exact ⟨⟨fun i => (div_nonneg (hq.nonneg i) (by norm_num)).trans (sandwich hq hc ht i).1, hm⟩,
    fun i hi => (half_pos hi).trans_le (sandwich hq hc ht i).1⟩

def term (a b x : ℝ) := -(a * log x) + -(a * log ((x+b)/2))

theorem coordinate {a y : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) (hy : 0 ≤ y)
    (ht : 0 < t) (hx : x = root (t*a) b) (cover : 0 < a → 0 < y) (hne : x ≠ y) :
    t * (term a b x - term a b y) < y-x := by
  rcases ha.eq_or_lt with zero|pos
  · have e := (root_bounds (mul_nonneg ht.le ha) hb).2
    have x0 : x ≤ 0 := by rw [hx]; nlinarith
    have lt : x < y := lt_of_le_of_ne (x0.trans hy) hne
    simp only [term, ←zero, zero_mul, neg_zero, add_zero, sub_self, mul_zero]
    exact sub_pos.mpr lt
  have px := (mul_pos ht pos).trans_le (root_bounds (mul_nonneg ht.le ha) hb).1
  rw [← hx] at px
  have py := cover pos
  have pxb := add_pos_of_pos_of_nonneg px hb
  have pyb := add_pos_of_pos_of_nonneg py hb
  have ne : y/x ≠ 1 := fun h => hne ((div_eq_one_iff_eq px.ne').mp h).symm
  have h1 := log_lt_sub_one_of_pos (div_pos py px) ne
  have h2 := log_le_sub_one_of_pos (div_pos (half_pos pyb) (half_pos pxb))
  rw [log_div py.ne' px.ne'] at h1
  rw [log_div (half_pos pyb).ne' (half_pos pxb).ne'] at h2
  have stat : x*(x+b) = t*a*(2*x+b) := by rw [hx]; exact root_equation _ _
  calc
    _ = t*a*((log y-log x)+(log ((y+b)/2)-log ((x+b)/2))) := by unfold term; ring
    _ < t*a*((y/x-1)+(((y+b)/2)/((x+b)/2)-1)) :=
        mul_lt_mul_of_pos_left (add_lt_add_of_lt_of_le h1 h2) (mul_pos ht pos)
    _ = y-x := by
      field_simp
      nlinarith only [congrArg (fun u => u*(y-x)) stat]

theorem value_sum (q c p : I → ℝ) :
    2 * value q c p = ∑ i, term (q i) (c i) (p i) := by
  unfold value deployed neural blend term
  rw [Finset.sum_add_distrib]
  ring

theorem strict_optimum (hq : Law q) (hc : Law c) (ht : t ∈ Set.Icc (1/2:ℝ) (2/3))
    (hm : mass q c t = 1) (hz : Law z) (ne : solution q c t ≠ z) :
    loss q c (solution q c t) < loss q c z := by
  classical
  let p := solution q c t
  have ht0 : 0 < t := by linarith [ht.1]
  obtain ⟨hp, hsup⟩ := solution_valid hq hc ht hm
  rw [loss, if_pos hsup, loss]
  by_cases hzCov : covers q z
  · rw [if_pos hzCov, WithTop.coe_lt_coe]
    let d (i : I) := t * (term (q i) (c i) (p i) - term (q i) (c i) (z i))
    have strict (i : I) (hi : p i ≠ z i) : d i < z i - p i :=
      coordinate (hq.nonneg i) (hc.nonneg i) (hz.nonneg i) ht0 rfl (hzCov i) hi
    have e : ∑ i, d i < ∑ i, (z i - p i) := by
      apply Finset.sum_lt_sum
      · intro i _
        by_cases eq : p i = z i
        · simp [d, eq]
        · exact (strict i eq).le
      · obtain ⟨i,hi⟩ := Function.ne_iff.mp ne
        exact ⟨i, Finset.mem_univ _, strict i hi⟩
    dsimp only [d] at e
    rw [← Finset.mul_sum, Finset.sum_sub_distrib, Finset.sum_sub_distrib, hz.total, hp.total,
      sub_self, ← value_sum, ← value_sum] at e
    have h := neg_of_mul_neg_right e ht0.le
    unfold p at h
    linarith
  · rw [if_neg hzCov]
    exact WithTop.coe_lt_top _

theorem solves (hq : Law q) (hc : Law c) (ht : t ∈ Set.Icc (1/2:ℝ) (2/3))
    (hm : mass q c t = 1) : optimal q c (solution q c t) := by
  refine ⟨(solution_valid hq hc ht hm).1, ?_⟩
  intro z hz
  by_cases h : solution q c t = z
  · rw [h]
  · exact (strict_optimum hq hc ht hm hz h).le

theorem unique_optimum (hq : Law q) (hc : Law c) : ∃! p, optimal q c p := by
  obtain ⟨t,ht,hm⟩ := exists_scale hq hc
  refine ⟨_, solves hq hc ht hm, ?_⟩
  intro z hz
  by_contra h
  exact (strict_optimum hq hc ht hm hz.1 (Ne.symm h)).not_ge
    (hz.2 _ (solution_valid hq hc ht hm).1)

def chiRow (a p : ℝ) := (a-p)^2/p
def chi (q p : I → ℝ) := ∑ i, chiRow (q i) (p i)

/-- From the root equation u = 2 t a - x satisfies c(x-u)=2xu. -/
theorem moment {x u b : ℝ} (hx : 0 < x) (hb : 0 ≤ b) (h : b*(x-u) = 2*x*u) (m : ℝ) :
    u^2/x ≤ (1-4*m)*u + 2*m^2*b := by
  rw [div_le_iff₀ hx]
  rcases hb.eq_or_lt with e | pos
  · rw [← e, zero_mul] at h
    have hu : u = 0 := (mul_eq_zero.mp h.symm).resolve_left (mul_pos (by norm_num) hx).ne'
    rw [← e, hu]
    simp
  · apply le_of_mul_le_mul_left _ pos
    nlinarith only [mul_nonneg hx.le (sq_nonneg (m*b-u)), congrArg (fun v => v*u) h]

theorem chi_row_bound {a x b m : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b)
    (ht : 0 < t) (hm : m = 2*t-1) (hx : x = root (t*a) b) :
    (2*t)^2 * chiRow a x ≤ (1-6*m)*(2*t*a-x) + m^2*(x+2*b) := by
  have ⟨l,r⟩ := root_bounds (mul_nonneg ht.le ha) hb
  rw [← hx] at l r
  rcases ha.eq_or_lt with zero|pos
  · have x0 : x = 0 := by nlinarith
    rw [x0, ← zero, chiRow]
    simp
    nlinarith [mul_nonneg (sq_nonneg m) hb]
  · have xp := (mul_pos ht pos).trans_le l
    have eq : b*(x-(2*t*a-x)) = 2*x*(2*t*a-x) := by
      have hr := root_equation (t*a) b
      rw [← hx] at hr
      nlinarith only [hr]
    have ident : (2*t)^2 * chiRow a x =
        (2*t*a-x)^2/x - 2*m*(2*t*a-x) + m^2*x := by
      rw [hm, chiRow]
      field_simp
      ring
    rw [ident]
    linarith only [moment xp hb eq m]

theorem chi_bound (hq : Law q) (hc : Law c) (ht : t ∈ Set.Icc (1/2:ℝ) (2/3))
    (hm : mass q c t = 1) : chi q (solution q c t) ≤ 1/16 := by
  have ht0 : 0 < t := by linarith [ht.1]
  have hp := (solution_valid hq hc ht hm).1
  let m := 2*t-1
  have e := Finset.sum_le_sum (s := Finset.univ) (fun i _ =>
    chi_row_bound (x := solution q c t i) (m := m) (hq.nonneg i) (hc.nonneg i) ht0 rfl rfl)
  rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, ← Finset.mul_sum,
    Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum,
    hp.total, hq.total, hc.total] at e
  apply le_of_mul_le_mul_left _ (pow_pos (mul_pos (by norm_num : (0:ℝ)<2) ht0) 2)
  unfold chi
  refine e.trans ?_
  unfold m
  nlinarith only [sq_nonneg (1-7*(2*t-1))]

theorem positive_log (hx : 0 < x) : HasDerivAt log x⁻¹ x := by
  have he : HasDerivAt exp x (log x) := by
    simpa only [exp_log hx] using hasDerivAt_exp (log x)
  apply HasDerivAt.of_local_left_inverse (continuousAt_log hx.ne') he hx.ne'
  exact (lt_mem_nhds hx).mono (fun _ h => exp_log h)

def upperSlack (x : ℝ) := x-x⁻¹-2*log x
def lowerSlack (x : ℝ) := log x-2*(x-1)/(x+1)

theorem upper_deriv (hx : 0 < x) : HasDerivAt upperSlack ((x-1)^2/x^2) x := by
  have h := hasDerivAt_id' x
  convert (h.fun_sub (h.fun_inv hx.ne')).fun_sub ((positive_log hx).const_mul 2) using 1
  field_simp
  ring

theorem lower_deriv (hx : 0 < x) : HasDerivAt lowerSlack ((x-1)^2/(x*(x+1)^2)) x := by
  have h := hasDerivAt_id' x
  have d : 0 < x+1 := by linarith
  convert (positive_log hx).fun_sub (((h.sub_const 1).const_mul 2).div (h.add_const 1) d.ne') using 1
  field_simp
  ring

theorem increasing {f d : ℝ → ℝ} (der : ∀ y, 0 < y → HasDerivAt f (d y) y)
    (nonneg : ∀ y, 0 < y → 0 ≤ d y) : MonotoneOn f (Set.Ioi 0) := by
  apply monotoneOn_of_hasDerivWithinAt_nonneg (convex_Ioi (0:ℝ)) (f' := d)
  · exact fun y hy => (der y hy).continuousAt.continuousWithinAt
  · exact fun y hy => (der y (interior_subset hy)).hasDerivWithinAt
  · exact fun y hy => nonneg y (interior_subset hy)

theorem log_bound (hx : 3/4 ≤ x) :
    x*log x - x + 1 ≤ 4/7*(x-1)^2 := by
  have px : 0 < x := by linarith
  rcases le_total x 1 with h|h
  · have mono := increasing (f := lowerSlack) (d := fun y => (y-1)^2/(y*(y+1)^2))
      (fun _ => lower_deriv) (fun y hy => div_nonneg (sq_nonneg _) (mul_nonneg hy.le (sq_nonneg _)))
    have e := mono (Set.mem_Ioi.mpr px) (Set.mem_Ioi.mpr zero_lt_one) h
    rw [show lowerSlack 1 = 0 by simp [lowerSlack], lowerSlack] at e
    have d : 0 < x+1 := by linarith
    have u := (le_div_iff₀ d).mp (sub_nonpos.mp e)
    have v : (x*log x-x+1)*(x+1) ≤ (x-1)^2 := by nlinarith only [mul_le_mul_of_nonneg_left u px.le]
    apply le_of_mul_le_mul_right _ d
    nlinarith only [v, mul_nonneg (sq_nonneg (x-1)) (sub_nonneg.mpr hx)]
  · have mono := increasing (f := upperSlack) (d := fun y => (y-1)^2/y^2)
      (fun _ => upper_deriv) (fun _ _ => div_nonneg (sq_nonneg _) (sq_nonneg _))
    have e := mono (Set.mem_Ioi.mpr zero_lt_one) (Set.mem_Ioi.mpr px) h
    rw [show upperSlack 1 = 0 by simp [upperSlack], upperSlack] at e
    have u := mul_nonneg px.le e
    nlinarith only [u, mul_inv_cancel₀ px.ne', sq_nonneg (x-1)]

theorem log_coordinate {a y : ℝ} (ha : 0 ≤ a) (h : a/2 ≤ y) (hy : y ≤ 4*a/3) :
    -(a*log y) - -(a*log a) ≤ 4/7 * chiRow a y + (a-y) := by
  rcases ha.eq_or_lt with e|e
  · have eq : y = 0 := by linarith
    simp [← e, eq, chiRow]
  have py : 0 < y := by linarith
  have hr : 3/4 ≤ a/y := (le_div_iff₀ py).mpr (by linarith)
  have u := mul_le_mul_of_nonneg_left (log_bound hr) py.le
  rw [log_div e.ne' py.ne'] at u
  have first : y * (a/y*(log a-log y)-a/y+1) =
      -(a*log y) - -(a*log a) - (a-y) := by field_simp; ring
  have second : y * (4/7 * (a/y-1)^2) = 4/7 * chiRow a y := by
    unfold chiRow
    field_simp
  rw [first, second] at u
  linarith

theorem regret (hq : Law q) (hc : Law c) (ht : t ∈ Set.Icc (1/2:ℝ) (2/3))
    (hm : mass q c t = 1) :
    neural q (solution q c t) - neural q q ≤ 1/28 := by
  have e := Finset.sum_le_sum (s := Finset.univ) (fun i _ =>
    log_coordinate (hq.nonneg i) (sandwich hq hc ht i).1 (sandwich hq hc ht i).2)
  rw [Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.mul_sum,
    Finset.sum_sub_distrib, hq.total, (solution_valid hq hc ht hm).1.total] at e
  have d := chi_bound hq hc ht hm
  unfold chi at d
  unfold neural
  linarith

theorem guarantees (hq : Law q) (hc : Law c) (hp : optimal q c p) :
    covers q p ∧ (∀ i, q i/2 ≤ p i ∧ p i ≤ 4*q i/3) ∧
      chi q p ≤ 1/16 ∧ neural q p - neural q q ≤ 1/28 ∧
      neural q p - neural q q ≤ deployed q c q - deployed q c p := by
  obtain ⟨t,ht,hm⟩ := exists_scale hq hc
  have e := (unique_optimum hq hc).unique hp (solves hq hc ht hm)
  have cov : covers q p := by rw [e]; exact (solution_valid hq hc ht hm).2
  refine ⟨cov, ?_, ?_, ?_, ?_⟩
  · rw [e]; exact sandwich hq hc ht
  · rw [e]; exact chi_bound hq hc ht hm
  · rw [e]; exact regret hq hc ht hm
  · classical
    have h := hp.2 q hq
    rw [loss, if_pos cov, loss, if_pos (show covers q q from fun _ hi => hi),
      WithTop.coe_le_coe, value, value] at h
    linarith

def truth (i : Bool) : ℝ := if i then 3/10 else 7/10
def counts (i : Bool) : ℝ := if i then 1 else 0
def witness (i : Bool) : ℝ := if i then 1/5 else 4/5

theorem chi_attained :
    Law truth ∧ Law counts ∧ optimal truth counts witness ∧ chi truth witness = 1/16 := by
  have hq : Law truth := by
    constructor
    · intro i; cases i <;> norm_num [truth]
    · norm_num [truth, Fintype.sum_bool]
  have hc : Law counts := by
    constructor
    · intro i; cases i <;> norm_num [counts]
    · norm_num [counts, Fintype.sum_bool]
  have e : solution truth counts (4/7) = witness := by
    funext i
    unfold solution root
    have s0 : √((4/7*truth i)^2+(counts i/2)^2) = witness i - 4/7*truth i + counts i/2 := by
      have quad : (4/7*truth i)^2+(counts i/2)^2 = (witness i - 4/7*truth i + counts i/2)^2 := by
        cases i <;> norm_num [truth, counts, witness]
      rw [quad, sqrt_sq (by cases i <;> norm_num [truth, counts, witness])]
    rw [s0]
    ring
  have hm : mass truth counts (4/7) = 1 := by rw [mass, e]; norm_num [witness, Fintype.sum_bool]
  refine ⟨hq, hc, ?_, ?_⟩
  · rw [← e]
    exact solves hq hc (by norm_num [Set.mem_Icc]) hm
  · norm_num [chi, chiRow, Fintype.sum_bool, truth, witness]

theorem strict_neural (hq : Law q) (hp : Law p) (cov : covers q p) (ne : q ≠ p) :
    neural q q < neural q p := by
  let d (i : I) := -(q i*log (q i)) - -(q i*log (p i))
  have strict (i : I) (hi : q i ≠ p i) : d i < p i-q i := by
    rcases (hq.nonneg i).eq_or_lt with zero | pos
    · have h : q i < p i := lt_of_le_of_ne (zero.ge.trans (hp.nonneg i)) hi
      unfold d
      rw [← zero, zero_mul, zero_mul]
      linarith
    have hpos := cov i pos
    have hne : p i/q i ≠ 1 := fun e => hi ((div_eq_one_iff_eq pos.ne').mp e).symm
    have e := log_lt_sub_one_of_pos (div_pos hpos pos) hne
    rw [log_div hpos.ne' pos.ne'] at e
    have h := mul_lt_mul_of_pos_left e pos
    rw [mul_sub (q i) (p i / q i), mul_div_cancel₀ _ pos.ne'] at h
    unfold d
    linarith
  have e : ∑ i, d i < ∑ i, (p i - q i) := by
    apply Finset.sum_lt_sum
    · intro i _
      by_cases eq : q i = p i
      · simp [d, eq]
      · exact (strict i eq).le
    · obtain ⟨i,hi⟩ := Function.ne_iff.mp ne
      exact ⟨i, Finset.mem_univ _, strict i hi⟩
  dsimp only [d] at e
  rw [Finset.sum_sub_distrib, Finset.sum_sub_distrib, hp.total, hq.total, sub_self] at e
  exact sub_neg.mp e

theorem tradeoff (hq : Law q) (hc : Law c) (hp : optimal q c p) (ne : q ≠ p) :
    0 < neural q p - neural q q ∧
    neural q p - neural q q < deployed q c q - deployed q c p := by
  classical
  have cov := (guarantees hq hc hp).1
  refine ⟨sub_pos.mpr (strict_neural hq hp.1 cov ne), ?_⟩
  have h : loss q c p < loss q c q := by
    obtain ⟨t,ht,hm⟩ := exists_scale hq hc
    have e := (unique_optimum hq hc).unique hp (solves hq hc ht hm)
    rw [e] at ne ⊢
    exact strict_optimum hq hc ht hm hq (Ne.symm ne)
  rw [loss, if_pos cov, loss, if_pos (show covers q q from fun _ hi => hi),
    WithTop.coe_lt_coe, value, value] at h
  linarith

theorem movement {a : ℝ} (ha : 0 < a) (hb : 0 ≤ b) (ht : t ∈ Set.Icc (1/2:ℝ) (2/3)) :
    (a < root (t*a) b ↔ (1-t)*b < (2*t-1)*a) ∧
    (root (t*a) b < a ↔ (2*t-1)*a < (1-t)*b) := by
  let y := root (t*a) b
  have hy : t*a ≤ y := (root_bounds (mul_nonneg (by linarith [ht.1]) ha.le) hb).1
  have hd : 0 < y+a+b-2*t*a := by nlinarith [ht.2]
  have eq : (y-a)*(y+a+b-2*t*a) = ((2*t-1)*a - (1-t)*b)*a := by
    have h : y*(y+b) = t*a*(2*y+b) := root_equation _ _
    nlinarith only [h]
  have lo := (mul_pos_iff_of_pos_right hd (a := y-a))
  have hi := (mul_pos_iff_of_pos_right ha (a := (2*t-1)*a - (1-t)*b))
  have mul_neg_iff_of_pos_right {a b : ℝ} (h : 0 < b) : a*b < 0 ↔ a < 0 := by
    have z : a*b < 0*b ↔ a < 0 := mul_lt_mul_right h
    simpa using z
  have neg := (mul_neg_iff_of_pos_right hd (a := y-a))
  have neg' := (mul_neg_iff_of_pos_right ha (a := (2*t-1)*a - (1-t)*b))
  rw [eq] at lo neg
  exact ⟨sub_pos.symm.trans (lo.symm.trans (hi.trans sub_pos)),
         sub_neg.symm.trans (neg.symm.trans (neg'.trans sub_neg))⟩

end
end Anchor
#print axioms Anchor.root_bounds
#print axioms Anchor.root_equation
#print axioms Anchor.root_lower
#print axioms Anchor.exists_scale
#print axioms Anchor.unique_scale
#print axioms Anchor.sandwich
#print axioms Anchor.solution_valid
#print axioms Anchor.coordinate
#print axioms Anchor.value_sum
#print axioms Anchor.strict_optimum
#print axioms Anchor.solves
#print axioms Anchor.unique_optimum
#print axioms Anchor.moment
#print axioms Anchor.chi_row_bound
#print axioms Anchor.chi_bound
#print axioms Anchor.positive_log
#print axioms Anchor.upper_deriv
#print axioms Anchor.lower_deriv
#print axioms Anchor.increasing
#print axioms Anchor.log_bound
#print axioms Anchor.log_coordinate
#print axioms Anchor.regret
#print axioms Anchor.guarantees
#print axioms Anchor.chi_attained
#print axioms Anchor.strict_neural
#print axioms Anchor.tradeoff
#print axioms Anchor.movement
