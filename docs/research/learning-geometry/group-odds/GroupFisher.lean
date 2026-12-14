import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.Calculus.Deriv.Slope
import Mathlib.Analysis.Calculus.Deriv.Comp
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Analysis.Calculus.Deriv.Inverse
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Calculus.MeanValue
namespace GroupFisher
open Finset Real Filter Topology
noncomputable section
theorem logSlope {x y : ℝ} (hx : 0 < x) (hy : 0 < y) (hne : y ≠ x) :
    min (1/x) (1/y) ≤ slope log x y ∧ slope log x y ≤ max (1/x) (1/y) := by
  have h := log_le_sub_one_of_pos (div_pos hy hx)
  have k := log_le_sub_one_of_pos (div_pos hx hy)
  rw [log_div hy.ne' hx.ne'] at h
  rw [log_div hx.ne' hy.ne'] at k
  have u : log y - log x ≤ 1/x * (y-x) := by
    rw [show 1/x * (y-x) = y/x - 1 by field_simp]
    exact h
  have l : 1/y * (y-x) ≤ log y - log x := by
    rw [show 1/y * (y-x) = 1 - x/y by field_simp]
    linarith
  rw [slope_def_field]
  rcases lt_or_gt_of_ne hne with a|a
  · have ha := sub_neg.mpr a
    exact ⟨(min_le_left _ _).trans ((le_div_iff_of_neg ha).mpr u),
      ((div_le_iff_of_neg ha).mpr l).trans (le_max_right _ _)⟩
  · have ha := sub_pos.mpr a
    exact ⟨(min_le_right _ _).trans ((le_div_iff₀ ha).mpr l),
      ((div_le_iff₀ ha).mpr u).trans (le_max_left _ _)⟩

theorem logAt {x : ℝ} (hx : 0 < x) : HasDerivAt log (1/x) x := by
  have h : Tendsto (fun y => 1/y) (𝓝[≠] x) (𝓝 (1/x)) :=
    tendsto_const_nhds.div (tendsto_id.mono_left nhdsWithin_le_nhds) hx.ne'
  have c : Tendsto (fun _ => 1/x) (𝓝[≠] x) (𝓝 (1/x)) := tendsto_const_nhds
  have lo := c.min h
  have hi := c.max h
  rw [min_self] at lo
  rw [max_self] at hi
  have he : ∀ᶠ y in 𝓝[≠] x, 0 < y := mem_nhdsWithin_of_mem_nhds (lt_mem_nhds hx)
  have hn : ∀ᶠ y in 𝓝[≠] x, y ≠ x := self_mem_nhdsWithin
  rw [hasDerivAt_iff_tendsto_slope]
  exact tendsto_of_tendsto_of_tendsto_of_le_of_le' lo hi
    ((he.and hn).mono fun _ hy => (logSlope hx hy.1 hy.2).1)
    ((he.and hn).mono fun _ hy => (logSlope hx hy.1 hy.2).2)

theorem logChain {p : ℝ → ℝ} {x v : ℝ} (h : HasDerivAt p v x) (hp : 0 < p x) :
    HasDerivAt (fun t => log (p t)) (v / p x) x := by
  rw [show v / p x = 1 / p x * v by ring]
  exact (logAt hp).comp x h

theorem expAt (x : ℝ) : HasDerivAt exp (exp x) x := by
  have h := HasDerivAt.of_local_left_inverse (continuous_exp.continuousAt (x := x))
    (logAt (exp_pos x)) (by simp [(exp_pos x).ne']) (Eventually.of_forall log_exp)
  simpa using h

variable {ι κ : Type*} [Fintype ι] [Fintype κ]

structure Law (ι : Type*) [Fintype ι] where
  w : ι → ℝ
  pos : ∀ i, 0 < w i
  norm : ∑ i, w i = 1

def mean (p : Law ι) (d : ι → ℝ) := ∑ i, p.w i * d i
def cost (p : Law ι) (d : ι → ℝ) (a : ℝ) := ∑ i, p.w i * (d i - a)^2
def var (p : Law ι) (d : ι → ℝ) := cost p d (mean p d)
def flat (d : ι → ℝ) := ∃ a, ∀ i, d i = a
def Z (p : Law ι) (d : ι → ℝ) (t : ℝ) := ∑ i, p.w i * exp (t*d i)
def tilt (p : Law ι) (d : ι → ℝ) (t : ℝ) (i : ι) := p.w i * exp (t*d i) / Z p d t

theorem centering (p : Law ι) (d : ι → ℝ) (a : ℝ) :
    cost p d a = var p d + (mean p d - a)^2 := by
  have e (i : ι) : p.w i * (d i - a)^2 =
      p.w i * (d i - mean p d)^2 + p.w i * d i * (2*(mean p d-a)) +
      p.w i * (a^2-(mean p d)^2) := by ring
  unfold var cost
  simp_rw [e, sum_add_distrib]
  rw [← sum_mul, ← sum_mul, p.norm]
  change _ = ∑ i, p.w i * (d i - mean p d)^2 + _
  unfold mean
  ring

theorem nonneg (p : Law ι) (d : ι → ℝ) : 0 ≤ var p d :=
  sum_nonneg fun i _ => mul_nonneg (p.pos i).le (sq_nonneg _)

theorem zero (p : Law ι) (d : ι → ℝ) : var p d = 0 ↔ flat d := by
  constructor
  · intro h
    refine ⟨mean p d, fun i => ?_⟩
    have hi : p.w i * (d i - mean p d)^2 ≤ var p d :=
      single_le_sum (f := fun j => p.w j * (d j - mean p d)^2)
        (fun j _ => mul_nonneg (p.pos j).le (sq_nonneg _)) (mem_univ i)
    by_contra hn
    exact (not_lt_of_ge (hi.trans h.le)) (mul_pos (p.pos i) (sq_pos_of_ne_zero (sub_ne_zero.mpr hn)))
  · rintro ⟨a, ha⟩
    have h : mean p d = a := by simp only [mean, ha, ← sum_mul, p.norm, one_mul]
    simp [var, cost, h, ha]

theorem zZero (p : Law ι) (d : ι → ℝ) : Z p d 0 = 1 := by simp [Z,p.norm]

theorem zSlope (p : Law ι) (d : ι → ℝ) : HasDerivAt (Z p d) (mean p d) 0 := by
  apply HasDerivAt.fun_sum (A := fun i t => p.w i * exp (t * d i))
  intro i _
  simpa [Function.comp_def] using
    ((expAt (0*d i)).comp 0 ((hasDerivAt_id' (0:ℝ)).mul_const (d i))).const_mul (p.w i)

theorem logZSlope (p : Law ι) (d : ι → ℝ) :
    HasDerivAt (fun t => log (Z p d t)) (mean p d) 0 := by
  simpa only [zZero,div_one] using logChain (zSlope p d) (by rw [zZero]; exact one_pos)

theorem fixedIff (p : Law ι) (d : ι → ℝ) (t : ℝ) (ht : t ≠ 0) :
    tilt p d t = p.w ↔ flat d := by
  constructor
  · intro eq
    refine ⟨log (Z p d t) / t, fun i => ?_⟩
    have h : p.w i * exp (t*d i) / Z p d t = p.w i := congrFun eq i
    have nz : Z p d t ≠ 0 := by
      intro bad
      rw [bad,div_zero] at h
      exact (p.pos i).ne h
    have hi := mul_left_cancel₀ (p.pos i).ne' ((div_eq_iff nz).mp h)
    rw [← hi, log_exp, mul_div_cancel_left₀ _ ht]
  · rintro ⟨a,ha⟩
    have z : Z p d t = exp (t*a) := by simp only [Z, ha, ← sum_mul,p.norm,one_mul]
    funext i
    rw [tilt,z,ha,mul_div_cancel_right₀ _ (exp_pos _).ne']

variable (p : Law ι) (q : Law κ) (x : ι → ℝ) (y : κ → ℝ) (m : ℝ)

def center := m * mean p x + (1-m) * mean q y
def jointZ (t : ℝ) := m * Z p x t + (1-m) * Z q y t
def odds (t : ℝ) := (m * Z p x t) / ((1-m) * Z q y t)
def energy :=
  m * cost p x (center p q x y m) + (1-m) * cost q y (center p q x y m)
def between := m * (1-m) * (mean p x - mean q y)^2

theorem jointSlope :
    HasDerivAt (fun t => log (jointZ p q x y m t)) (center p q x y m) 0 := by
  have h : HasDerivAt (jointZ p q x y m) (center p q x y m) 0 :=
    ((zSlope p x).const_mul m).add ((zSlope q y).const_mul (1-m))
  have one : jointZ p q x y m 0 = 1 := by simp [jointZ,zZero]
  simpa only [one,div_one] using logChain h (by rw [one]; exact one_pos)

theorem tokenSlope (i : ι) :
    HasDerivAt (fun t => log (m*p.w i) + t*x i - log (jointZ p q x y m t))
      (x i - center p q x y m) 0 := by
  simpa using (((hasDerivAt_id' (0:ℝ)).mul_const (x i)).const_add
    (log (m*p.w i))).sub (jointSlope p q x y m)

theorem oddsSlope (hm : 0 < m) (hu : m < 1) :
    HasDerivAt (fun t => log (odds p q x y m t)) (mean p x - mean q y) 0 := by
  have a := (zSlope p x).const_mul m
  have b := (zSlope q y).const_mul (1-m)
  have hn : (1-m) * Z q y 0 ≠ 0 := by rw [zZero,mul_one]; exact (sub_pos.mpr hu).ne'
  have ho : 0 < odds p q x y m 0 := by
    simp only [odds,zZero,mul_one]
    exact div_pos hm (sub_pos.mpr hu)
  have hd : HasDerivAt (odds p q x y m)
      (((m*mean p x)*((1-m)*Z q y 0) - m*Z p x 0*((1-m)*mean q y))/((1-m)*Z q y 0)^2) 0 :=
    a.div b hn
  have e := logChain hd ho
  have he : m ≠ 0 := hm.ne'
  have hf : 1-m ≠ 0 := (sub_pos.mpr hu).ne'
  convert e using 1
  unfold odds
  rw [zZero,zZero]
  field_simp

theorem decompose :
    energy p q x y m = between p q x y m + m*var p x + (1-m)*var q y := by
  unfold energy center between
  rw [centering,centering]
  ring

theorem lower (hm : 0 ≤ m) (hu : m ≤ 1) :
    between p q x y m ≤ energy p q x y m := by
  rw [decompose]
  exact (le_add_of_nonneg_right (mul_nonneg hm (nonneg p x))).trans
    (le_add_of_nonneg_right (mul_nonneg (sub_nonneg.mpr hu) (nonneg q y)))

theorem sharp (hm : 0 < m) (hu : m < 1) :
    energy p q x y m = between p q x y m ↔ flat x ∧ flat y := by
  rw [decompose, ← zero, ← zero]
  constructor
  · intro eq
    have ex := mul_nonneg hm.le (nonneg p x)
    have ey := mul_nonneg (sub_pos.mpr hu).le (nonneg q y)
    constructor
    · exact (mul_eq_zero.mp (show m * var p x = 0 by linarith)).resolve_left hm.ne'
    · exact (mul_eq_zero.mp (show (1-m) * var q y = 0 by linarith)).resolve_left
        (sub_pos.mpr hu).ne'
  · rintro ⟨h,k⟩
    rw [h,k,mul_zero,mul_zero,add_zero,add_zero]

theorem exactPreservation (hm : 0 < m) (hu : m < 1) (t : ℝ) (ht : t ≠ 0) :
    energy p q x y m = between p q x y m ↔
      tilt p x t = p.w ∧ tilt q y t = q.w := by
  rw [sharp p q x y m hm hu, fixedIff p x t ht, fixedIff q y t ht]

theorem pureOdds (a b t : ℝ) :
    odds p q (fun _ => a) (fun _ => b) m t = m/(1-m) * exp (t*(a-b)) := by
  simp only [odds,Z, ← sum_mul,p.norm,q.norm,one_mul,mul_sub t a b,exp_sub]
  rw [div_mul_div_comm]

theorem attainable (s : ℝ) :
    energy p q (fun _ => s) (fun _ => 0) m = m*(1-m)*s^2 := by
  have hp : var p (fun _ => s) = 0 := (zero p _).mpr ⟨s, fun _ => rfl⟩
  have hq : var q (fun _ => 0) = 0 := (zero q _).mpr ⟨0, fun _ => rfl⟩
  rw [decompose,hp,hq]
  simp [between,mean, ← sum_mul,p.norm]

theorem zPos (t : ℝ) : 0 < Z p x t := by
  have hn : (univ : Finset ι).Nonempty := by
    by_contra h
    have u := not_nonempty_iff_eq_empty.mp h
    have a := p.norm
    rw [u, sum_empty] at a
    exact zero_ne_one a
  exact sum_pos (fun i _ => mul_pos (p.pos i) (exp_pos _)) hn

def displacement (t : ℝ) := ∑ i, p.w i * log (p.w i / tilt p x t i)

theorem conditionalKL (t : ℝ) :
    displacement p x t = log (Z p x t) - t * mean p x := by
  have hi (i : ι) : p.w i * log (p.w i / tilt p x t i) =
      p.w i * log (Z p x t) - t * (p.w i * x i) := by
    rw [tilt,div_div_eq_mul_div,mul_div_mul_left _ _ (p.pos i).ne',
      log_div (zPos p x t).ne' (exp_pos _).ne',log_exp]
    ring
  unfold displacement mean
  simp_rw [hi,sum_sub_distrib, ← sum_mul, ← mul_sum,p.norm,one_mul]

theorem finiteOdds (hm : 0 < m) (hu : m < 1) (t : ℝ) :
    log (odds p q x y m t) - log (m/(1-m)) =
      t * (mean p x - mean q y) + displacement p x t - displacement q y t := by
  have hn := sub_pos.mpr hu
  rw [odds,conditionalKL,conditionalKL,
    log_div (mul_pos hm (zPos p x t)).ne' (mul_pos hn (zPos q y t)).ne',
    log_mul hm.ne' (zPos p x t).ne',log_mul hn.ne' (zPos q y t).ne',log_div hm.ne' hn.ne']
  ring

end
end GroupFisher
#print axioms GroupFisher.logSlope
#print axioms GroupFisher.logAt
#print axioms GroupFisher.logChain
#print axioms GroupFisher.expAt
#print axioms GroupFisher.centering
#print axioms GroupFisher.nonneg
#print axioms GroupFisher.zero
#print axioms GroupFisher.zZero
#print axioms GroupFisher.zSlope
#print axioms GroupFisher.logZSlope
#print axioms GroupFisher.fixedIff
#print axioms GroupFisher.jointSlope
#print axioms GroupFisher.tokenSlope
#print axioms GroupFisher.oddsSlope
#print axioms GroupFisher.decompose
#print axioms GroupFisher.lower
#print axioms GroupFisher.sharp
#print axioms GroupFisher.exactPreservation
#print axioms GroupFisher.pureOdds
#print axioms GroupFisher.attainable
#print axioms GroupFisher.zPos
#print axioms GroupFisher.conditionalKL
#print axioms GroupFisher.finiteOdds
