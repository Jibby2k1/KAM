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
namespace Temp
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

variable {ι κ : Type*} [Fintype ι] [Nonempty ι] [Fintype κ]

def Z (z : ι → ℝ) (b : ℝ) := ∑ i, exp (b * z i)
def prob (z : ι → ℝ) (b : ℝ) (i : ι) := exp (b * z i) / Z z b
def mu (z : ι → ℝ) (b : ℝ) := ∑ i, prob z b i * z i
def variance (z : ι → ℝ) (b : ℝ) := ∑ i, prob z b i * (z i - mu z b)^2
def loss (z : ι → ℝ) (y : ι) (b : ℝ) := log (Z z b) - b * z y
def total (z : κ → ι → ℝ) (y : κ → ι) (b : ℝ) := ∑ k, loss (z k) (y k) b
def grad (z : κ → ι → ℝ) (y : κ → ι) (b : ℝ) := ∑ k, (mu (z k) b - z k (y k))

theorem zPos (z : ι → ℝ) (b : ℝ) : 0 < Z z b :=
  sum_pos (fun i _ => exp_pos (b * z i)) univ_nonempty

theorem pPos (z : ι → ℝ) (b : ℝ) (i : ι) : 0 < prob z b i :=
  div_pos (exp_pos _) (zPos z b)

theorem pSum (z : ι → ℝ) (b : ℝ) : ∑ i, prob z b i = 1 := by
  simp_rw [prob, div_eq_mul_inv]
  rw [← sum_mul]
  exact mul_inv_cancel₀ (zPos z b).ne'

theorem lossIsNLL (z : ι → ℝ) (y : ι) (b : ℝ) : loss z y b = -log (prob z b y) := by
  rw [prob, log_div (exp_pos _).ne' (zPos z b).ne', log_exp, loss]
  ring

theorem order (z : ι → ℝ) {b : ℝ} (hb : 0 < b) (i j : ι) :
    prob z b i < prob z b j ↔ z i < z j := by
  rw [prob, prob, div_lt_div_iff_of_pos_right (zPos z b), exp_lt_exp]
  constructor
  · intro h
    by_contra! he
    exact (not_lt_of_ge (mul_le_mul_of_nonneg_left he hb.le)) h
  · exact fun h => mul_lt_mul_of_pos_left h hb

theorem ties (z : ι → ℝ) {b : ℝ} (hb : 0 < b) (i j : ι) :
    prob z b i = prob z b j ↔ z i = z j := by
  rw [eq_iff_le_not_lt, eq_iff_le_not_lt]
  simp only [← not_lt, order z hb]

theorem reversal :
    (51/100 : ℝ) > 49/100 ∧
    (7/8 : ℝ)*(51/100) + (1/8)*(1/10) < (7/8)*(49/100) + (1/8)*(9/10) ∧
    (7/8 : ℝ)*(3/4) + (1/8)*(1/10) > (7/8)*(1/4) + (1/8)*(9/10) := by norm_num

theorem expChain (z b : ℝ) : HasDerivAt (fun t => exp (t*z)) (exp (b*z)*z) b := by
  simpa [Function.comp_def] using (expAt (b*z)).comp b ((hasDerivAt_id' b).mul_const z)

theorem zDeriv (z : ι → ℝ) (b : ℝ) : HasDerivAt (Z z) (Z z b * mu z b) b := by
  have h : Z z b * mu z b = ∑ i, exp (b*z i) * z i := by
    rw [mu, mul_sum]
    apply sum_congr rfl
    intro i _
    rw [prob, ← mul_assoc, mul_div_cancel₀ _ (zPos z b).ne']
  rw [h]
  exact HasDerivAt.fun_sum (A := fun i t => exp (t * z i)) (fun i _ => expChain (z i) b)

theorem pDeriv (z : ι → ℝ) (b : ℝ) (i : ι) :
    HasDerivAt (fun t => prob z t i) (prob z b i * (z i - mu z b)) b := by
  convert (expChain (z i) b).div (zDeriv z b) (zPos z b).ne' using 1
  unfold prob
  have hz := (zPos z b).ne'
  field_simp

theorem muDeriv (z : ι → ℝ) (b : ℝ) :
    HasDerivAt (mu z) (variance z b) b := by
  have h : (∑ i, prob z b i * (z i - mu z b)) = 0 := by
    simp_rw [mul_sub]
    rw [sum_sub_distrib, ← sum_mul, pSum, one_mul]
    exact sub_self _
  have eq : variance z b = ∑ i, (prob z b i * (z i - mu z b)) * z i := by
    calc
      _ = ∑ i, (prob z b i * (z i - mu z b) * z i - prob z b i * (z i - mu z b) * mu z b) := by
        apply sum_congr rfl
        intro i _
        ring
      _ = _ := by rw [sum_sub_distrib, ← sum_mul, h, zero_mul, sub_zero]
  rw [eq]
  exact HasDerivAt.fun_sum (A := fun i t => prob z t i * z i)
    (fun i _ => (pDeriv z b i).mul_const (z i))

theorem lossDeriv (z : ι → ℝ) (y : ι) (b : ℝ) :
    HasDerivAt (loss z y) (mu z b - z y) b := by
  have h := (logChain (zDeriv z b) (zPos z b)).sub ((hasDerivAt_id' b).mul_const (z y))
  rw [mul_div_cancel_left₀ _ (zPos z b).ne', one_mul] at h
  exact h

theorem totalDeriv (z : κ → ι → ℝ) (y : κ → ι) (b : ℝ) :
    HasDerivAt (total z y) (grad z y b) b :=
  HasDerivAt.fun_sum (A := fun k => loss (z k) (y k)) (fun k _ => lossDeriv (z k) (y k) b)

theorem gradDeriv (z : κ → ι → ℝ) (y : κ → ι) (b : ℝ) :
    HasDerivAt (grad z y) (∑ k, variance (z k) b) b :=
  HasDerivAt.fun_sum (A := fun k t => mu (z k) t - z k (y k))
    (fun k _ => (muDeriv (z k) b).sub_const (z k (y k)))

theorem varNonneg (z : ι → ℝ) (b : ℝ) : 0 ≤ variance z b :=
  sum_nonneg (fun i _ => mul_nonneg (pPos z b i).le (sq_nonneg _))

theorem varPositive (z : ι → ℝ) (b : ℝ) {i j : ι} (h : z i ≠ z j) : 0 < variance z b := by
  obtain ⟨k,hk⟩ : ∃ k, z k ≠ mu z b := by
    by_contra! h'
    exact h ((h' i).trans (h' j).symm)
  have hpos := mul_pos (pPos z b k) (sq_pos_of_ne_zero (sub_ne_zero.mpr hk))
  exact hpos.trans_le (single_le_sum (f := fun i => prob z b i * (z i - mu z b)^2)
    (fun i _ => mul_nonneg (pPos z b i).le (sq_nonneg _)) (mem_univ k))

theorem fence {f g u v : ℝ → ℝ} (hf : ∀ x, HasDerivAt f (u x) x)
    (hg : ∀ x, HasDerivAt g (v x) x) {a b : ℝ} (hab : a ≤ b)
    (h : ∀ t, a ≤ t → t < b → u t ≤ v t) : f b - f a ≤ g b - g a := by
  have h1 : ∀ x, HasDerivAt (fun t => f t - f a) (u x) x := fun x => (hf x).sub_const (f a)
  have h2 : ∀ x, HasDerivAt (fun t => g t - g a) (v x) x := fun x => (hg x).sub_const (g a)
  exact image_le_of_deriv_right_le_deriv_boundary
    (fun x _ => (h1 x).continuousAt.continuousWithinAt)
    (fun x _ => (h1 x).hasDerivWithinAt)
    (by simp : f a - f a ≤ g a - g a)
    (fun x _ => (h2 x).continuousAt.continuousWithinAt)
    (fun x _ => (h2 x).hasDerivWithinAt)
    (fun x hx => h x hx.1 hx.2) (show b ∈ Set.Icc a b from ⟨hab,le_rfl⟩)

theorem gradMono (z : κ → ι → ℝ) (y : κ → ι) : Monotone (grad z y) := by
  intro a b hab
  have h := fence (u := fun _ => 0) (fun t => hasDerivAt_const t (0:ℝ))
    (gradDeriv z y) hab (fun t _ _ => sum_nonneg (fun k _ => varNonneg (z k) t))
  linarith

def varies (z : κ → ι → ℝ) := ∃ k i j, z k i ≠ z k j

theorem gradStrict (z : κ → ι → ℝ) (y : κ → ι) (hv : varies z) : StrictMono (grad z y) := by
  intro a b hab
  have hm := gradMono z y
  refine lt_of_le_of_ne (hm hab.le) ?_
  intro he
  obtain ⟨x,hax,hxb⟩ := exists_between hab
  have hc : grad z y =ᶠ[𝓝 x] fun _ => grad z y a := by
    filter_upwards [Icc_mem_nhds hax hxb] with t ht
    exact le_antisymm ((hm ht.2).trans he.ge) (hm ht.1)
  have h0 := ((gradDeriv z y x).congr_of_eventuallyEq hc.symm).unique
    (hasDerivAt_const x (grad z y a))
  obtain ⟨k,i,j,h⟩ := hv
  have hpos : 0 < ∑ l, variance (z l) x :=
    (varPositive (z k) x h).trans_le (single_le_sum (f := fun l => variance (z l) x)
      (fun l _ => varNonneg (z l) x) (mem_univ k))
  exact hpos.ne' h0

theorem tangent (z : κ → ι → ℝ) (y : κ → ι) (a b : ℝ) :
    total z y a + grad z y a * (b-a) ≤ total z y b := by
  have h : ∀ t, HasDerivAt (fun x => grad z y a * x) (grad z y a) t := by
    intro t
    simpa using (hasDerivAt_id' t).const_mul (grad z y a)
  rcases le_total a b with hab|hab
  · have e := fence (u := fun _ => grad z y a) h (totalDeriv z y) hab
      (fun _ ht _ => gradMono z y ht)
    linarith
  · have e := fence (v := fun _ => grad z y a) (totalDeriv z y) h hab
      (fun _ _ ht => gradMono z y ht.le)
    linarith

theorem tangentStrict (z : κ → ι → ℝ) (y : κ → ι) (hv : varies z)
    {a b : ℝ} (hne : a ≠ b) : total z y a + grad z y a * (b-a) < total z y b := by
  have hm := gradStrict z y hv
  rcases lt_or_gt_of_ne hne with hab|hab
  · obtain ⟨x,hax,hxb⟩ := exists_between hab
    nlinarith [tangent z y a x, tangent z y x b,
      mul_pos (sub_pos.mpr (hm hax)) (sub_pos.mpr hxb)]
  · obtain ⟨x,hbx,hxa⟩ := exists_between hab
    nlinarith [tangent z y a x, tangent z y x b,
      mul_pos (sub_pos.mpr (hm hxa)) (sub_pos.mpr hbx)]

theorem convex (z : κ → ι → ℝ) (y : κ → ι) {w : ℝ} (hw : 0 ≤ w) (hw' : w ≤ 1) (a b : ℝ) :
    total z y ((1-w)*a + w*b) ≤ (1-w)*total z y a + w*total z y b := by
  let c := (1-w)*a + w*b
  have h := add_le_add (mul_le_mul_of_nonneg_left (tangent z y c a) (sub_nonneg.mpr hw'))
    (mul_le_mul_of_nonneg_left (tangent z y c b) hw)
  have eq : (1-w)*(total z y c + grad z y c*(a-c)) +
      w*(total z y c + grad z y c*(b-c)) = total z y c := by unfold c; ring
  rw [eq] at h
  exact h

theorem strictConvex (z : κ → ι → ℝ) (y : κ → ι) (hv : varies z)
    {w : ℝ} (hw : 0 < w) (hw' : w < 1) {a b : ℝ} (hne : a ≠ b) :
    total z y ((1-w)*a + w*b) < (1-w)*total z y a + w*total z y b := by
  let c := (1-w)*a + w*b
  have hca : c ≠ a := by
    intro h
    apply hne
    apply mul_left_cancel₀ hw.ne'
    unfold c at h
    linarith
  have h := add_lt_add_of_lt_of_le
    (mul_lt_mul_of_pos_left (tangentStrict z y hv hca) (sub_pos.mpr hw'))
    (mul_le_mul_of_nonneg_left (tangent z y c b) hw.le)
  have eq : (1-w)*(total z y c + grad z y c*(a-c)) +
      w*(total z y c + grad z y c*(b-c)) = total z y c := by unfold c; ring
  rw [eq] at h
  exact h

theorem flat (z : κ → ι → ℝ) (y : κ → ι) (hv : ¬varies z) (a b : ℝ) :
    total z y a = total z y b := by
  have g (t : ℝ) : grad z y t = 0 := by
    apply sum_eq_zero
    intro k _
    have h (i : ι) : z k i = z k (y k) := by
      by_contra he
      exact hv ⟨k,i,y k,he⟩
    have eq : mu (z k) t = ∑ i, prob (z k) t i * z k (y k) := by
      apply sum_congr rfl
      intro i _
      exact congrArg (fun v => prob (z k) t i * v) (h i)
    rw [eq, ← sum_mul, pSum, one_mul, sub_self]
  have hab := tangent z y a b
  have hba := tangent z y b a
  rw [g] at hab hba
  linarith

def best (f : ℝ → ℝ) (a b x : ℝ) :=
  x ∈ Set.Icc a b ∧ ∀ u ∈ Set.Icc a b, f x ≤ f u

theorem bestTest (z : κ → ι → ℝ) (y : κ → ι) (hv : varies z)
    {a b : ℝ} (hab : a < b) (x : ℝ) :
    best (total z y) a b x ↔
    (x = a ∧ 0 ≤ grad z y a) ∨ (x = b ∧ grad z y b ≤ 0) ∨
    (x ∈ Set.Ioo a b ∧ grad z y x = 0) := by
  have enough (u : ℝ) (hu : u ∈ Set.Icc a b)
      (h : ∀ v ∈ Set.Icc a b, 0 ≤ grad z y u * (v-u)) :
      best (total z y) a b u ∧ (∀ v, best (total z y) a b v → v = u) := by
    constructor
    · exact ⟨hu, fun v hv' => (le_add_of_nonneg_right (h v hv')).trans (tangent z y u v)⟩
    intro v hv'
    by_contra hne
    have e := tangentStrict z y hv (Ne.symm hne)
    linarith [h v hv'.1, hv'.2 u hu]
  have left (h : 0 ≤ grad z y a) :=
    enough a ⟨le_rfl,hab.le⟩ (fun _ hu => mul_nonneg h (sub_nonneg.mpr hu.1))
  have right (h : grad z y b ≤ 0) :=
    enough b ⟨hab.le,le_rfl⟩ (fun _ hu => mul_nonneg_of_nonpos_of_nonpos h (sub_nonpos.mpr hu.2))
  have interior (u : ℝ) (hu : u ∈ Set.Ioo a b) (h : grad z y u = 0) :=
    enough u ⟨hu.1.le,hu.2.le⟩ (fun _ _ => by rw [h, zero_mul])
  constructor
  · intro h
    by_cases ha : 0 ≤ grad z y a
    · exact Or.inl ⟨(left ha).2 x h,ha⟩
    by_cases hb : grad z y b ≤ 0
    · exact Or.inr (Or.inl ⟨(right hb).2 x h,hb⟩)
    have cont : ContinuousOn (grad z y) (Set.Icc a b) :=
      fun u _ => (gradDeriv z y u).continuousAt.continuousWithinAt
    obtain ⟨u,hu,he⟩ := intermediate_value_Icc hab.le cont
      (show (0:ℝ) ∈ Set.Icc (grad z y a) (grad z y b) from
        ⟨(lt_of_not_ge ha).le,(lt_of_not_ge hb).le⟩)
    have hi : u ∈ Set.Ioo a b := by
      constructor
      · exact lt_of_le_of_ne hu.1 (fun ha' => ha (by rw [ha', he]))
      · exact lt_of_le_of_ne hu.2 (fun hb' => hb (by rw [← hb', he]))
    rw [(interior u hi he).2 x h]
    exact Or.inr (Or.inr ⟨hi,he⟩)
  · rintro (⟨rfl,h⟩|⟨rfl,h⟩|⟨hx,h⟩)
    · exact (left h).1
    · exact (right h).1
    · exact (interior _ hx h).1

theorem uniqueBest (z : κ → ι → ℝ) (y : κ → ι) (hv : varies z)
    {a b : ℝ} (hab : a < b) : ∃! x, best (total z y) a b x := by
  have cont : ContinuousOn (total z y) (Set.Icc a b) :=
    fun u _ => (totalDeriv z y u).continuousAt.continuousWithinAt
  obtain ⟨x,hx,hmin⟩ := isCompact_Icc.exists_isMinOn (Set.nonempty_Icc.mpr hab.le) cont
  refine ⟨x,⟨hx,hmin⟩,?_⟩
  intro u hu
  by_contra hne
  have hmid : (1-(1/2:ℝ))*u + (1/2)*x ∈ Set.Icc a b :=
    ⟨by linarith [hx.1,hu.1.1], by linarith [hx.2,hu.1.2]⟩
  have lt := strictConvex z y hv (w := 1/2) (by norm_num) (by norm_num) hne
  have e : total z y x ≤ total z y ((1-(1/2:ℝ))*u + (1/2)*x) := hmin hmid
  linarith [hu.2 x hx]

def binary (b : ℝ) := exp b / (exp b + 1)
def mixed (b : ℝ) := (7/8)*binary b + (1/8)*(1/10)

theorem reversesAfterMix :
    0 < log (51/49) ∧ log (51/49) < log 3 ∧
    1/2 < binary (log (51/49)) ∧ 1/2 < binary (log 3) ∧
    mixed (log (51/49)) < 1/2 ∧ 1/2 < mixed (log 3) := by
  refine ⟨log_pos (by norm_num), log_lt_log (by norm_num) (by norm_num), ?_⟩
  unfold mixed binary
  rw [exp_log (by norm_num : (0:ℝ) < 51/49), exp_log (by norm_num : (0:ℝ) < 3)]
  norm_num

end
end Temp
#print axioms Temp.logSlope
#print axioms Temp.logAt
#print axioms Temp.logChain
#print axioms Temp.expAt
#print axioms Temp.zPos
#print axioms Temp.pPos
#print axioms Temp.pSum
#print axioms Temp.lossIsNLL
#print axioms Temp.order
#print axioms Temp.ties
#print axioms Temp.reversal
#print axioms Temp.expChain
#print axioms Temp.zDeriv
#print axioms Temp.pDeriv
#print axioms Temp.muDeriv
#print axioms Temp.lossDeriv
#print axioms Temp.totalDeriv
#print axioms Temp.gradDeriv
#print axioms Temp.varNonneg
#print axioms Temp.varPositive
#print axioms Temp.fence
#print axioms Temp.gradMono
#print axioms Temp.gradStrict
#print axioms Temp.tangent
#print axioms Temp.tangentStrict
#print axioms Temp.convex
#print axioms Temp.strictConvex
#print axioms Temp.flat
#print axioms Temp.bestTest
#print axioms Temp.uniqueBest
#print axioms Temp.reversesAfterMix
