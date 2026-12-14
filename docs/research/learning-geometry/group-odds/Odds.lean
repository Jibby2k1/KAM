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
namespace GroupOdds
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

def mass (x : ℝ) := exp x / (1 + exp x)
def loss (x y : ℝ) := log (1 + exp x) - y*x

theorem denom (x : ℝ) : 0 < 1 + exp x := by linarith [exp_pos x]

theorem massPos (x : ℝ) : 0 < mass x := div_pos (exp_pos x) (denom x)

theorem familiar (x : ℝ) : 1 - mass x = 1 / (1 + exp x) := by
  unfold mass
  have h := (denom x).ne'
  field_simp
  ring

theorem familiarPos (x : ℝ) : 0 < 1 - mass x := by
  rw [familiar]
  exact div_pos one_pos (denom x)

theorem odds (x : ℝ) : mass x / (1 - mass x) = exp x := by
  rw [familiar, mass]
  have h := (denom x).ne'
  field_simp

theorem eligibleLoss (x : ℝ) : loss x 1 = -log (mass x) := by
  rw [loss, mass, log_div (exp_pos x).ne' (denom x).ne', log_exp]
  ring

theorem familiarLoss (x : ℝ) : loss x 0 = -log (1 - mass x) := by
  rw [loss, familiar, log_div one_ne_zero (denom x).ne', log_one]
  ring

theorem jointChange {m n p q : ℝ} (hm : 0 < m) (hn : 0 < n)
    (hp : 0 < p) (hq : 0 < q) :
    -log (m*p) - (-log (n*q)) = (-log m - (-log n)) + (-log p - (-log q)) := by
  rw [log_mul hm.ne' hp.ne', log_mul hn.ne' hq.ne']
  ring

theorem noInteraction {m n p q : ℝ} (hm : 0 < m) (hn : 0 < n)
    (hp : 0 < p) (hq : 0 < q) :
    -log (m*p) - (-log (n*q)) =
      (-log (m*p) - (-log (n*p))) + (-log (m*p) - (-log (m*q))) := by
  rw [jointChange hm hn hp hq, jointChange hm hn hp hp, jointChange hm hm hp hq]
  ring

theorem inside {m : ℝ} (hm : 0 < m) (p q : ℝ) : m*p < m*q ↔ p < q := by
  constructor
  · intro h
    by_contra! he
    exact (not_lt_of_ge (mul_le_mul_of_nonneg_left he hm.le)) h
  exact fun h => mul_lt_mul_of_pos_left h hm

theorem insideTie {m : ℝ} (hm : 0 < m) (p q : ℝ) : m*p = m*q ↔ p = q :=
  mul_right_inj' hm.ne'

theorem positiveScale {β : ℝ} (h : 0 < β) (z w : ℝ) :
    exp (β*z) < exp (β*w) ↔ z < w := by rw [exp_lt_exp, inside h]

theorem across {p q : ℝ} (hp : 0 < p) (hq : 0 < q) (x : ℝ) :
    (1 - mass x)*q < mass x*p ↔ log (q/p) < x := by
  conv_rhs => rw [← exp_lt_exp]
  rw [ exp_log (div_pos hq hp), ← odds x, div_lt_div_iff₀ hp (familiarPos x)]
  rw [mul_comm q]

theorem acrossTie {p q : ℝ} (hp : 0 < p) (hq : 0 < q) (x : ℝ) :
    (1 - mass x)*q = mass x*p ↔ log (q/p) = x := by
  conv_rhs => rw [← exp_injective.eq_iff]
  rw [ exp_log (div_pos hq hp), ← odds x,
    div_eq_div_iff hp.ne' (familiarPos x).ne', mul_comm q]

theorem massDeriv (x : ℝ) : HasDerivAt mass (mass x * (1 - mass x)) x := by
  convert (expAt x).div ((expAt x).const_add 1) (denom x).ne' using 1
  unfold mass
  have h := (denom x).ne'
  field_simp

theorem interceptDeriv (x y b : ℝ) :
    HasDerivAt (fun t => loss (x+t) y) (mass (x+b) - y) b := by
  have h := (logChain ((expAt (x+b)).const_add 1) (denom (x+b))).sub
    ((hasDerivAt_id' (x+b)).const_mul y)
  rw [mul_one] at h
  have k : HasDerivAt (loss · y) (mass (x+b) - y) (x+b) := h
  have h2 := k.comp b ((hasDerivAt_id' b).const_add x)
  rw [mul_one] at h2
  exact h2

variable {κ : Type*} [Fintype κ]
def total (z y : κ → ℝ) (b : ℝ) := ∑ k, loss (z k + b) (y k)
def grad (z y : κ → ℝ) (b : ℝ) := ∑ k, (mass (z k + b) - y k)
def curve (z : κ → ℝ) (b : ℝ) := ∑ k, mass (z k + b) * (1 - mass (z k + b))

theorem totalDeriv (z y : κ → ℝ) (b : ℝ) : HasDerivAt (total z y) (grad z y b) b :=
  HasDerivAt.fun_sum (A := fun k t => loss (z k + t) (y k))
    (fun k _ => interceptDeriv (z k) (y k) b)

theorem gradDeriv (z y : κ → ℝ) (b : ℝ) : HasDerivAt (grad z y) (curve z b) b := by
  apply HasDerivAt.fun_sum (A := fun k t => mass (z k + t) - y k)
  intro k _
  have h := ((massDeriv (z k + b)).comp b ((hasDerivAt_id' b).const_add (z k))).sub_const (y k)
  rw [mul_one] at h
  exact h

theorem rootBalance (z y : κ → ℝ) (b : ℝ) :
    grad z y b = 0 ↔ ∑ k, mass (z k + b) = ∑ k, y k := by
  rw [grad, sum_sub_distrib, sub_eq_zero]

variable [Nonempty κ]

theorem curvePos (z : κ → ℝ) (b : ℝ) : 0 < curve z b :=
  sum_pos (fun _ _ => mul_pos (massPos _) (familiarPos _)) univ_nonempty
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

theorem gradMono (z y : κ → ℝ) : Monotone (grad z y) := by
  intro a b hab
  have h := fence (u := fun _ => 0) (fun t => hasDerivAt_const t (0:ℝ))
    (gradDeriv z y) hab (fun t _ _ => (curvePos z t).le)
  linarith

theorem gradStrict (z y : κ → ℝ) : StrictMono (grad z y) := by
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
  exact (curvePos z x).ne' h0

theorem tangent (z y : κ → ℝ) (a b : ℝ) :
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

theorem tangentStrict (z y : κ → ℝ)
    {a b : ℝ} (hne : a ≠ b) : total z y a + grad z y a * (b-a) < total z y b := by
  have hm := gradStrict z y
  rcases lt_or_gt_of_ne hne with hab|hab
  · obtain ⟨x,hax,hxb⟩ := exists_between hab
    nlinarith [tangent z y a x, tangent z y x b,
      mul_pos (sub_pos.mpr (hm hax)) (sub_pos.mpr hxb)]
  · obtain ⟨x,hbx,hxa⟩ := exists_between hab
    nlinarith [tangent z y a x, tangent z y x b,
      mul_pos (sub_pos.mpr (hm hxa)) (sub_pos.mpr hbx)]

theorem convex (z y : κ → ℝ) {w : ℝ} (hw : 0 ≤ w) (hw' : w ≤ 1) (a b : ℝ) :
    total z y ((1-w)*a + w*b) ≤ (1-w)*total z y a + w*total z y b := by
  let c := (1-w)*a + w*b
  have h := add_le_add (mul_le_mul_of_nonneg_left (tangent z y c a) (sub_nonneg.mpr hw'))
    (mul_le_mul_of_nonneg_left (tangent z y c b) hw)
  have eq : (1-w)*(total z y c + grad z y c*(a-c)) +
      w*(total z y c + grad z y c*(b-c)) = total z y c := by unfold c; ring
  rw [eq] at h
  exact h

theorem strictConvex (z y : κ → ℝ)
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
    (mul_lt_mul_of_pos_left (tangentStrict z y hca) (sub_pos.mpr hw'))
    (mul_le_mul_of_nonneg_left (tangent z y c b) hw.le)
  have eq : (1-w)*(total z y c + grad z y c*(a-c)) +
      w*(total z y c + grad z y c*(b-c)) = total z y c := by unfold c; ring
  rw [eq] at h
  exact h

def best (f : ℝ → ℝ) (a b x : ℝ) :=
  x ∈ Set.Icc a b ∧ ∀ u ∈ Set.Icc a b, f x ≤ f u

theorem bestTest (z y : κ → ℝ)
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
    have e := tangentStrict z y (Ne.symm hne)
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

theorem uniqueBest (z y : κ → ℝ)
    {a b : ℝ} (hab : a < b) : ∃! x, best (total z y) a b x := by
  have cont : ContinuousOn (total z y) (Set.Icc a b) :=
    fun u _ => (totalDeriv z y u).continuousAt.continuousWithinAt
  obtain ⟨x,hx,hmin⟩ := isCompact_Icc.exists_isMinOn (Set.nonempty_Icc.mpr hab.le) cont
  refine ⟨x,⟨hx,hmin⟩,?_⟩
  intro u hu
  by_contra hne
  have hmid : (1-(1/2:ℝ))*u + (1/2)*x ∈ Set.Icc a b :=
    ⟨by linarith [hx.1,hu.1.1], by linarith [hx.2,hu.1.2]⟩
  have lt := strictConvex z y (w := 1/2) (by norm_num) (by norm_num) hne
  have e : total z y x ≤ total z y ((1-(1/2:ℝ))*u + (1/2)*x) := hmin hmid
  linarith [hu.2 x hx]

end
end GroupOdds
#print axioms GroupOdds.logSlope
#print axioms GroupOdds.logAt
#print axioms GroupOdds.logChain
#print axioms GroupOdds.expAt
#print axioms GroupOdds.denom
#print axioms GroupOdds.massPos
#print axioms GroupOdds.familiar
#print axioms GroupOdds.familiarPos
#print axioms GroupOdds.odds
#print axioms GroupOdds.eligibleLoss
#print axioms GroupOdds.familiarLoss
#print axioms GroupOdds.jointChange
#print axioms GroupOdds.noInteraction
#print axioms GroupOdds.inside
#print axioms GroupOdds.insideTie
#print axioms GroupOdds.positiveScale
#print axioms GroupOdds.across
#print axioms GroupOdds.acrossTie
#print axioms GroupOdds.massDeriv
#print axioms GroupOdds.interceptDeriv
#print axioms GroupOdds.totalDeriv
#print axioms GroupOdds.gradDeriv
#print axioms GroupOdds.rootBalance
#print axioms GroupOdds.curvePos
#print axioms GroupOdds.fence
#print axioms GroupOdds.gradMono
#print axioms GroupOdds.gradStrict
#print axioms GroupOdds.tangent
#print axioms GroupOdds.tangentStrict
#print axioms GroupOdds.convex
#print axioms GroupOdds.strictConvex
#print axioms GroupOdds.bestTest
#print axioms GroupOdds.uniqueBest
