import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
Conditional information in a finite nested binary experiment.
The fine features index cells i and z i is the corresponding coarse cell.
The variable p i is the conditional chance of an event in fine cell i.
Weights may vanish. With total weight one, the sums are expectations.
Natural logarithms throughout. A forecast must cover the true support.
-/
namespace NestedRegret
noncomputable section
open Finset

def Prob (p : ℝ) : Prop := 0 ≤ p ∧ p ≤ 1

/-- The support requirement allows correct deterministic forecasts, while
excluding the infinite log loss incurred by assigning zero to a possible event. -/
def Covers (p q : ℝ) : Prop :=
  Prob q ∧ (0 < p → 0 < q) ∧ (p < 1 → q < 1)

def ce (p q : ℝ) := -p * Real.log q - (1 - p) * Real.log (1 - q)

def kl (p q : ℝ) :=
  p * (Real.log p - Real.log q) + (1-p) * (Real.log (1-p) - Real.log (1-q))

def gap (p q : ℝ) := p * (Real.log p - Real.log q) + q - p

theorem gap_properties {p q : ℝ} (hp : 0 ≤ p) (hq : 0 ≤ q)
    (cover : 0 < p → 0 < q) : 0 ≤ gap p q ∧ (gap p q = 0 ↔ p = q) := by
  rcases hp.eq_or_lt with e|h
  · subst p
    simp [gap, hq, eq_comm]
  by_cases e : p = q
  · subst q
    simp [gap]
  have k := cover h
  have a := mul_lt_mul_of_pos_left
    (Real.log_lt_sub_one_of_pos (div_pos k h)
      (fun he => e ((div_eq_one_iff_eq h.ne').mp he).symm)) h
  rw [Real.log_div k.ne' h.ne', mul_sub p (q / p), mul_div_cancel₀ _ h.ne'] at a
  have b : 0 < gap p q := by unfold gap; linarith
  exact ⟨b.le, iff_of_false b.ne' e⟩

theorem kl_properties {p q : ℝ} (hp : Prob p) (hq : Covers p q) :
    0 ≤ kl p q ∧ (kl p q = 0 ↔ p = q) := by
  have a := gap_properties hp.1 hq.1.1 hq.2.1
  have b := gap_properties (sub_nonneg.mpr hp.2) (sub_nonneg.mpr hq.1.2)
    (fun h => sub_pos.mpr (hq.2.2 (sub_pos.mp h)))
  have split : kl p q = gap p q + gap (1-p) (1-q) := by unfold kl gap; ring
  refine ⟨split.symm ▸ add_nonneg a.1 b.1, ?_⟩
  constructor
  · intro h
    exact a.2.mp (by linarith [a.1, b.1])
  · rintro rfl
    simp [kl]

variable {F Z : Type*} [Fintype F]

def risk (w p q : F → ℝ) := ∑ i, w i * ce (p i) (q i)
def entropy (w p : F → ℝ) := risk w p p
def regret (w p q : F → ℝ) := ∑ i, w i * kl (p i) (q i)

/-- The right side is finite under the support hypotheses below. -/
theorem loss_split (w p q : F → ℝ) :
    risk w p q = entropy w p + regret w p q := by
  unfold entropy risk regret
  rw [← sum_add_distrib]
  exact sum_congr rfl fun i _ => by unfold ce kl; ring

theorem regret_properties {w p q : F → ℝ}
    (hw : ∀ i, 0 ≤ w i) (hp : ∀ i, Prob (p i))
    (hq : ∀ i, 0 < w i → Covers (p i) (q i)) :
    0 ≤ regret w p q ∧ (regret w p q = 0 ↔ ∀ i, 0 < w i → p i = q i) := by
  have hn (i : F) (_ : i ∈ univ) : 0 ≤ w i * kl (p i) (q i) := by
    rcases (hw i).eq_or_lt with e|h
    · rw [← e, zero_mul]
    exact mul_nonneg h.le (kl_properties (hp i) (hq i h)).1
  unfold regret
  refine ⟨sum_nonneg hn, ?_⟩
  rw [sum_eq_zero_iff_of_nonneg hn]
  constructor
  · intro he i hi
    exact (kl_properties (hp i) (hq i hi)).2.mp
      ((mul_eq_zero.mp (he i (mem_univ i))).resolve_left hi.ne')
  · intro he i _
    rcases (hw i).eq_or_lt with e|h
    · rw [← e, zero_mul]
    rw [he i h]
    simp [kl]

variable [DecidableEq Z]

def fiber (z : F → Z) (a : Z) := univ.filter fun i => z i = a

def mass (w : F → ℝ) (z : F → Z) (a : Z) := ∑ i ∈ fiber z a, w i

def hits (w p : F → ℝ) (z : F → Z) (a : Z) := ∑ i ∈ fiber z a, w i * p i

/-- Conditional event frequency. The zero-mass case defaults to zero. -/
def posterior (w p : F → ℝ) (z : F → Z) (a : Z) := hits w p z a / mass w z a

variable {w p : F → ℝ} (hw : ∀ i, 0 ≤ w i) (hp : ∀ i, Prob (p i))

include hw hp in
theorem fiber_law (z : F → Z) (a : Z) :
    0 ≤ mass w z a ∧ Prob (posterior w p z a) ∧
    mass w z a * posterior w p z a = hits w p z a := by
  have lo : 0 ≤ hits w p z a := sum_nonneg fun i _ => mul_nonneg (hw i) (hp i).1
  have hi : hits w p z a ≤ mass w z a :=
    sum_le_sum fun i _ => mul_le_of_le_one_right (hw i) (hp i).2
  unfold posterior
  rcases (lo.trans hi).eq_or_lt with e|h
  · rw [← e, ← le_antisymm lo (hi.trans e.ge)]
    norm_num [Prob]
  exact ⟨h.le, ⟨div_nonneg lo h.le, (div_le_one h).mpr hi⟩, mul_div_cancel₀ _ h.ne'⟩

include hw hp in
theorem fiber_support (z : F → Z) (i : F) (hi : 0 < w i) :
    Covers (p i) (posterior w p z (z i)) := by
  have hz : i ∈ fiber z (z i) := mem_filter.mpr ⟨mem_univ _, rfl⟩
  have hmass : 0 < mass w z (z i) :=
    hi.trans_le (single_le_sum (fun j _ => hw j) hz)
  refine ⟨(fiber_law hw hp z (z i)).2.1, ?_, ?_⟩
  · intro h
    exact div_pos ((mul_pos hi h).trans_le
      (single_le_sum (f := fun j => w j * p j)
        (fun j _ => mul_nonneg (hw j) (hp j).1) hz)) hmass
  · intro h
    apply (div_lt_one hmass).mpr
    apply sum_lt_sum (fun j _ => mul_le_of_le_one_right (hw j) (hp j).2)
    exact ⟨i, hz, mul_lt_of_lt_one_right hi h⟩

variable [Fintype Z]

include hw hp in
/-- Conditioning a coarse forecast on the fine cells has the same expected
log loss as scoring against the aggregated conditional distribution. -/
theorem tower (z : F → Z) (q : Z → ℝ) :
    risk w p (q ∘ z) = risk (mass w z) (posterior w p z) q := by
  unfold risk
  rw [← sum_fiberwise univ z (fun i => w i * ce (p i) ((q ∘ z) i))]
  apply sum_congr rfl
  intro a _
  calc
    _ = ∑ i ∈ fiber z a, (-(w i * p i) * Real.log (q a) -
        (w i - w i * p i) * Real.log (1 - q a)) := by
      apply sum_congr rfl
      intro i hi
      rw [Function.comp_apply, (mem_filter.mp hi).2]
      unfold ce
      ring
    _ = -(hits w p z a) * Real.log (q a) -
        (mass w z a - hits w p z a) * Real.log (1 - q a) := by
      rw [sum_sub_distrib, ← sum_mul, sum_neg_distrib, ← sum_mul, sum_sub_distrib]
      rfl
    _ = _ := by
      rw [← (fiber_law hw hp z a).2.2]
      unfold ce
      ring

/-- Conditional information is the expected KL from a fine event
posterior to the conditional law on its coarse cell. -/
def information (w p : F → ℝ) (z : F → Z) :=
  regret w p (posterior w p z ∘ z)

omit [Fintype Z] in
include hw hp in
theorem information_properties (z : F → Z) :
    0 ≤ information w p z ∧
    (information w p z = 0 ↔ ∀ i, 0 < w i → p i = posterior w p z (z i)) :=
  regret_properties hw hp (fiber_support hw hp z)

include hw hp in
theorem information_entropy (z : F → Z) :
    information w p z = entropy (mass w z) (posterior w p z) - entropy w p := by
  have h := tower hw hp z (posterior w p z)
  rw [loss_split w p] at h
  unfold information
  exact eq_sub_of_add_eq' h

include hw hp in
/-- Coarse log-loss regret on the fine space splits into the price of
coarsening and the remaining calibration error on coarse cells. -/
theorem nested_pythagoras (z : F → Z) (q : Z → ℝ) :
    regret w p (q ∘ z) =
      information w p z + regret (mass w z) (posterior w p z) q := by
  have h := tower hw hp z q
  rw [loss_split, loss_split] at h
  linarith [information_entropy hw hp z]

include hw hp in
/-- Gain between any two fits. The two regret terms have opposite signs. -/
theorem fitted_gain (z : F → Z) (q : Z → ℝ) (r : F → ℝ) :
    risk w p (q ∘ z) - risk w p r =
      information w p z + regret (mass w z) (posterior w p z) q - regret w p r := by
  rw [loss_split, loss_split w p r, nested_pythagoras hw hp]
  ring

include hw hp in
/-- If both regrets have external upper bounds, the observed population
gain gives an interval for the true information. -/
theorem information_bounds (z : F → Z) (q : Z → ℝ) (r : F → ℝ)
    (hq : ∀ a, 0 < mass w z a → Covers (posterior w p z a) (q a))
    (hr : ∀ i, 0 < w i → Covers (p i) (r i))
    {oldMax newMax : ℝ}
    (ho : regret (mass w z) (posterior w p z) q ≤ oldMax)
    (hn : regret w p r ≤ newMax) :
    let gain := risk w p (q ∘ z) - risk w p r
    gain - oldMax ≤ information w p z ∧ information w p z ≤ gain + newMax := by
  have co := (regret_properties
    (fun a => (fiber_law hw hp z a).1)
    (fun a => (fiber_law hw hp z a).2.1) hq).1
  have fi := (regret_properties hw hp hr).1
  dsimp only
  rw [fitted_gain hw hp]
  constructor <;> linarith

omit [Fintype Z] in
include hw hp in
theorem oracle_lower_bound (z : F → Z) (r : F → ℝ)
    (hr : ∀ i, 0 < w i → Covers (p i) (r i)) :
    risk w p (posterior w p z ∘ z) - risk w p r ≤ information w p z := by
  rw [loss_split, loss_split w p r]
  unfold information
  linarith [(regret_properties hw hp hr).1]

include hw hp in
/-- Exact identities with the coarse oracle or the fine oracle.
These isolate the fitted error at the remaining resolution. -/
theorem oracle_equalities (z : F → Z) (q : Z → ℝ) (r : F → ℝ) :
    risk w p (posterior w p z ∘ z) - risk w p r =
        information w p z - regret w p r ∧
    risk w p (q ∘ z) - risk w p p =
        information w p z + regret (mass w z) (posterior w p z) q := by
  constructor
  · rw [loss_split, loss_split w p r]
    unfold information
    ring
  · rw [loss_split, nested_pythagoras hw hp, ← show entropy w p = risk w p p from rfl]
    ring

/-- No information is added in this experiment, even though the fitted
gain is strictly positive. Both forecasts put mass on both outcomes. -/
theorem calibration_only_example :
    let w := fun _ : Bool => (1:ℝ)/2
    let p := fun _ : Bool => (1:ℝ)/2
    let z := fun _ : Bool => ()
    let q := fun _ : Unit => (1:ℝ)/4
    information w p z = 0 ∧ 0 < risk w p (q ∘ z) - risk w p p := by
  intro w p z q
  have hw' : ∀ i, 0 ≤ w i := by intro; norm_num [w]
  have hp' : ∀ i, Prob (p i) := by intro; norm_num [Prob, p]
  have hq' : ∀ i, 0 < w i → Covers (p i) ((q ∘ z) i) := by
    intro i _
    norm_num [Covers, Prob, q, p]
  have info := (information_properties hw' hp' z).2.mpr (by
    intro i _
    norm_num [posterior, mass, hits, fiber, w, p, z])
  have reg := regret_properties hw' hp' hq'
  have neq : regret w p (q ∘ z) ≠ 0 := by
    intro he
    have f := reg.2.mp he true (by norm_num [w])
    norm_num [p,q] at f
  refine ⟨info, ?_⟩
  rw [loss_split, ← show entropy w p = risk w p p from rfl]
  linarith [lt_of_le_of_ne reg.1 (Ne.symm neq)]

variable {U : Type*} [DecidableEq U] [Fintype U]

omit [Fintype U] in
/-- Coarsening in two stages gives exactly the same mass as coarsening once. -/
theorem mass_comp (w : F → ℝ) (m : F → Z) (z : Z → U) :
    mass (mass w m) z = mass w (z ∘ m) := by
  funext a
  change ∑ j ∈ univ with z j = a, mass w m j =
      ∑ i ∈ univ with (z ∘ m) i = a, w i
  rw [sum_filter, sum_filter, ← sum_fiberwise univ m
    (fun i => if (z ∘ m) i = a then w i else 0)]
  apply sum_congr rfl
  intro j _
  split_ifs with h
  · exact sum_congr rfl fun i hi => by
      rw [Function.comp_apply, (mem_filter.mp hi).2, if_pos h]
  · symm
    exact sum_eq_zero fun i hi => by
      rw [Function.comp_apply, (mem_filter.mp hi).2, if_neg h]

omit [Fintype U] in
include hw hp in
theorem posterior_comp (m : F → Z) (z : Z → U) :
    posterior (mass w m) (posterior w p m) z = posterior w p (z ∘ m) := by
  funext a
  have k : hits (mass w m) (posterior w p m) z a = hits w p (z ∘ m) a := by
    calc
      _ = ∑ j ∈ fiber z a, hits w p m j :=
        sum_congr rfl fun j _ => (fiber_law hw hp m j).2.2
      _ = _ := congrFun (mass_comp (fun i => w i * p i) m z) a
  unfold posterior at *
  rw [k, mass_comp]

include hw hp in
/-- The information lost in two successive compressions is additive.
The second loss is measured using the induced intermediate law. -/
theorem information_chain (m : F → Z) (z : Z → U) :
    information w p (z ∘ m) =
      information w p m + information (mass w m) (posterior w p m) z := by
  rw [information_entropy hw hp, information_entropy hw hp m,
    information_entropy (fun j => (fiber_law hw hp m j).1)
      (fun j => (fiber_law hw hp m j).2.1),
    posterior_comp hw hp, mass_comp]
  ring

/-- Conditional on the true cell probability p, the expected squared
error of q has both hit and miss contributions. -/
def brier (p q : ℝ) := p * (1-q)^2 + (1-p) * q^2
def brierRisk (w p q : F → ℝ) := ∑ i, w i * brier (p i) (q i)
def dispersion (w p q : F → ℝ) := ∑ i, w i * (p i - q i)^2

theorem brier_split (w p q : F → ℝ) :
    brierRisk w p q = brierRisk w p p + dispersion w p q := by
  unfold brierRisk dispersion
  rw [← sum_add_distrib]
  exact sum_congr rfl fun i _ => by unfold brier; ring

include hw hp in
/-- The oracle gain in Brier loss is the expected squared change in hit
probability. Fitted forecasts again introduce signed approximation errors. -/
theorem brier_gain (z : F → Z) (q : Z → ℝ) (r : F → ℝ) :
    brierRisk w p (q ∘ z) - brierRisk w p r =
      dispersion w p (posterior w p z ∘ z) +
      dispersion (mass w z) (posterior w p z) q - dispersion w p r := by
  have aggregate (f : Z → ℝ) :
      brierRisk w p (f ∘ z) = brierRisk (mass w z) (posterior w p z) f := by
    unfold brierRisk
    rw [← sum_fiberwise univ z (fun i => w i * brier (p i) ((f ∘ z) i))]
    apply sum_congr rfl
    intro a _
    calc
      _ = ∑ i ∈ fiber z a, (w i * p i * (1 - f a)^2 +
          (w i - w i * p i) * (f a)^2) := by
        apply sum_congr rfl
        intro i hi
        rw [Function.comp_apply, (mem_filter.mp hi).2]
        unfold brier
        ring
      _ = hits w p z a * (1 - f a)^2 + (mass w z a - hits w p z a) * (f a)^2 := by
        rw [sum_add_distrib, ← sum_mul, ← sum_mul, sum_sub_distrib]
        rfl
      _ = _ := by
        rw [← (fiber_law hw hp z a).2.2]
        unfold brier
        ring
  rw [aggregate, brier_split, ← aggregate, brier_split, brier_split w p r]
  ring

/-- Square-root lower bound. This proof includes zero true probability. -/
theorem gap_sqrt {p q : ℝ} (hp : 0 ≤ p) (hq : 0 ≤ q)
    (cover : 0 < p → 0 < q) :
    (Real.sqrt p - Real.sqrt q)^2 ≤ gap p q := by
  rcases hp.eq_or_lt with e|h
  · subst p
    simp [gap, Real.sq_sqrt hq]
  have sp := Real.sqrt_pos.mpr h
  have sq := Real.sqrt_pos.mpr (cover h)
  have k := mul_le_mul_of_nonneg_left
    (Real.log_le_sub_one_of_pos (div_pos sq sp)) h.le
  rw [Real.log_div sq.ne' sp.ne', Real.log_sqrt hq, Real.log_sqrt h.le, mul_sub p (Real.sqrt q / Real.sqrt p)] at k
  have eq : p * (Real.sqrt q / Real.sqrt p) = Real.sqrt p * Real.sqrt q := by
    rw [← mul_div_assoc, div_eq_iff sp.ne']
    nlinarith [congrArg (fun t => t * Real.sqrt q) (Real.sq_sqrt h.le)]
  rw [eq] at k
  unfold gap
  nlinarith [Real.sq_sqrt h.le, Real.sq_sqrt hq]

/-- Cauchy on the two square-root coordinates. Both points have norm one. -/
theorem probability_chord (a b c d : ℝ) (ha : a^2 + c^2 = 1)
    (hb : b^2 + d^2 = 1) :
    (a^2 - b^2)^2 ≤ (a-b)^2 + (c-d)^2 := by
  have e : (a-b)*(a+b) - (c-d)*(c+d) = 2*(a^2-b^2) := by linarith
  have u : (a+b)^2 + (c+d)^2 ≤ 4 := by nlinarith [sq_nonneg (a-b),sq_nonneg (c-d)]
  have l : ((a-b)*(a+b) - (c-d)*(c+d))^2 + ((a-b)*(c+d) + (c-d)*(a+b))^2 =
      ((a-b)^2 + (c-d)^2) * ((a+b)^2 + (c+d)^2) := by ring
  rw [e] at l
  linarith [sq_nonneg ((a-b)*(c+d) + (c-d)*(a+b)),
    mul_le_mul_of_nonneg_left u (add_nonneg (sq_nonneg (a-b)) (sq_nonneg (c-d)))]

/-- A deliberately conservative lower bound and a sensitivity bound.
The upper bound can blow up near a deterministic coarse forecast. -/
theorem kl_sandwich {a b : ℝ} (ha : Prob a) (hb : Covers a b) :
    (a-b)^2 ≤ kl a b ∧ kl a b ≤ (a-b)^2 / (b*(1-b)) := by
  have ca := sub_nonneg.mpr ha.2
  have cb := sub_nonneg.mpr hb.1.2
  constructor
  · have l := probability_chord (Real.sqrt a) (Real.sqrt b)
      (Real.sqrt (1-a)) (Real.sqrt (1-b))
      (by rw [Real.sq_sqrt ha.1, Real.sq_sqrt ca]; ring)
      (by rw [Real.sq_sqrt hb.1.1, Real.sq_sqrt cb]; ring)
    rw [Real.sq_sqrt ha.1, Real.sq_sqrt hb.1.1] at l
    apply l.trans
    have e : kl a b = gap a b + gap (1-a) (1-b) := by unfold kl gap; ring
    rw [e]
    exact add_le_add (gap_sqrt ha.1 hb.1.1 hb.2.1)
      (gap_sqrt ca cb (fun h => sub_pos.mpr (hb.2.2 (sub_pos.mp h))))
  · rcases hb.1.1.eq_or_lt with h|h
    · have x := le_antisymm (le_of_not_gt (fun k => h.not_lt (hb.2.1 k))) ha.1
      rw [← h, x]
      simp [kl]
    rcases cb.eq_or_lt with g|g
    · have x : a = 1 := le_antisymm ha.2
        (le_of_not_gt (fun k => g.not_lt (sub_pos.mpr (hb.2.2 k))))
      rw [x, show b = 1 by linarith]
      simp [kl]
    have aux (u v : ℝ) (hu : 0 ≤ u) (hv : 0 < v) :
        u * (Real.log u - Real.log v) ≤ u * (u/v - 1) := by
      rcases hu.eq_or_lt with hu'|hu'
      · simp [← hu']
      rw [← Real.log_div hu'.ne' hv.ne']
      exact mul_le_mul_of_nonneg_left (Real.log_le_sub_one_of_pos (div_pos hu' hv)) hu
    apply (add_le_add (aux a b ha.1 h) (aux (1-a) (1-b) ca g)).trans_eq
    field_simp
    ring

omit [Fintype Z] in
include hw hp in
/-- The oracle Brier gain bounds the conditional information below.
A uniform lower bound on the variance of coarse outcomes could simplify
the weighted upper bound. No such bound is assumed here. -/
theorem information_sandwich (z : F → Z) :
    let c := posterior w p z ∘ z
    dispersion w p c ≤ information w p z ∧
      information w p z ≤ ∑ i, w i * ((p i - c i)^2 / (c i * (1-c i))) := by
  intro c
  have h (i : F) :
      w i * (p i - c i)^2 ≤ w i * kl (p i) (c i) ∧
      w i * kl (p i) (c i) ≤ w i * ((p i - c i)^2 / (c i * (1-c i))) := by
    rcases (hw i).eq_or_lt with e|he
    · simp [← e]
    have v := kl_sandwich (hp i) (fiber_support hw hp z i he)
    exact ⟨mul_le_mul_of_nonneg_left v.1 he.le, mul_le_mul_of_nonneg_left v.2 he.le⟩
  exact ⟨sum_le_sum (fun i _ => (h i).1), sum_le_sum (fun i _ => (h i).2)⟩

/-- Any two changes in disjoint parameter blocks have exactly zero
rectangular interaction when the losses are additive in those blocks. -/
theorem detached_rectangle {A B : Type*} (b : A → ℝ) (t : B → ℝ)
    (a a' : A) (c c' : B) :
    ((b a' + t c') - (b a + t c')) - ((b a' + t c) - (b a + t c)) = 0 := by
  ring

/-- Restrict each block to any differentiable scalar path. Both actual
mixed directional derivatives exist and vanish, in either order. -/
theorem detached_mixed (b t : ℝ → ℝ) {x y db dt : ℝ}
    (hb : HasDerivAt b db x) (ht : HasDerivAt t dt y) :
    HasDerivAt (fun s => deriv (fun r => b r + t s) x) 0 y ∧
    HasDerivAt (fun r => deriv (fun s => b r + t s) y) 0 x := by
  have a : (fun s => deriv (fun r => b r + t s) x) = fun _ => db :=
    funext fun s => (hb.add_const (t s)).deriv
  have c : (fun r => deriv (fun s => b r + t s) y) = fun _ => dt :=
    funext fun r => (ht.const_add (b r)).deriv
  rw [a, c]
  exact ⟨hasDerivAt_const y db, hasDerivAt_const x dt⟩

#print axioms gap_properties
#print axioms kl_properties
#print axioms loss_split
#print axioms regret_properties
#print axioms fiber_law
#print axioms fiber_support
#print axioms tower
#print axioms information_properties
#print axioms information_entropy
#print axioms nested_pythagoras
#print axioms fitted_gain
#print axioms information_bounds
#print axioms oracle_lower_bound
#print axioms oracle_equalities
#print axioms calibration_only_example
#print axioms mass_comp
#print axioms posterior_comp
#print axioms information_chain
#print axioms brier_split
#print axioms brier_gain
#print axioms gap_sqrt
#print axioms probability_chord
#print axioms kl_sandwich
#print axioms information_sandwich
#print axioms detached_rectangle
#print axioms detached_mixed
end
end NestedRegret
