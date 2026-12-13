import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp

/-! Population optimum for a fixed half-count mixture over a finite simplex. -/
namespace Population
noncomputable section
open Real

variable {I : Type*} [Fintype I]
structure Law (p : I → ℝ) : Prop where
  nonneg : ∀ i, 0 ≤ p i
  total : ∑ i, p i = 1

def mixture (c p : I → ℝ) (i : I) := (p i + c i)/2
def covers (q m : I → ℝ) := ∀ i, 0 < q i → 0 < m i
def finiteLoss (q m : I → ℝ) := ∑ i, -(q i * log (m i))

/-- Only evaluate a finite cross-entropy when all positive-mass outcomes are covered.
At zero target mass the summand vanishes, including at zero predicted probability. -/
def loss (q m : I → ℝ) : WithTop ℝ := by
  classical
  exact if covers q m then ↑(finiteLoss q m) else ⊤

def candidate (q c : I → ℝ) (t : ℝ) (i : I) := max (t*q i-c i) 0
def mass (q c : I → ℝ) (t : ℝ) := ∑ i, candidate q c t i

variable {q c p z : I → ℝ} {t u : ℝ}

theorem supported (h : covers q p) : loss q p = ↑(finiteLoss q p) := by
  classical
  simp [loss, h]

theorem unsupported (h : ¬ covers q p) : loss q p = ⊤ := by
  classical
  simp [loss, h]

theorem mixture_law (hc : Law c) (hp : Law p) : Law (mixture c p) := by
  refine ⟨fun i => div_nonneg (add_nonneg (hp.nonneg i) (hc.nonneg i)) (by norm_num), ?_⟩
  simp only [mixture, div_eq_mul_inv, ← Finset.sum_mul, Finset.sum_add_distrib,
    hp.total, hc.total]
  norm_num

theorem exists_level (hq : Law q) (hc : Law c) :
    ∃ t ∈ Set.Icc (1:ℝ) 2, mass q c t = 1 := by
  have lo : mass q c 1 ≤ 1 := by
    refine le_trans ?_ hq.total.le
    apply Finset.sum_le_sum
    intro i _
    exact max_le (by linarith [hc.nonneg i]) (hq.nonneg i)
  have hi : 1 ≤ mass q c 2 := by
    calc
      1 = ∑ i, (2*q i - c i) := by
        rw [Finset.sum_sub_distrib, ← Finset.mul_sum, hq.total, hc.total]
        norm_num
      _ ≤ mass q c 2 := Finset.sum_le_sum (fun _ _ => le_max_left _ _)
  have cont : Continuous (mass q c) :=
    continuous_finset_sum _ (fun i _ =>
      ((continuous_id.mul (continuous_const (y := q i))).sub continuous_const).max continuous_const)
  exact intermediate_value_Icc (by norm_num : (1:ℝ) ≤ 2) cont.continuousOn ⟨lo, hi⟩

theorem candidate_law (h : mass q c t = 1) : Law (candidate q c t) :=
  ⟨fun _ => le_max_right _ _, h⟩

theorem level_growth (hq : Law q) (hc : Law c)
    (h : mass q c t = 1) (lt : t < u) : 1 < mass q c u := by
  have nz : (∑ i, candidate q c t i) ≠ 0 := by rw [(candidate_law h).total]; norm_num
  obtain ⟨i, hi, he⟩ := Finset.exists_ne_zero_of_sum_ne_zero nz
  have pos : 0 < t*q i - c i := by
    by_contra! neg
    exact he (max_eq_right neg)
  have qi : 0 < q i := by
    rcases (hq.nonneg i).eq_or_lt with e|e
    · rw [← e, mul_zero] at pos
      linarith [hc.nonneg i]
    · exact e
  rw [← h]
  apply Finset.sum_lt_sum
  · intro j _
    exact max_le_max (sub_le_sub_right (mul_le_mul_of_nonneg_right lt.le (hq.nonneg j)) _) le_rfl
  · refine ⟨i, hi, ?_⟩
    rw [candidate, max_eq_left pos.le]
    exact lt_of_lt_of_le (sub_lt_sub_right (mul_lt_mul_of_pos_right lt qi) _) (le_max_left _ _)

theorem unique_level (hq : Law q) (hc : Law c) (ht : mass q c t = 1) (hu : mass q c u = 1) :
    t = u := by
  rcases lt_trichotomy t u with lt|eq|gt
  · exact False.elim ((level_growth hq hc ht lt).ne hu.symm)
  · exact eq
  · exact False.elim ((level_growth hq hc hu gt).ne ht.symm)

omit [Fintype I] in
theorem candidate_covers (q c : I → ℝ) (ht : 0 < t) : covers q (mixture c (candidate q c t)) := by
  intro i hi
  apply half_pos
  have h : t*q i-c i ≤ candidate q c t i := le_max_left _ _
  linarith [mul_pos ht hi]

/-- A strict coordinate comparison against one competitor on which the true target is covered. -/
theorem coordinate {a b x y : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) (hy : 0 ≤ y)
    (ht : 0 < t) (hx : x = max (t*a-b) 0) (cover : 0 < a → 0 < (y+b)/2)
    (hne : x ≠ y) :
    t * (-(a*log ((x+b)/2)) - -(a*log ((y+b)/2))) < y-x := by
  rcases ha.eq_or_lt with hzero | hpos
  · rw [← hzero, mul_zero, max_eq_right (by linarith)] at hx
    have h : x < y := lt_of_le_of_ne (hx.le.trans hy) hne
    rw [← hzero, zero_mul, zero_mul]
    linarith
  · have hyb := cover hpos
    have lower : t*a ≤ x+b := by
      have h : t*a-b ≤ x := hx.symm ▸ le_max_left _ _
      linarith
    have hxb : 0 < x+b := (mul_pos ht hpos).trans_le lower
    have ne : ((y+b)/2)/((x+b)/2) ≠ 1 := by
      intro e
      have hEq := (div_eq_one_iff_eq (half_pos hxb).ne').mp e
      exact hne (by linarith)
    have hlog := log_lt_sub_one_of_pos (div_pos hyb (half_pos hxb)) ne
    rw [log_div hyb.ne' (half_pos hxb).ne'] at hlog
    calc
      _ = t*a*(log ((y+b)/2) - log ((x+b)/2)) := by ring
      _ < t*a*(((y+b)/2)/((x+b)/2)-1) := mul_lt_mul_of_pos_left hlog (mul_pos ht hpos)
      _ = (t*a*(y-x))/(x+b) := by field_simp; ring
      _ ≤ y-x := by
        rw [div_le_iff₀ hxb]
        rcases le_total 0 (t*a-b) with h | h
        · rw [max_eq_left h] at hx
          rw [show x+b = t*a by linarith, mul_comm]
        · rw [max_eq_right h] at hx
          rw [mul_comm]
          exact mul_le_mul_of_nonneg_left lower (sub_nonneg.mpr (hx.le.trans hy))

theorem finite_strict (hq : Law q) (hc : Law c) (hz : Law z) (ht : 0 < t)
    (h : mass q c t = 1) (cover : covers q (mixture c z)) (ne : candidate q c t ≠ z) :
    finiteLoss q (mixture c (candidate q c t)) < finiteLoss q (mixture c z) := by
  let p := candidate q c t
  let d (i : I) := t * (-(q i*log (mixture c p i)) - -(q i*log (mixture c z i)))
  have strict (i : I) (hi : p i ≠ z i) : d i < z i - p i :=
    coordinate (hq.nonneg i) (hc.nonneg i) (hz.nonneg i) ht rfl (cover i) hi
  have e : ∑ i, d i < ∑ i, (z i - p i) := by
    apply Finset.sum_lt_sum
    · intro i _
      by_cases eq : p i = z i
      · simp [d, mixture, eq]
      · exact (strict i eq).le
    · obtain ⟨i,hi⟩ : ∃ i, p i ≠ z i := Function.ne_iff.mp ne
      exact ⟨i, Finset.mem_univ _, strict i hi⟩
  have hp : ∑ i, p i = 1 := h
  dsimp only [d] at e
  rw [← Finset.mul_sum, Finset.sum_sub_distrib, Finset.sum_sub_distrib, hz.total, hp, sub_self] at e
  exact sub_neg.mp (neg_of_mul_neg_right e ht.le)

theorem strict_optimum (hq : Law q) (hc : Law c) (ht : 0 < t)
    (h : mass q c t = 1) (hz : Law z) (ne : candidate q c t ≠ z) :
    loss q (mixture c (candidate q c t)) < loss q (mixture c z) := by
  rw [supported (candidate_covers q c ht)]
  by_cases hcov : covers q (mixture c z)
  · rw [supported hcov, WithTop.coe_lt_coe]
    exact finite_strict hq hc hz ht h hcov ne
  · rw [unsupported hcov]
    exact WithTop.coe_lt_top _

def optimal (q c p : I → ℝ) : Prop :=
  Law p ∧ ∀ z, Law z → loss q (mixture c p) ≤ loss q (mixture c z)

theorem solve (hq : Law q) (hc : Law c) (ht : 0 < t) (h : mass q c t = 1) :
    optimal q c (candidate q c t) := by
  refine ⟨candidate_law h, ?_⟩
  intro z hz
  by_cases e : candidate q c t = z
  · rw [e]
  · exact (strict_optimum hq hc ht h hz e).le

theorem unique_optimum (hq : Law q) (hc : Law c) :
    ∃! p, optimal q c p := by
  obtain ⟨u, hu, hm⟩ := exists_level hq hc
  have hpos : 0 < u := lt_of_lt_of_le zero_lt_one hu.1
  refine ⟨candidate q c u, solve hq hc hpos hm, ?_⟩
  intro p hp
  by_contra ne
  exact (strict_optimum hq hc hpos hm hp.1 (Ne.symm ne)).not_ge
    (hp.2 _ (candidate_law hm))

theorem exact_fit_iff (hq : Law q) (hc : Law c) :
    (∃ p, Law p ∧ mixture c p = q) ↔ ∀ i, c i ≤ 2*q i := by
  constructor
  · rintro ⟨p,hp,rfl⟩ i
    unfold mixture
    linarith [hp.nonneg i]
  · intro he
    have e : ∀ i, candidate q c 2 i = 2*q i-c i := fun i => max_eq_left (sub_nonneg.mpr (he i))
    have h : mass q c 2 = 1 := by
      simp only [mass, e, Finset.sum_sub_distrib, ← Finset.mul_sum, hq.total, hc.total]
      norm_num
    refine ⟨_, candidate_law h, ?_⟩
    funext i
    rw [mixture, e]
    ring

theorem standalone_infinite (h : t ≤ 2) (i : I) (hi : 0 < q i) (over : 2*q i ≤ c i) :
    loss q (candidate q c t) = ⊤ := by
  apply unsupported
  intro cover
  have e : candidate q c t i = 0 :=
    max_eq_right (sub_nonpos.mpr ((mul_le_mul_of_nonneg_right h hi.le).trans over))
  exact (cover i hi).ne' e

/-- Strict propriety, including competitors missing part of the target support. -/
theorem proper (hq : Law q) (hz : Law z) (ne : q ≠ z) : loss q q < loss q z := by
  have hcov : covers q q := fun _ h => h
  rw [supported hcov]
  by_cases hzCov : covers q z
  · rw [supported hzCov, WithTop.coe_lt_coe]
    let d (i : I) := -(q i * log (q i)) - -(q i * log (z i))
    have strict (i : I) (hi : q i ≠ z i) : d i < z i - q i := by
      rcases (hq.nonneg i).eq_or_lt with zero | pos
      · have h : q i < z i := lt_of_le_of_ne (zero.ge.trans (hz.nonneg i)) hi
        unfold d
        rw [← zero, zero_mul, zero_mul]
        linarith
      have hi' := hzCov i pos
      have hne : z i/q i ≠ 1 :=
        fun e => hi ((div_eq_one_iff_eq pos.ne').mp e).symm
      have e := log_lt_sub_one_of_pos (div_pos hi' pos) hne
      rw [log_div hi'.ne' pos.ne'] at e
      have h := mul_lt_mul_of_pos_left e pos
      rw [mul_sub (q i) (z i / q i), mul_div_cancel₀ _ pos.ne'] at h
      unfold d
      linarith
    have e : ∑ i, d i < ∑ i, (z i - q i) := by
      apply Finset.sum_lt_sum
      · intro i _
        by_cases eq : q i = z i
        · simp [d, eq]
        · exact (strict i eq).le
      · obtain ⟨i,hi⟩ := Function.ne_iff.mp ne
        exact ⟨i, Finset.mem_univ _, strict i hi⟩
    dsimp only [d] at e
    rw [Finset.sum_sub_distrib, Finset.sum_sub_distrib, hz.total, hq.total, sub_self] at e
    exact sub_neg.mp e
  · rw [unsupported hzCov]
    exact WithTop.coe_lt_top _

theorem must_move (hq : Law q) (hc : Law c) (pos : ∀ i, 0 < q i) (ne : q ≠ c) :
    candidate q c t ≠ q := by
  intro e
  have eq (i : I) : t*q i-c i = q i := by
    have hi := congrFun e i
    unfold candidate at hi
    rcases le_total 0 (t*q i-c i) with h | h
    · rwa [max_eq_left h] at hi
    · rw [max_eq_right h] at hi
      exact False.elim ((pos i).ne hi)
  have hsum : ∑ i, (t*q i-c i) = ∑ i, q i := Finset.sum_congr rfl (fun i _ => eq i)
  rw [Finset.sum_sub_distrib, ← Finset.mul_sum, hc.total, hq.total] at hsum
  have et : t = 2 := by linarith
  apply ne
  funext i
  have hi := eq i
  rw [et] at hi
  linarith

theorem strict_tradeoff (hq : Law q) (hc : Law c) (pos : ∀ i, 0 < q i) (ne : q ≠ c)
    (hp : optimal q c p) :
    loss q (mixture c p) < loss q (mixture c q) ∧ loss q q < loss q p := by
  obtain ⟨u, hu, hm⟩ := exists_level hq hc
  have hpos : 0 < u := lt_of_lt_of_le zero_lt_one hu.1
  have e := (unique_optimum hq hc).unique hp (solve hq hc hpos hm)
  rw [e]
  have diff := must_move (t := u) hq hc pos ne
  exact ⟨strict_optimum hq hc hpos hm hq diff, proper hq (candidate_law hm) (Ne.symm diff)⟩

theorem infinite_iff (q c : I → ℝ) (t : ℝ) :
    loss q (candidate q c t) = ⊤ ↔ ∃ i, 0 < q i ∧ t*q i ≤ c i := by
  constructor
  · intro h
    by_contra! no
    have cov : covers q (candidate q c t) := by
      intro i hi
      exact lt_of_lt_of_le (sub_pos.mpr (no i hi)) (le_max_left _ _)
    rw [supported cov] at h
    exact (WithTop.coe_lt_top _).ne h
  · rintro ⟨i, hi, h⟩
    apply unsupported
    intro cov
    have e : candidate q c t i = 0 := max_eq_right (sub_nonpos.mpr h)
    exact (cov i hi).ne' e

theorem unchanged_iff (hq : Law q) (hc : Law c) :
    optimal q c q ↔ ∃ k : ℝ, 0 ≤ k ∧ k ≤ 1 ∧ ∀ i, 0 < q i → c i = k * q i := by
  constructor
  · intro opt
    obtain ⟨u, hu, hm⟩ := exists_level hq hc
    have hpos : 0 < u := lt_of_lt_of_le zero_lt_one hu.1
    have e := (unique_optimum hq hc).unique (solve hq hc hpos hm) opt
    refine ⟨u-1, sub_nonneg.mpr hu.1, by linarith [hu.2], ?_⟩
    intro i hi
    have e' := congrFun e i
    unfold candidate at e'
    rcases le_total 0 (u*q i-c i) with pos|neg
    · rw [max_eq_left pos] at e'
      linarith
    · rw [max_eq_right neg] at e'
      exact False.elim (hi.ne e')
  · rintro ⟨k, hk, _, prop⟩
    have e : candidate q c (1+k) = q := by
      funext i
      unfold candidate
      rcases (hq.nonneg i).eq_or_lt with zero | pos
      · rw [← zero, mul_zero, max_eq_right (by linarith [hc.nonneg i])]
      · rw [prop i pos, show (1+k)*q i-k*q i = q i by ring, max_eq_left pos.le]
    have hm : mass q c (1+k) = 1 := by rw [mass, e, hq.total]
    have h := solve hq hc (by linarith : 0 < 1+k) hm
    rwa [e] at h

/-- Binary example, all probabilities strictly positive. -/
def truth (_ : Bool) : ℝ := 1/2
def count (i : Bool) : ℝ := if i then 3/4 else 1/4
def residual (i : Bool) : ℝ := if i then 1/4 else 3/4

theorem example_finite :
    optimal truth count residual ∧ mixture count residual = truth ∧
    loss truth (mixture count residual) < loss truth (mixture count truth) ∧
    loss truth truth < loss truth residual ∧ loss truth residual < ⊤ ∧
    loss truth (mixture count truth) < ⊤ := by
  have hq : Law truth := by
    constructor
    · intro i
      norm_num [truth]
    · norm_num [Fintype.sum_bool, truth]
  have hc : Law count := by
    constructor
    · intro i
      cases i <;> norm_num [count]
    · norm_num [Fintype.sum_bool, count]
  have e : candidate truth count 2 = residual := by
    funext i
    cases i <;> norm_num [candidate, truth, count, residual]
  have hm : mass truth count 2 = 1 := by
    rw [mass, e]
    norm_num [residual, Fintype.sum_bool]
  have opt : optimal truth count residual := e ▸ solve hq hc (by norm_num : (0:ℝ)<2) hm
  have pos : ∀ i, 0 < truth i := fun _ => by norm_num [truth]
  have ne : truth ≠ count := by
    intro h
    have h' := congrFun h true
    norm_num [truth, count] at h'
  obtain ⟨mixgain, neuralcost⟩ := strict_tradeoff hq hc pos ne opt
  refine ⟨opt, ?_, mixgain, neuralcost, ?_, ?_⟩
  · funext i
    cases i <;> norm_num [mixture, residual, count, truth]
  · have h : covers truth residual := by
      intro i _
      cases i <;> norm_num [residual]
    rw [supported h]
    exact WithTop.coe_lt_top _
  · have h : covers truth (mixture count truth) := by
      intro i _
      cases i <;> norm_num [mixture, count, truth]
    rw [supported h]
    exact WithTop.coe_lt_top _

end
end Population
#print axioms Population.supported
#print axioms Population.unsupported
#print axioms Population.mixture_law
#print axioms Population.exists_level
#print axioms Population.candidate_law
#print axioms Population.level_growth
#print axioms Population.unique_level
#print axioms Population.candidate_covers
#print axioms Population.coordinate
#print axioms Population.finite_strict
#print axioms Population.strict_optimum
#print axioms Population.solve
#print axioms Population.unique_optimum
#print axioms Population.exact_fit_iff
#print axioms Population.standalone_infinite
#print axioms Population.proper
#print axioms Population.must_move
#print axioms Population.strict_tradeoff
#print axioms Population.infinite_iff
#print axioms Population.unchanged_iff
#print axioms Population.example_finite
