import Mathlib.Tactic.FinCases
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
Geometry of an additive copy mixture. The native and target distributions
p,q live on a common finite vocabulary. The copy distribution is arbitrary
but supported in S. Zero probabilities are allowed. The total-variation
projection is exact for every fixed mixture weight, including 0 and 1.
-/
namespace MixtureGeometry
noncomputable section
open Finset
variable {I : Type*} [Fintype I] [DecidableEq I]

def Law (p : I → ℝ) : Prop := (∀ i, 0 ≤ p i) ∧ ∑ i, p i = 1
def Supported (S : Finset I) (r : I → ℝ) : Prop :=
  Law r ∧ ∀ i, i ∉ S → r i = 0
def mass (S : Finset I) (p : I → ℝ) := ∑ i ∈ S, p i
def Valid (a : ℝ) : Prop := 0 ≤ a ∧ a ≤ 1
def base (p : I → ℝ) (a : ℝ) (i : I) := (1-a)*p i
def mix (p r : I → ℝ) (a : ℝ) (i : I) := base p a i + a*r i

/-- Equality of outside conditionals in cross-multiplied form.
It remains meaningful even when the target has no outside mass. -/
def SameOutside (S : Finset I) (p q : I → ℝ) : Prop :=
  ∀ i, i ∉ S → q i * (1-mass S p) = p i * (1-mass S q)

def weight (S : Finset I) (p q : I → ℝ) := (mass S q - mass S p) / (1-mass S p)
def tv (v q : I → ℝ) := (∑ i, |v i - q i|) / 2
def excess (v q : I → ℝ) := ∑ i, max (v i - q i) 0
def outsideDeficit (S : Finset I) (f q : I → ℝ) :=
  ∑ i, if i ∈ S then 0 else max (q i - f i) 0
def room (S : Finset I) (f q : I → ℝ) (i : I) :=
  if i ∈ S then max (q i - f i) 0 else 0
def distance (S : Finset I) (p q : I → ℝ) (a : ℝ) :=
  max (excess (base p a) q) (outsideDeficit S (base p a) q)

variable {p q r : I → ℝ} {S : Finset I} {a : ℝ}

omit [DecidableEq I] in
theorem mix_law (hp : Law p) (hr : Law r) (ha : Valid a) : Law (mix p r a) := by
  constructor
  · exact fun i => add_nonneg (mul_nonneg (sub_nonneg.mpr ha.2) (hp.1 i))
      (mul_nonneg ha.1 (hr.1 i))
  · unfold mix base
    rw [sum_add_distrib, ← mul_sum, ← mul_sum, hp.2, hr.2]
    ring

omit [DecidableEq I] in
theorem mass_le_one (hp : Law p) (S : Finset I) : mass S p ≤ 1 := by
  exact (sum_le_sum_of_subset_of_nonneg (subset_univ S) (fun i _ _ => hp.1 i)).trans_eq hp.2

omit [DecidableEq I] in
theorem supported_mass (hr : Supported S r) : mass S r = 1 := by
  have e : (∑ i ∈ S, r i) = ∑ i, r i :=
    sum_subset (subset_univ S) fun i _ hi => hr.2 i hi
  exact e.trans hr.1.2

theorem normalize_on {d : I → ℝ} (h : ∀ i, 0 ≤ d i)
    (pos : 0 < mass S d) :
    Supported S (fun i => if i ∈ S then d i / mass S d else 0) := by
  refine ⟨⟨?_,?_⟩,fun i hi => if_neg hi⟩
  · intro i
    dsimp only
    split
    · exact div_nonneg (h i) pos.le
    · exact le_rfl
  · rw [sum_ite_mem, univ_inter]
    simp only [div_eq_mul_inv, ← sum_mul]
    exact mul_inv_cancel₀ pos.ne'

omit [DecidableEq I] in
theorem membership (p : I → ℝ) (hr : Supported S r) (a : ℝ) :
    mass S (mix p r a) = mass S p + a*(1-mass S p) := by
  have h := supported_mass hr
  unfold mass at *
  unfold mix base
  rw [sum_add_distrib, ← mul_sum, ← mul_sum, h]
  ring

omit [DecidableEq I] in
theorem necessary (hr : Supported S r) (ha : Valid a) (hb : mass S p < 1)
    (eq : mix p r a = q) : mass S p ≤ mass S q ∧ a = weight S p q := by
  subst q
  unfold weight
  rw [membership p hr]
  constructor
  · exact le_add_of_nonneg_right (mul_nonneg ha.1 (sub_nonneg.mpr hb.le))
  · rw [eq_div_iff (sub_pos.mpr hb).ne']
    ring

omit [DecidableEq I] in
theorem weight_valid (hq : Law q) (hb : mass S p < 1) (hn : mass S p ≤ mass S q) :
    Valid (weight S p q) :=
  ⟨div_nonneg (sub_nonneg.mpr hn) (sub_pos.mpr hb).le,
    (div_le_one (sub_pos.mpr hb)).mpr (sub_le_sub_right (mass_le_one hq S) _)⟩

omit [Fintype I] [DecidableEq I] in
theorem outside_match (hb : mass S p < 1) (same : SameOutside S p q)
    (i : I) (hi : i ∉ S) : q i = base p (weight S p q) i := by
  unfold base weight
  have pos := sub_pos.mpr hb
  field_simp
  linarith [same i hi]

omit [DecidableEq I] in
theorem mix_lower (p : I → ℝ) (hr : Supported S r) (ha : Valid a) (i : I) :
    base p a i ≤ mix p r a i :=
  le_add_of_nonneg_right (mul_nonneg ha.1 (hr.1.1 i))

omit [DecidableEq I] in
theorem mix_outside (p : I → ℝ) (hr : Supported S r) (a : ℝ)
    (i : I) (hi : i ∉ S) : mix p r a i = base p a i := by
  rw [mix, hr.2 i hi, mul_zero, add_zero]

omit [Fintype I] [DecidableEq I] in
/-- At zero weight the copy distribution is immaterial. -/
theorem zero_mix (p r : I → ℝ) : mix p r 0 = p := by
  funext i
  simp [mix, base]

omit [Fintype I] [DecidableEq I] in
/-- At positive weight each residual coordinate is forced. -/
theorem unique_copy (ha : 0 < a) (eq : mix p r a = q) (i : I) :
    r i = (q i - base p a i) / a := by
  subst q
  rw [eq_div_iff ha.ne', mix]
  ring

omit [DecidableEq I] in
/-- Exact criterion at positive weight. Outside equality supplies support
of the residual and the floor supplies its nonnegativity. -/
theorem positive_feasibility (hp : Law p) (hq : Law q) (ha : Valid a) (pos : 0 < a) :
    (∃ r, Supported S r ∧ mix p r a = q) ↔
      (∀ i, i ∈ S → base p a i ≤ q i) ∧ (∀ i, i ∉ S → q i = base p a i) := by
  constructor
  · rintro ⟨r,hr,rfl⟩
    exact ⟨fun i _ => mix_lower p hr ha i, fun i hi => mix_outside p hr a i hi⟩
  · rintro ⟨inside,outside⟩
    let d := fun i => (q i - base p a i) / a
    refine ⟨d,⟨⟨?_,?_⟩,?_⟩,?_⟩
    · intro i
      by_cases hi : i ∈ S
      · exact div_nonneg (sub_nonneg.mpr (inside i hi)) pos.le
      · simp [d,outside i hi]
    · simp only [d, div_eq_mul_inv, ← sum_mul, sum_sub_distrib, base, ← mul_sum, hp.2,hq.2]
      rw [show (1:ℝ) - (1-a)*1 = a by ring, mul_inv_cancel₀ pos.ne']
    · intro i hi
      simp [d,outside i hi]
    · funext i
      unfold mix d
      rw [mul_div_cancel₀ _ pos.ne']
      ring

omit [DecidableEq I] in
theorem tv_excess (hp : Law p) (hq : Law q) : tv p q = excess p q := by
  have e : (∑ i, |p i - q i|) + ∑ i, (p i - q i) =
      ∑ i, 2 * max (p i - q i) 0 := by
    rw [← sum_add_distrib]
    apply sum_congr rfl
    intro i _
    rcases le_total 0 (p i - q i) with h|h
    · rw [abs_of_nonneg h, max_eq_left h]; ring
    · rw [abs_of_nonpos h, max_eq_right h]; ring
  rw [sum_sub_distrib, hp.2, hq.2, ← mul_sum] at e
  unfold tv excess
  linarith

omit [DecidableEq I] in
theorem tv_deficit (hp : Law p) (hq : Law q) : tv p q = excess q p := by
  rw [← tv_excess hq hp]
  unfold tv
  congr 1
  exact sum_congr rfl fun i _ => abs_sub_comm _ _

/-- The two one-sided lower bounds hold for every admissible copy head. -/
theorem distance_lower (hp : Law p) (hq : Law q) (hr : Supported S r) (ha : Valid a) :
    distance S p q a ≤ tv (mix p r a) q := by
  have hv := mix_law hp hr.1 ha
  apply max_le
  · rw [tv_excess hv hq]
    exact sum_le_sum fun i _ =>
      max_le_max (sub_le_sub_right (mix_lower p hr ha i) _) le_rfl
  · rw [tv_deficit hv hq]
    apply sum_le_sum
    intro i _
    by_cases hi : i ∈ S
    · rw [if_pos hi]
      exact le_max_right _ _
    · rw [if_neg hi, mix_outside p hr a i hi]

omit [Fintype I] in
theorem room_nonneg (S : Finset I) (f q : I → ℝ) (i : I) : 0 ≤ room S f q i := by
  unfold room
  split
  · exact le_max_right _ _
  exact le_rfl

/-- If the copy budget fits in the unsatisfied demand on S, filling only
those coordinates adds no excess beyond the floor. -/
theorem small_budget (hp : Law p) (hq : Law q) (hr : Supported S r) (ha : Valid a)
    (fits : ∀ i, a*r i ≤ room S (base p a) q i) :
    tv (mix p r a) q = distance S p q a := by
  apply le_antisymm _ (distance_lower hp hq hr ha)
  apply le_trans _ (le_max_left _ _)
  rw [tv_excess (mix_law hp hr.1 ha) hq]
  apply sum_le_sum
  intro i _
  by_cases hi : i ∈ S
  · have h := fits i
    rw [room,if_pos hi] at h
    unfold mix
    rcases le_total (q i) (base p a i) with k|k
    · rw [max_eq_right (sub_nonpos.mpr k)] at h
      exact max_le_max (by linarith) le_rfl
    · rw [max_eq_left (sub_nonneg.mpr k)] at h
      rw [max_eq_right (sub_nonpos.mpr k)]
      exact max_le (by linarith) le_rfl
  · rw [mix_outside p hr a i hi]

/-- Otherwise one can cover every interior shortfall. The only remaining
deficits are outside S and no copy distribution can change them. -/
theorem large_budget (hp : Law p) (hq : Law q) (hr : Supported S r) (ha : Valid a)
    (fills : ∀ i, room S (base p a) q i ≤ a*r i) :
    tv (mix p r a) q = distance S p q a := by
  apply le_antisymm _ (distance_lower hp hq hr ha)
  apply le_trans _ (le_max_right _ _)
  rw [tv_deficit (mix_law hp hr.1 ha) hq]
  apply sum_le_sum
  intro i _
  by_cases hi : i ∈ S
  · rw [if_pos hi]
    have h := fills i
    rw [room,if_pos hi] at h
    have k := (le_max_left _ _).trans h
    unfold mix
    exact max_le (by linarith) le_rfl
  · rw [if_neg hi,mix_outside p hr a i hi]

/-- The exact best total variation at fixed a, attained even at the two
endpoints. This needs no proportionality assumption on outside tokens. -/
theorem minimum_tv (hp : Law p) (hq : Law q) (hb : 0 < mass S p) (ha : Valid a) :
    ∃ r, Supported S r ∧ tv (mix p r a) q = distance S p q a := by
  let d := room S (base p a) q
  have hd : ∀ i, 0 ≤ d i := room_nonneg _ _ _
  by_cases pos : 0 < mass S d
  · let s := fun i => if i ∈ S then d i / mass S d else 0
    have hs : Supported S s := normalize_on hd pos
    have per (i : I) : mass S d * s i = d i := by
      by_cases hi : i ∈ S
      · simp only [s, if_pos hi, mul_div_cancel₀ _ pos.ne']
      · simp [s, hi, d, room]
    refine ⟨s,hs,?_⟩
    rcases le_total a (mass S d) with h|h
    · apply small_budget hp hq hs ha
      intro i
      exact (mul_le_mul_of_nonneg_right h (hs.1.1 i)).trans_eq (per i)
    · apply large_budget hp hq hs ha
      intro i
      exact (per i).symm.trans_le (mul_le_mul_of_nonneg_right h (hs.1.1 i))
  · have hs := normalize_on hp.1 hb
    refine ⟨_,hs,large_budget hp hq hs ha ?_⟩
    intro i
    have k : d i ≤ 0 := by
      by_cases hi : i ∈ S
      · exact (single_le_sum (f:=d) (fun j _ => hd j) hi).trans (le_of_not_gt pos)
      · simp [d,room,hi]
    exact k.trans (mul_nonneg ha.1 (hs.1.1 i))

/-- At zero weight the only feasible target is p, even if its mass
on S is the same as the target's. The copy law is arbitrary. -/
theorem zero_feasibility (hp : Law p) (hb : 0 < mass S p) (q : I → ℝ) :
    (∃ r, Supported S r ∧ mix p r 0 = q) ↔ p = q := by
  constructor
  · rintro ⟨r,_,eq⟩
    rwa [zero_mix] at eq
  · rintro rfl
    exact ⟨_,normalize_on hp.1 hb,zero_mix _ _⟩

/-- Full feasibility criterion at a specified mixing weight, with the
zero endpoint covered by normalization rather than division by zero. -/
theorem fixed_iff (hp : Law p) (hq : Law q) (hb : 0 < mass S p) (ha : Valid a) :
    (∃ r, Supported S r ∧ mix p r a = q) ↔
      (∀ i, i ∈ S → base p a i ≤ q i) ∧ (∀ i, i ∉ S → q i = base p a i) := by
  rcases ha.1.eq_or_lt with e|h
  · subst a
    rw [zero_feasibility hp hb, show base p 0 = p by funext i; simp [base]]
    constructor
    · rintro rfl
      exact ⟨fun _ _ => le_rfl,fun _ _ => rfl⟩
    · rintro ⟨inside,outside⟩
      have k (i : I) (_ : i ∈ univ) : 0 ≤ q i - p i := by
        by_cases hi : i ∈ S
        · exact sub_nonneg.mpr (inside i hi)
        · rw [outside i hi,sub_self]
      have eq : ∑ i, (q i-p i) = 0 := by rw [sum_sub_distrib,hq.2,hp.2,sub_self]
      funext i
      exact (sub_eq_zero.mp ((sum_eq_zero_iff_of_nonneg k).mp eq i (mem_univ i))).symm
  · exact positive_feasibility hp hq ha h

/-- A target with proportional outside probabilities is attainable at some
weight exactly when the membership constraint and the interior floors hold. -/
theorem matched_iff (hp : Law p) (hq : Law q) (hb : 0 < mass S p)
    (hB : mass S p < 1) (same : SameOutside S p q) :
    (∃ a r, Valid a ∧ Supported S r ∧ mix p r a = q) ↔
      mass S p ≤ mass S q ∧ (∀ i, i ∈ S → base p (weight S p q) i ≤ q i) := by
  constructor
  · rintro ⟨a,r,ha,hr,e⟩
    obtain ⟨hn,w⟩ := necessary hr ha hB e
    rw [← w]
    exact ⟨hn, ((fixed_iff hp hq hb ha).mp ⟨r,hr,e⟩).1⟩
  · rintro ⟨hn,inside⟩
    have valid := weight_valid hq hB hn
    obtain ⟨r,hr,e⟩ := (fixed_iff hp hq hb valid).mpr ⟨inside,outside_match hB same⟩
    exact ⟨_,r,valid,hr,e⟩

theorem matched_distance (hB : mass S p < 1) (same : SameOutside S p q) :
    distance S p q (weight S p q) =
      ∑ i ∈ S, max (base p (weight S p q) i - q i) 0 := by
  let a := weight S p q
  have out : outsideDeficit S (base p a) q = 0 := by
    apply sum_eq_zero
    intro i _
    by_cases hi : i ∈ S
    · rw [if_pos hi]
    · rw [if_neg hi,outside_match hB same i hi]
      simp [a]
  unfold distance
  rw [out,max_eq_left (show 0 ≤ excess (base p a) q from sum_nonneg fun _ _ => le_max_right _ _)]
  symm
  exact sum_subset (subset_univ S) fun i _ hi => by
    rw [outside_match hB same i hi, sub_self, max_self]

/-- At the forced weight, the sum of all interior floor violations
is the exact unavoidable probability error. -/
theorem minimum_matched (hp : Law p) (hq : Law q) (hb : 0 < mass S p)
    (hB : mass S p < 1) (same : SameOutside S p q) (hn : mass S p ≤ mass S q) :
    let a := weight S p q
    let d := ∑ i ∈ S, max (base p a i - q i) 0
    (∃ r, Supported S r ∧ tv (mix p r a) q = d) ∧
      (∀ r, Supported S r → d ≤ tv (mix p r a) q) := by
  dsimp only
  rw [← matched_distance hB same]
  have ha := weight_valid hq hB hn
  exact ⟨minimum_tv hp hq hb ha, fun _ hr => distance_lower hp hq hr ha⟩

/-- Three positive tokens. Memory membership rises from 1/2 to 3/4.
At the forced weight 1/2, the first token cannot drop from 3/8 to 1/8.
The unavoidable TV error is exactly 1/16 when matching membership. -/
theorem three_tokens :
    let S : Finset (Fin 3) := {0,1}
    let p := fun i : Fin 3 => if i = 0 then (3:ℝ)/8 else if i = 1 then 1/8 else 4/8
    let q := fun i : Fin 3 => if i = 0 then (1:ℝ)/8 else if i = 1 then 5/8 else 2/8
    Law p ∧ Law q ∧ SameOutside S p q ∧ mass S p = 1/2 ∧ mass S q = 3/4 ∧
    weight S p q = 1/2 ∧ distance S p q (1/2) = 1/16 ∧
    ¬(∃ a r, Valid a ∧ Supported S r ∧ mix p r a = q) := by
  intro S p q
  have hp : Law p := by
    constructor
    · intro i; fin_cases i <;> norm_num [p]
    · norm_num [p, Fin.sum_univ_three, show (2:Fin 3) ≠ 0 by decide, show (2:Fin 3) ≠ 1 by decide]
  have hq : Law q := by
    constructor
    · intro i; fin_cases i <;> norm_num [q]
    · norm_num [q, Fin.sum_univ_three, show (2:Fin 3) ≠ 0 by decide, show (2:Fin 3) ≠ 1 by decide]
  have hb : mass S p = 1/2 := by norm_num [mass, S, p]
  have hn : mass S q = 3/4 := by norm_num [mass, S, q]
  have b0 : 0 < mass S p := by rw [hb]; norm_num
  have b1 : mass S p < 1 := by rw [hb]; norm_num
  have same : SameOutside S p q := by
    intro i hi
    rw [hb,hn]
    fin_cases i
    · exfalso; apply hi; simp [S]
    · exfalso; apply hi; simp [S]
    · norm_num [p,q, show (2:Fin 3) ≠ 0 by decide, show (2:Fin 3) ≠ 1 by decide]
  have w : weight S p q = 1/2 := by rw [weight, hb, hn]; norm_num
  refine ⟨hp,hq,same,hb,hn,w,?_,?_⟩
  · have d := matched_distance b1 same
    rw [w] at d
    rw [d]
    norm_num [base,S,p,q]
  · intro h
    have e := ((matched_iff hp hq b0 b1 same).mp h).2 0 (by simp [S])
    rw [w] at e
    norm_num [base,p,q] at e


omit [DecidableEq I] in
theorem mass_nonneg (hp : Law p) (T : Finset I) : 0 ≤ mass T p :=
  sum_nonneg fun i _ => hp.1 i

omit [DecidableEq I] in
theorem partial_bound (hp : Law p) (hq : Law q) (T : Finset I) :
    mass T p - mass T q ≤ tv p q := by
  rw [tv_excess hp hq, mass, mass, ← sum_sub_distrib]
  exact (sum_le_sum (s := T) (fun i _ => le_max_left (p i - q i) (0:ℝ))).trans
    (sum_le_sum_of_subset_of_nonneg (subset_univ T) (fun i _ _ => le_max_right _ _))

/-- Linear inequalities for the retained native weight z. -/
def Fits (S : Finset I) (p q : I → ℝ) (z d : ℝ) : Prop :=
  (∀ T, z * mass T p - mass T q ≤ d) ∧
  (∀ U, U ⊆ univ \ S → mass U q - z * mass U p ≤ d)

theorem fits_necessary (hp : Law p) (hq : Law q) (ha : Valid a) (hr : Supported S r)
    {d : ℝ} (h : tv (mix p r a) q ≤ d) : Fits S p q (1-a) d := by
  have hv := mix_law hp hr.1 ha
  constructor
  · intro T
    apply le_trans _ ((partial_bound hv hq T).trans h)
    apply sub_le_sub_right
    rw [mass, mass, mul_sum]
    exact sum_le_sum fun i _ => mix_lower p hr ha i
  · intro U hu
    have k : mass U (mix p r a) = (1-a) * mass U p := by
      rw [mass, mass, mul_sum]
      exact sum_congr rfl fun i hi => mix_outside p hr a i (mem_sdiff.mp (hu hi)).2
    rw [← k]
    have e := partial_bound hq hv U
    rw [tv_excess hq hv, ← tv_deficit hv hq] at e
    exact e.trans h

/-- A subset inequality suffices because the positive part is the
difference of masses on the subset of positive coordinates. -/
theorem fits_sufficient {z d : ℝ} (h : Fits S p q z d) :
    distance S p q (1-z) ≤ d := by
  apply max_le
  · let T := univ.filter fun i => q i ≤ z * p i
    have e : excess (base p (1-z)) q = z * mass T p - mass T q := by
      unfold T mass excess
      rw [mul_sum, ← sum_sub_distrib, sum_filter]
      apply sum_congr rfl
      intro i _
      rw [base, sub_sub_cancel]
      split
      · exact max_eq_left (by linarith)
      · exact max_eq_right (by linarith)
    exact e.trans_le (h.1 T)
  · let U := univ.filter fun i => i ∉ S ∧ z*p i ≤ q i
    have sub : U ⊆ univ \ S :=
      fun i hi => mem_sdiff.mpr ⟨mem_univ _,(mem_filter.mp hi).2.1⟩
    have e : outsideDeficit S (base p (1-z)) q = mass U q - z * mass U p := by
      unfold U mass outsideDeficit
      rw [mul_sum, ← sum_sub_distrib, sum_filter]
      apply sum_congr rfl
      intro i _
      rw [base, sub_sub_cancel]
      by_cases hi : i ∈ S
      · simp [hi]
      · rw [if_neg hi]
        split
        next hx => exact max_eq_left (sub_nonneg.mpr hx.2)
        next hx => exact max_eq_right (sub_nonpos.mpr (le_of_not_ge (fun h => hx ⟨hi,h⟩)))
    exact e.trans_le (h.2 U sub)

/-- Necessary and sufficient inequalities with no mixture parameter.
T is any subset of the vocabulary. U can contain only tokens outside S. -/
def Certificate (S : Finset I) (p q : I → ℝ) (d : ℝ) : Prop :=
  ∀ U, U ⊆ univ \ S → mass U q - mass U p ≤ d ∧
    ∀ T, mass T p * mass U q - mass T q * mass U p ≤ d * (mass T p + mass U p)

theorem certificate_necessary (hp : Law p) {z d : ℝ} (hz : Valid z)
    (fits : Fits S p q z d) : Certificate S p q d := by
  intro U hU
  have y := fits.2 U hU
  constructor
  · linarith [mul_le_of_le_one_left (mass_nonneg hp U) hz.2]
  · intro T
    linarith [mul_le_mul_of_nonneg_left y (mass_nonneg hp T),
      mul_le_mul_of_nonneg_left (fits.1 T) (mass_nonneg hp U)]

/-- Among native retention weights large enough to cover every outside
deficit up to d, take the least one. The cross inequalities ensure
that it respects every floor on the whole vocabulary. -/
theorem certificate_sufficient (hp : Law p) (hq : Law q) {d : ℝ} (hd : 0 ≤ d)
    (cert : Certificate S p q d) : ∃ z, Valid z ∧ Fits S p q z d := by
  let D := (univ \ S).powerset
  let f := fun U => (mass U q - d) / mass U p
  have empty : (∅ : Finset I) ∈ D := mem_powerset.mpr (empty_subset _)
  obtain ⟨U,hU,hmax⟩ := exists_max_image D f ⟨∅,empty⟩
  have cu := cert U (mem_powerset.mp hU)
  have e : f ∅ = 0 := by simp [f,mass]
  have pos := e.symm.trans_le (hmax ∅ empty)
  have top : f U ≤ 1 := by
    rcases (mass_nonneg hp U).eq_or_lt with h|h
    · simp [f, ← h]
    · exact (div_le_one h).mpr (by linarith [cu.1])
  refine ⟨f U,⟨pos,top⟩,?_,?_⟩
  · intro T
    rcases (mass_nonneg hp U).eq_or_lt with k|k
    · have zero : f U = 0 := by simp [f, ← k]
      rw [zero,zero_mul]
      linarith [mass_nonneg hq T]
    · have eq : f U * mass U p = mass U q - d := div_mul_cancel₀ _ k.ne'
      apply le_of_mul_le_mul_right _ k
      linarith [cu.2 T,congrArg (fun t => mass T p * t) eq]
  · intro V hV
    rcases (mass_nonneg hp V).eq_or_lt with k|k
    · have h := (cert V hV).1
      rw [← k, mul_zero]
      linarith
    · have h := (div_le_iff₀ k).mp (hmax V (mem_powerset.mpr hV))
      linarith

/-- Exact global feasibility at TV tolerance d, optimizing over both the
mixture weight and the support-only copy law. -/
theorem global_iff (hp : Law p) (hq : Law q) (hb : 0 < mass S p)
    {d : ℝ} (hd : 0 ≤ d) :
    (∃ a r, Valid a ∧ Supported S r ∧ tv (mix p r a) q ≤ d) ↔
      Certificate S p q d := by
  constructor
  · rintro ⟨a,r,ha,hr,h⟩
    exact certificate_necessary hp ⟨sub_nonneg.mpr ha.2, sub_le_self _ ha.1⟩
      (fits_necessary hp hq ha hr h)
  · intro h
    obtain ⟨z,hz,hf⟩ := certificate_sufficient hp hq hd h
    have ha : Valid (1-z) := ⟨sub_nonneg.mpr hz.2, sub_le_self _ hz.1⟩
    obtain ⟨r,hr,k⟩ := minimum_tv hp hq hb ha
    exact ⟨_,r,ha,hr,k.trans_le (fits_sufficient hf)⟩

/-- In the same example, allowing a membership error improves the best
attainable TV to 1/28. Copying the second token with weight 4/7 attains it. -/
theorem three_tokens_global :
    let S : Finset (Fin 3) := {0,1}
    let p := fun i : Fin 3 => if i = 0 then (3:ℝ)/8 else if i = 1 then 1/8 else 4/8
    let q := fun i : Fin 3 => if i = 0 then (1:ℝ)/8 else if i = 1 then 5/8 else 2/8
    let r := fun i : Fin 3 => if i = 1 then (1:ℝ) else 0
    Valid (4/7) ∧ Supported S r ∧ tv (mix p r (4/7)) q = 1/28 ∧
    ∀ a s, Valid a → Supported S s → 1/28 ≤ tv (mix p s a) q := by
  intro S p q r
  have hp : Law p := three_tokens.1
  have hq : Law q := three_tokens.2.1
  have h0 : (2:Fin 3) ≠ 0 := by decide
  have h1 : (2:Fin 3) ≠ 1 := by decide
  refine ⟨by norm_num [Valid],⟨⟨?_,?_⟩,?_⟩,?_,?_⟩
  · intro i
    unfold r
    split <;> norm_num
  · simp [r]
  · intro i hi
    have ne : i ≠ 1 := by intro e; apply hi; simp [e,S]
    exact if_neg ne
  · norm_num [tv,mix,base,Fin.sum_univ_three,p,q,r,h0,h1]
  · intro a s ha hs
    have k := fits_necessary hp hq ha hs (le_refl _)
    have h := certificate_necessary hp ⟨sub_nonneg.mpr ha.2,sub_le_self _ ha.1⟩ k
    have sub : ({2}:Finset (Fin 3)) ⊆ univ \ S := by simp [S,h0,h1]
    have w := (h {2} sub).2 {0}
    norm_num [mass,p,q,h0,h1] at w ⊢
    linarith

/-- The crossing used by a scalar numerical search attains the global
minimum. Larger native retention raises the floor excess, while smaller
retention raises the outside deficit. -/
theorem crossing (hp : Law p) (hq : Law q) (hb : 0 < mass S p) (ha : Valid a)
    (equal : excess (base p a) q = outsideDeficit S (base p a) q) :
    (∃ r, Supported S r ∧ tv (mix p r a) q = excess (base p a) q) ∧
    (∀ c s, Valid c → Supported S s → excess (base p a) q ≤ tv (mix p s c) q) := by
  have k : distance S p q a = excess (base p a) q := by
    rw [distance,← equal,max_self]
  constructor
  · obtain ⟨r,hr,e⟩ := minimum_tv hp hq hb ha
    exact ⟨r,hr,e.trans k⟩
  · intro c s hc hs
    apply le_trans _ (distance_lower hp hq hs hc)
    rcases le_total c a with h|h
    · apply le_trans _ (le_max_left _ _)
      exact sum_le_sum fun i _ =>
        max_le_max (sub_le_sub_right (mul_le_mul_of_nonneg_right
          (sub_le_sub_left h 1) (hp.1 i)) _) le_rfl
    · rw [equal]
      apply le_trans _ (le_max_right _ _)
      apply sum_le_sum
      intro i _
      by_cases hi : i ∈ S
      · rw [if_pos hi,if_pos hi]
      · rw [if_neg hi,if_neg hi]
        exact max_le_max (sub_le_sub_left (mul_le_mul_of_nonneg_right
          (sub_le_sub_left h 1) (hp.1 i)) _) le_rfl

#print axioms mix_law
#print axioms mass_le_one
#print axioms supported_mass
#print axioms normalize_on
#print axioms membership
#print axioms necessary
#print axioms weight_valid
#print axioms outside_match
#print axioms mix_lower
#print axioms mix_outside
#print axioms zero_mix
#print axioms unique_copy
#print axioms positive_feasibility
#print axioms tv_excess
#print axioms tv_deficit
#print axioms distance_lower
#print axioms room_nonneg
#print axioms small_budget
#print axioms large_budget
#print axioms minimum_tv
#print axioms zero_feasibility
#print axioms fixed_iff
#print axioms matched_iff
#print axioms matched_distance
#print axioms minimum_matched
#print axioms three_tokens
#print axioms mass_nonneg
#print axioms partial_bound
#print axioms fits_necessary
#print axioms fits_sufficient
#print axioms certificate_necessary
#print axioms certificate_sufficient
#print axioms global_iff
#print axioms three_tokens_global
#print axioms crossing
end
end MixtureGeometry
