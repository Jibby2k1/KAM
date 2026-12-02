import Mathlib.Data.Real.Basic
import Mathlib.Data.Fintype.Card
import Mathlib.Data.Finset.Powerset
import Mathlib.Data.Finset.Max
import Mathlib.Data.Finset.Sigma
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Group.Finset.Piecewise
import Mathlib.Algebra.BigOperators.Group.Finset.Sigma
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp

/-!
# Frozen address observability on complete counterfactual families

One deterministic decoder reads exactly an observable tuple and emits one
required address. Every view of every selected family must be correct.
-/

namespace KAM.CompleteAddressObservability

open scoped BigOperators
noncomputable section

structure Table (Family : Type*) (View : Family → Type*)
    (Observable Address : Type*) where
  observe : (f : Family) → View f → Observable
  required : (f : Family) → View f → Address

variable {Family : Type*} {View : Family → Type*} {Observable Address : Type*}

namespace Table

def Compatible (T : Table Family View Observable Address) (f g : Family) : Prop :=
  ∀ (i : View f) (j : View g), T.observe f i = T.observe g j → T.required f i = T.required g j

def InternallyConsistent (T : Table Family View Observable Address) (f : Family) : Prop :=
  T.Compatible f f

def Admissible (T : Table Family View Observable Address) (selected : Finset Family) : Prop :=
  (∀ f ∈ selected, T.InternallyConsistent f) ∧
  ∀ f ∈ selected, ∀ g ∈ selected, f ≠ g → T.Compatible f g

def Demand (T : Table Family View Observable Address) (selected : Finset Family)
    (x : Observable) (a : Address) : Prop :=
  ∃ f ∈ selected, ∃ i : View f, T.observe f i = x ∧ T.required f i = a

def FamilyCorrect (T : Table Family View Observable Address)
    (decode : Observable → Address) (f : Family) : Prop :=
  ∀ i : View f, decode (T.observe f i) = T.required f i

def Solves (T : Table Family View Observable Address)
    (selected : Finset Family) (decode : Observable → Address) : Prop :=
  ∀ f ∈ selected, T.FamilyCorrect decode f

theorem compatibility_symmetric (T : Table Family View Observable Address) (f g : Family) :
    T.Compatible f g ↔ T.Compatible g f := by
  constructor <;> intro same i j obs <;> exact (same j i obs.symm).symm

theorem admitted_families_are_coherent (T : Table Family View Observable Address)
    (selected : Finset Family) (good : T.Admissible selected)
    {f g : Family} (hf : f ∈ selected) (hg : g ∈ selected) :
    T.Compatible f g := by
  by_cases h : f = g
  · subst g
    exact good.1 f hf
  · exact good.2 f hf g hg h

theorem union_demand_is_functional (T : Table Family View Observable Address)
    (selected : Finset Family) (good : T.Admissible selected) {x : Observable} {a b : Address}
    (ha : T.Demand selected x a) (hb : T.Demand selected x b) :
    a = b := by
  rcases ha with ⟨f,hf,i,hix,hia⟩
  rcases hb with ⟨g,hg,j,hjx,hjb⟩
  exact hia.symm.trans ((T.admitted_families_are_coherent selected good hf hg i j (hix.trans hjx.symm)).trans hjb)

def selectedPartial (T : Table Family View Observable Address) (selected : Finset Family)
    (x : Observable) : Option Address := by
  classical
  exact if h : ∃ a, T.Demand selected x a then some (Classical.choose h) else none

theorem no_demand_means_none (T : Table Family View Observable Address) (selected : Finset Family)
    (x : Observable) :
    T.selectedPartial selected x = none ↔ ¬ ∃ a, T.Demand selected x a := by
  classical
  unfold selectedPartial
  split <;> simp_all

theorem partial_exactly_represents_demands (T : Table Family View Observable Address)
    (selected : Finset Family) (good : T.Admissible selected) (x : Observable) (a : Address) :
    T.selectedPartial selected x = some a ↔ T.Demand selected x a := by
  classical
  unfold selectedPartial
  split
  · rename_i h
    constructor
    · intro eq
      rw [← Option.some.inj eq]
      exact Classical.choose_spec h
    · intro demand
      exact congrArg some (T.union_demand_is_functional selected good (Classical.choose_spec h) demand)
  · rename_i h
    simp only [reduceCtorEq, false_iff]
    exact fun demand => h ⟨a,demand⟩

theorem single_family_partial_function (T : Table Family View Observable Address)
    [DecidableEq Family] (f : Family) (internal : T.InternallyConsistent f) :
    ∃ p : Observable → Option Address, ∀ x a,
      p x = some a ↔ ∃ i : View f, T.observe f i = x ∧ T.required f i = a := by
  refine ⟨T.selectedPartial {f}, ?_⟩
  have good : T.Admissible {f} := by
    refine ⟨?_, ?_⟩
    · intro g hg
      obtain rfl := Finset.mem_singleton.mp hg
      exact internal
    · intro g hg k hk ne
      obtain rfl := Finset.mem_singleton.mp hg
      obtain rfl := Finset.mem_singleton.mp hk
      exact False.elim (ne rfl)
  intro x a
  rw [T.partial_exactly_represents_demands {f} good x a]
  simp [Demand]

def chosenDecoder (T : Table Family View Observable Address)
    (selected : Finset Family) (fallback : Address) (x : Observable) : Address :=
  (T.selectedPartial selected x).getD fallback

theorem chosen_decoder_uses_explicit_default (T : Table Family View Observable Address)
    (selected : Finset Family) (fallback : Address) (x : Observable)
    (none : ¬ ∃ a, T.Demand selected x a) :
    T.chosenDecoder selected fallback x = fallback := by
  rw [chosenDecoder, (T.no_demand_means_none selected x).mpr none]
  rfl

theorem chosen_decoder_solves_admissible_families (T : Table Family View Observable Address)
    (selected : Finset Family) (fallback : Address) (good : T.Admissible selected) :
    T.Solves selected (T.chosenDecoder selected fallback) := by
  intro f hf i
  have visible : T.Demand selected (T.observe f i) (T.required f i) := ⟨f,hf,i,rfl,rfl⟩
  unfold chosenDecoder
  rw [(T.partial_exactly_represents_demands selected good (T.observe f i) (T.required f i)).mpr visible]
  rfl

theorem solved_set_is_admissible (T : Table Family View Observable Address)
    (selected : Finset Family) (decode : Observable → Address) (all : T.Solves selected decode) :
    T.Admissible selected := by
  have agree (f g : Family) (hf : f ∈ selected) (hg : g ∈ selected)
      (i : View f) (j : View g) (same : T.observe f i = T.observe g j) :
      T.required f i = T.required g j :=
    (all f hf i).symm.trans ((congrArg decode same).trans (all g hg j))
  exact ⟨fun f hf => agree f f hf hf, fun f hf g hg _ => agree f g hf hg⟩

/-- A joint solution can exist exactly when the chosen partial maps agree
wherever their domains meet, including every family internally. -/
theorem simultaneously_solvable_iff (T : Table Family View Observable Address)
    (selected : Finset Family) (fallback : Address) :
    (∃ decode, T.Solves selected decode) ↔ T.Admissible selected :=
  ⟨fun ⟨decode, all⟩ => T.solved_set_is_admissible selected decode all,
    fun good => ⟨T.chosenDecoder selected fallback, T.chosen_decoder_solves_admissible_families selected fallback good⟩⟩

def successful (T : Table Family View Observable Address)
    (panel : Finset Family) (decode : Observable → Address) : Finset Family := by
  classical
  exact panel.filter (T.FamilyCorrect decode)

theorem successful_subset_panel (T : Table Family View Observable Address)
    (panel : Finset Family) (decode : Observable → Address) :
    T.successful panel decode ⊆ panel := by
  classical
  exact Finset.filter_subset ..

theorem successful_is_admissible (T : Table Family View Observable Address)
    (panel : Finset Family) (decode : Observable → Address) :
    T.Admissible (T.successful panel decode) := by
  classical
  apply T.solved_set_is_admissible _ decode
  intro f hf
  exact (Finset.mem_filter.mp hf).2

theorem solved_subset_successful (T : Table Family View Observable Address)
    {panel selected : Finset Family} {decode : Observable → Address}
    (inside : selected ⊆ panel) (solve : T.Solves selected decode) :
    selected ⊆ T.successful panel decode := by
  classical
  intro f hf
  exact Finset.mem_filter.mpr ⟨inside hf, solve f hf⟩

private def admissibleSelections (T : Table Family View Observable Address)
    (panel : Finset Family) : Finset (Finset Family) := by
  classical
  exact panel.powerset.filter (T.Admissible)

private theorem mem_admissibleSelections (T : Table Family View Observable Address)
    (panel select : Finset Family) :
    select ∈ T.admissibleSelections panel ↔ select ⊆ panel ∧ T.Admissible select := by
  classical
  simp [admissibleSelections, Finset.mem_powerset]

private theorem empty_is_candidate (T : Table Family View Observable Address)
    (panel : Finset Family) : (∅ : Finset Family) ∈ T.admissibleSelections panel := by
  rw [T.mem_admissibleSelections panel]
  simp [Admissible]

/-- An independent set of internally consistent vertices attains the same
maximum as the number of complete families solved by an unconstrained decoder. -/
theorem exact_complete_family_count (T : Table Family View Observable Address)
    (panel : Finset Family) (fallback : Address) :
    ∃ (best : Finset Family) (decode : Observable → Address),
      best ⊆ panel ∧ T.Admissible best ∧
      (∀ other : Finset Family, other ⊆ panel → T.Admissible other → other.card ≤ best.card) ∧
      (T.successful panel decode).card = best.card ∧
      (∀ alternative : Observable → Address, (T.successful panel alternative).card ≤ best.card) := by
  classical
  obtain ⟨best, hb, max⟩ := Finset.exists_max_image (T.admissibleSelections panel) Finset.card
    ⟨∅,T.empty_is_candidate panel⟩
  have good := (T.mem_admissibleSelections panel best).mp hb
  let decode := T.chosenDecoder best fallback
  have upper (alt : Observable → Address) : (T.successful panel alt).card ≤ best.card :=
    max _ ((T.mem_admissibleSelections _ _).mpr ⟨T.successful_subset_panel panel alt, T.successful_is_admissible panel alt⟩)
  have lower : best.card ≤ (T.successful panel decode).card := Finset.card_le_card
    (T.solved_subset_successful good.1 (T.chosen_decoder_solves_admissible_families best fallback good.2))
  exact ⟨best,decode,good.1,good.2,fun other h1 h2 => max other ((T.mem_admissibleSelections _ _).mpr ⟨h1,h2⟩),
    le_antisymm (upper decode) lower,upper⟩

def sumWeight (w : Family → ℝ) (s : Finset Family) : ℝ := ∑ i ∈ s, w i

/-- Nonnegative family weights permit extending a chosen compatible set
without decreasing its attained weight. -/
theorem exact_nonnegative_weighted_family_optimum (T : Table Family View Observable Address)
    (panel : Finset Family) (fallback : Address) (w : Family → ℝ)
    (nonnegative : ∀ f ∈ panel, 0 ≤ w f) :
    ∃ (best : Finset Family) (decode : Observable → Address),
      best ⊆ panel ∧ T.Admissible best ∧
      (∀ other : Finset Family, other ⊆ panel → T.Admissible other → sumWeight w other ≤ sumWeight w best) ∧
      sumWeight w (T.successful panel decode) = sumWeight w best ∧
      (∀ alternative : Observable → Address, sumWeight w (T.successful panel alternative) ≤ sumWeight w best) := by
  classical
  obtain ⟨best, hb, max⟩ := Finset.exists_max_image (T.admissibleSelections panel) (sumWeight w)
    ⟨∅,T.empty_is_candidate panel⟩
  have good := (T.mem_admissibleSelections panel best).mp hb
  let decode := T.chosenDecoder best fallback
  have upper (alt : Observable → Address) : sumWeight w (T.successful panel alt) ≤ sumWeight w best :=
    max _ ((T.mem_admissibleSelections _ _).mpr ⟨T.successful_subset_panel panel alt,T.successful_is_admissible panel alt⟩)
  have lower : sumWeight w best ≤ sumWeight w (T.successful panel decode) := by
    unfold sumWeight
    apply Finset.sum_le_sum_of_subset_of_nonneg
    · exact T.solved_subset_successful good.1 (T.chosen_decoder_solves_admissible_families best fallback good.2)
    · exact fun f hf _ => nonnegative f (T.successful_subset_panel panel decode hf)
  exact ⟨best,decode,good.1,good.2,fun other h1 h2 => max other ((T.mem_admissibleSelections _ _).mpr ⟨h1,h2⟩),
    le_antisymm (upper decode) lower,upper⟩

/-- Decode independently within an observable class and stitch the results.
The class of every family is readable from any of its views. -/
theorem visible_class_stitching_iff (T : Table Family View Observable Address)
    {Class : Type*} [DecidableEq Class] (panel : Finset Family) (familyClass : Family → Class)
    (visibleClass : Observable → Class)
    (visible : ∀ f ∈ panel, ∀ i : View f, visibleClass (T.observe f i) = familyClass f) :
    (∃ decode, T.Solves panel decode) ↔
      ∀ c, ∃ decode, T.Solves (panel.filter fun f => familyClass f = c) decode := by
  constructor
  · rintro ⟨decode, all⟩ c
    exact ⟨decode, fun f hf => all f (Finset.mem_filter.mp hf).1⟩
  · intro localFits
    classical
    choose dec valid using localFits
    refine ⟨fun x => dec (visibleClass x) x, ?_⟩
    intro f hf i
    change dec (visibleClass (T.observe f i)) (T.observe f i) = T.required f i
    rw [visible f hf i]
    exact valid (familyClass f) f (Finset.mem_filter.mpr ⟨hf,rfl⟩) i

/-- A sufficient class guarantee can be checked by within-class feature
agreement alone when the class itself is visible. -/
theorem visible_class_coherence_guarantees_full_panel (T : Table Family View Observable Address)
    {Class : Type*} (panel : Finset Family) (fallback : Address) (familyClass : Family → Class)
    (visibleClass : Observable → Class)
    (visible : ∀ f ∈ panel, ∀ i : View f, visibleClass (T.observe f i) = familyClass f)
    (within : ∀ f ∈ panel, ∀ g ∈ panel, familyClass f = familyClass g → T.Compatible f g) :
    ∃ decode, T.Solves panel decode := by
  apply (T.simultaneously_solvable_iff panel fallback).mpr
  refine ⟨fun f hf => within f hf f hf rfl, ?_⟩
  intro f hf g hg _ i j same
  have cls := (visible f hf i).symm.trans ((congrArg visibleClass same).trans (visible g hg j))
  exact within f hf g hg cls i j same



/-- All local weighted optima can be attained by the same decoder when every
row has a visible class tag matching its family's fixed class. -/
theorem visible_classes_jointly_attain_local_weighted_optima
    (T : Table Family View Observable Address) {Class : Type*} [DecidableEq Class]
    (panel : Finset Family) (fallback : Address) (familyClass : Family → Class)
    (visibleClass : Observable → Class) (w : Family → ℝ)
    (visible : ∀ f ∈ panel, ∀ i : View f, visibleClass (T.observe f i) = familyClass f)
    (nonnegative : ∀ f ∈ panel, 0 ≤ w f) :
    ∃ decode : Observable → Address, ∀ (c : Class) (alternative : Observable → Address),
      sumWeight w (T.successful (panel.filter fun f => familyClass f = c) alternative) ≤
      sumWeight w (T.successful (panel.filter fun f => familyClass f = c) decode) := by
  classical
  let part : Class → Finset Family := fun c => panel.filter fun f => familyClass f = c
  have limits :
      ∀ c, ∃ dec : Observable → Address, ∀ alt : Observable → Address,
        sumWeight w (T.successful (part c) alt) ≤ sumWeight w (T.successful (part c) dec) := by
    intro c
    obtain ⟨_,dec,_,_,_,target,upper⟩ :=
      T.exact_nonnegative_weighted_family_optimum (part c) fallback w
        (fun f hf => nonnegative f (Finset.mem_filter.mp hf).1)
    exact ⟨dec,fun alt => target ▸ upper alt⟩
  choose dec maximal using limits
  let welded : Observable → Address := fun x => dec (visibleClass x) x
  refine ⟨welded, ?_⟩
  intro c alt
  have agree : T.successful (part c) welded = T.successful (part c) (dec c) := by
    ext f
    simp only [successful,part,Finset.mem_filter]
    constructor
    · rintro ⟨⟨hf,hc⟩,solved⟩
      refine ⟨⟨hf,hc⟩,?_⟩
      intro i
      have row := solved i
      change dec (visibleClass (T.observe f i)) (T.observe f i) = T.required f i at row
      rwa [visible f hf i,hc] at row
    · rintro ⟨⟨hf,hc⟩,solved⟩
      refine ⟨⟨hf,hc⟩,?_⟩
      intro i
      change dec (visibleClass (T.observe f i)) (T.observe f i) = T.required f i
      rw [visible f hf i,hc]
      exact solved i
  rw [agree]
  exact maximal c alt


def exposeFamily (T : Table Family View Observable Address) :
    Table Family View (Family × Observable) Address where
  observe f i := (f,T.observe f i)
  required := T.required

/-- If family identity itself is observable, internal consistency is the
only remaining condition for compiling a complete deterministic decoder. -/
theorem family_id_observable_guarantee (T : Table Family View Observable Address)
    (panel : Finset Family) (fallback : Address)
    (internal : ∀ f ∈ panel, T.InternallyConsistent f) :
    ∃ decode, (T.exposeFamily).Solves panel decode := by
  apply (T.exposeFamily).visible_class_coherence_guarantees_full_panel panel fallback id Prod.fst
  · intro f _ i
    rfl
  · intro f hf g _ same
    change f = g at same
    subst g
    intro i j eq
    exact internal f hf i j (congrArg Prod.snd eq)


theorem family_id_observable_exact (T : Table Family View Observable Address)
    (panel : Finset Family) (fallback : Address) :
    (∃ decode, (T.exposeFamily).Solves panel decode) ↔
      ∀ f ∈ panel, T.InternallyConsistent f := by
  constructor
  · rintro ⟨decode,solved⟩ f hf i j eq
    have same : (T.exposeFamily).observe f i = (T.exposeFamily).observe f j :=
      congrArg (fun x => (f,x)) eq
    exact (solved f hf i).symm.trans ((congrArg decode same).trans (solved f hf j))
  · exact T.family_id_observable_guarantee panel fallback

open Classical in
def allRows (panel : Finset Family) [∀ f, Fintype (View f)] : Finset (Sigma View) :=
  panel.sigma fun _ => Finset.univ

open Classical in
def correctRows (T : Table Family View Observable Address) (panel : Finset Family)
    [∀ f, Fintype (View f)] (decode : Observable → Address) : Finset (Sigma View) :=
  (allRows panel).filter fun row => decode (T.observe row.1 row.2) = T.required row.1 row.2

/-- Exactly perfect row accuracy on the identical complete row census
implies every family is solved. High but imperfect row accuracy does not. -/
theorem perfect_row_count_iff_full_family_solution (T : Table Family View Observable Address)
    (panel : Finset Family) [∀ f, Fintype (View f)] (decode : Observable → Address) :
    (T.correctRows panel decode).card = (allRows (View := View) panel).card ↔
      T.Solves panel decode := by
  classical
  constructor
  · intro same f hf i
    have subset : T.correctRows panel decode ⊆ allRows (View := View) panel :=
      Finset.filter_subset ..
    have sameSet := Finset.eq_of_subset_of_card_le subset same.ge
    have allMem : Sigma.mk f i ∈ allRows (View := View) panel :=
      Finset.mem_sigma.mpr ⟨hf,Finset.mem_univ _⟩
    have valid : Sigma.mk f i ∈ T.correctRows panel decode := by
      rw [sameSet]
      exact allMem
    exact (Finset.mem_filter.mp valid).2
  · intro solved
    congr 1
    apply Finset.Subset.antisymm (Finset.filter_subset ..)
    intro row h
    exact Finset.mem_filter.mpr ⟨h,solved row.1 (Finset.mem_sigma.mp h).1 row.2⟩


def failedFamilies (T : Table Family View Observable Address) (panel : Finset Family)
    (decode : Observable → Address) : Finset Family := by
  classical
  exact panel.filter (fun f => ¬ T.FamilyCorrect decode f)

def wrongRows (T : Table Family View Observable Address) (panel : Finset Family)
    [∀ f, Fintype (View f)] (decode : Observable → Address) : Finset (Sigma View) := by
  classical
  exact (allRows panel).filter fun row => decode (T.observe row.1 row.2) ≠ T.required row.1 row.2

/-- Charge each failed family to one distinct missed row of that family.
With a fixed k rows per family, the failed-family rate is at most k times
the row error rate. -/
theorem failed_family_count_le_wrong_row_count (T : Table Family View Observable Address)
    (panel : Finset Family) [∀ f, Fintype (View f)] (decode : Observable → Address) :
    (T.failedFamilies panel decode).card ≤ (T.wrongRows panel decode).card := by
  classical
  let failed := T.failedFamilies panel decode
  let wrong := T.wrongRows panel decode
  have missed (f : failed) : ∃ i : View f.val, decode (T.observe f.val i) ≠ T.required f.val i :=
    not_forall.mp ((Finset.mem_filter.mp f.property).2)
  let pick (f : failed) : wrong := by
    let i := Classical.choose (missed f)
    refine ⟨Sigma.mk f.val i, ?_⟩
    apply Finset.mem_filter.mpr
    exact ⟨Finset.mem_sigma.mpr ⟨(Finset.mem_filter.mp f.property).1,Finset.mem_univ _⟩,
      Classical.choose_spec (missed f)⟩
  have injective : Function.Injective pick := by
    intro first second equal
    apply Subtype.ext
    exact congrArg (fun s : wrong => s.val.1) equal
  exact Finset.card_le_card_of_injective injective


theorem equal_width_row_census (panel : Finset Family) [∀ f, Fintype (View f)] (k : ℕ)
    (same : ∀ f ∈ panel, Fintype.card (View f) = k) :
    (allRows (View := View) panel).card = panel.card * k := by
  classical
  rw [allRows,Finset.card_sigma]
  simp only [Finset.card_univ]
  exact Finset.sum_const_nat same

/-- The normalized missed-family rate is at most the common width times the
missed-row rate on the same complete panel. -/
theorem fixed_width_failure_rate_bound (T : Table Family View Observable Address)
    (panel : Finset Family) [∀ f, Fintype (View f)] (decode : Observable → Address)
    (k : ℕ) (positive : 0 < k) (families : 0 < panel.card)
    (same : ∀ f ∈ panel, Fintype.card (View f) = k) :
    ((T.failedFamilies panel decode).card : ℝ) / panel.card ≤
      (k : ℝ) * ((T.wrongRows panel decode).card : ℝ) / (allRows (View := View) panel).card := by
  have hF : (0 : ℝ) < panel.card := by exact_mod_cast families
  have hk : (0 : ℝ) < k := by exact_mod_cast positive
  have total : ((allRows (View := View) panel).card : ℝ) = (panel.card : ℝ) * k := by
    rw [equal_width_row_census panel k same,Nat.cast_mul]
  have cond : ((T.failedFamilies panel decode).card : ℝ) ≤ (T.wrongRows panel decode).card := by
    exact_mod_cast T.failed_family_count_le_wrong_row_count panel decode
  have normal : (k : ℝ) * ((T.wrongRows panel decode).card : ℝ) / ((panel.card : ℝ) * k) =
      ((T.wrongRows panel decode).card : ℝ) / panel.card := by
    field_simp
  rw [total,normal]
  exact div_le_div_of_nonneg_right cond hF.le

end Table


namespace Examples

def rareContradiction (Fam : Type*) (rows : ℕ) :
    Table Fam (fun _ => Fin (rows+1)) Unit Bool where
  observe _ _ := ()
  required _ i := decide (i ≠ 0)

/-- One contradictory view per family is enough to rule out every whole
family when its address requirement shares the same observable input. -/
theorem rare_contradiction_rules_out_every_family {Fam : Type*} (rows : ℕ)
    (positive : 0 < rows) (decode : Unit → Bool) (f : Fam) :
    ¬ (rareContradiction Fam rows).FamilyCorrect decode f := by
  intro all
  have lastNonzero : Fin.last rows ≠ (0 : Fin (rows+1)) := by
    intro bad
    have value := congrArg Fin.val bad
    exact (Nat.ne_of_gt positive) value
  have zero : decode () = false := by
    simpa [rareContradiction] using all (0 : Fin (rows+1))
  have one : decode () = true := by
    simpa [rareContradiction,lastNonzero] using all (Fin.last rows)
  rw [zero] at one
  cases one

theorem rare_contradiction_zero_complete_count {Fam : Type*} (panel : Finset Fam)
    (rows : ℕ) (positive : 0 < rows) (decode : Unit → Bool) :
    ((rareContradiction Fam rows).successful panel decode).card = 0 := by
  classical
  have h : (rareContradiction Fam rows).successful panel decode = ∅ := by
    ext f
    simp [Table.successful,rare_contradiction_rules_out_every_family rows positive decode f]
  simp [h]

theorem rare_contradiction_high_row_count {Fam : Type*} (rows : ℕ) (f : Fam) :
    (Finset.univ.filter (fun i : Fin (rows+1) =>
      (fun _ : Unit => true) ((rareContradiction Fam rows).observe f i)
        = (rareContradiction Fam rows).required f i)).card = rows := by
  have h : (Finset.univ.filter (fun i : Fin (rows+1) =>
      (fun _ : Unit => true) ((rareContradiction Fam rows).observe f i)
        = (rareContradiction Fam rows).required f i)) = Finset.univ.erase 0 := by
    ext i
    simp [rareContradiction]
  rw [h,Finset.card_erase_of_mem (Finset.mem_univ _)]
  simp

def sharedConflict (families rows : ℕ) :
    Table (Fin (families+1)) (fun _ => Fin (rows+1)) Bool (Fin (families+1)) where
  observe _ i := decide (i ≠ 0)
  required f i := if i = 0 then f else 0

/-- Every family is internally consistent in the shared-address example. -/
theorem shared_example_all_internally_consistent (families rows : ℕ) (f : Fin (families+1)) :
    (sharedConflict families rows).InternallyConsistent f := by
  intro i j agree
  by_cases hi : i = 0 <;> by_cases hj : j = 0 <;> simp_all [sharedConflict]

theorem shared_example_distinct_families_conflict (families rows : ℕ)
    (f g : Fin (families+1)) (distinct : f ≠ g) :
    ¬ (sharedConflict families rows).Compatible f g := by
  intro together
  exact distinct (by simpa [sharedConflict] using together (0 : Fin (rows+1)) 0 rfl)

theorem shared_example_at_most_one_complete (families rows : ℕ)
    (decode : Bool → Fin (families+1)) :
    ((sharedConflict families rows).successful Finset.univ decode).card ≤ 1 := by
  classical
  have contained : (sharedConflict families rows).successful Finset.univ decode ⊆ {decode false} := by
    intro f h
    have solved := (Finset.mem_filter.mp h).2
    have linked : decode false = f := by simpa [sharedConflict] using solved (0 : Fin (rows+1))
    exact Finset.mem_singleton.mpr linked.symm
  simpa using Finset.card_le_card contained

theorem shared_example_one_complete_attained (families rows : ℕ) :
    ((sharedConflict families rows).successful Finset.univ (fun _ => 0)).card = 1 := by
  classical
  apply le_antisymm (shared_example_at_most_one_complete families rows _)
  have member : (0 : Fin (families+1)) ∈ (sharedConflict families rows).successful Finset.univ (fun _ => 0) := by
    refine Finset.mem_filter.mpr ⟨Finset.mem_univ _, ?_⟩
    intro i
    simp [sharedConflict]
  exact Finset.card_pos.mpr ⟨0,member⟩

open Classical in
def sharedRowHits (families rows : ℕ) (f : Fin (families+1)) : ℕ :=
  (Finset.univ.filter fun i : Fin (rows+1) =>
    (0 : Fin (families+1)) = (sharedConflict families rows).required f i).card

theorem shared_row_count_per_family (families rows : ℕ) (f : Fin (families+1)) :
    sharedRowHits families rows f = rows + (if f = 0 then 1 else 0) := by
  classical
  unfold sharedRowHits
  by_cases hf : f=0
  · subst f
    simp [sharedConflict, Finset.filter_true_of_mem]
  · rw [if_neg hf,add_zero]
    have shape : (Finset.univ.filter fun i : Fin (rows+1) =>
        (0 : Fin (families+1)) = (sharedConflict families rows).required f i) =
          Finset.univ.erase 0 := by
      ext i
      by_cases hi : i=0 <;> simp [sharedConflict,hi,Ne.symm hf]
    rw [shape,Finset.card_erase_of_mem (Finset.mem_univ _)]
    simp

/-- A single decoder can correctly answer all the ordinary views and one
shared special view, even though one is the entire complete-family optimum. -/
theorem shared_example_total_correct_rows (families rows : ℕ) :
    (∑ f : Fin (families+1), sharedRowHits families rows f) = (families+1)*rows+1 := by
  simp only [shared_row_count_per_family, Finset.sum_add_distrib]
  simp


/-- An exact rational witness with 100 internally consistent families. -/
theorem shared_example_explicit_accuracy_gap :
    ((∑ f : Fin (99+1), sharedRowHits 99 999 f : ℕ) : ℚ) / 100000 = 99901/100000 ∧
      ((((sharedConflict 99 999).successful Finset.univ (fun _ => 0)).card : ℕ) : ℚ) / 100 = 1/100 := by
  rw [shared_example_total_correct_rows, shared_example_one_complete_attained]
  norm_num

def negativeWeightFixture : Table Bool (fun _ => Unit) Unit Bool where
  observe _ _ := ()
  required _ _ := true

def signedWeight (f : Bool) : ℝ := if f then 1 else -2

/-- A decoder that solves the positive-weight family also solves the
negative-weight twin. Thus signed weights require a different objective. -/
theorem negative_family_weights_can_break_equality :
    negativeWeightFixture.Admissible {true} ∧
    Table.sumWeight signedWeight {true} = 1 ∧
    ∀ decode : Unit → Bool,
      Table.sumWeight signedWeight (negativeWeightFixture.successful Finset.univ decode) ≤ 0 := by
  classical
  refine ⟨?_, ?_, ?_⟩
  · constructor
    · intro f hf i j _
      rfl
    · intro f hf g hg different
      obtain rfl := Finset.mem_singleton.mp hf
      obtain rfl := Finset.mem_singleton.mp hg
      exact False.elim (different rfl)
  · norm_num [Table.sumWeight,signedWeight]
  · intro decode
    cases h : decode ()
    · have none : negativeWeightFixture.successful Finset.univ decode = ∅ := by
        ext f
        simp [Table.successful,Table.FamilyCorrect,negativeWeightFixture,h]
      rw [none]
      simp [Table.sumWeight]
    · have every : negativeWeightFixture.successful Finset.univ decode = Finset.univ := by
        ext f
        simp [Table.successful,Table.FamilyCorrect,negativeWeightFixture,h]
      have enum : (Finset.univ : Finset Bool) = {true,false} := by decide
      rw [every,enum]
      norm_num [Table.sumWeight,signedWeight]

end Examples

end

end KAM.CompleteAddressObservability
