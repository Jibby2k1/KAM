import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity

open List Real
noncomputable section
namespace Crossing

variable {K B : Type*}
variable {s : K → List B} {x : List B} {j k n : ℕ} {h g w : List K} {t u : K}

/-- The completed tokens emit j visible bytes. The next token starts with the rest
    of x and extends strictly past x. The cut may equal x.length. -/
def Feasible (s : K → List B) (x : List B) (j : ℕ) (h : List K) (t : K) :=
  j ≤ x.length ∧ h.flatMap s = x.take j ∧
    x.drop j <+: s t ∧ x.length - j < (s t).length

def Covers (s : K → List B) (n : ℕ) (h : List K) (t : K) :=
  (h.flatMap s).length ≤ n ∧ n < ((h ++ [t]).flatMap s).length

theorem emit_prefix (s : K → List B) (hw : h <+: w) : h.flatMap s <+: w.flatMap s := by
  obtain ⟨tail,rfl⟩ := hw
  rw [flatMap_append]
  exact prefix_append _ _

theorem cut_eq (hf : Feasible s x j h t) : (h.flatMap s).length = j := by
  rw [hf.2.1, length_take, min_eq_left hf.1]

theorem covers (hf : Feasible s x j h t) : Covers s x.length h t := by
  have he := cut_eq hf
  have ha := hf.1
  have hb := hf.2.2.2
  unfold Covers
  simp only [flatMap_append, flatMap_cons, flatMap_nil, append_nil, length_append, he]
  omega

theorem visible (hf : Feasible s x j h t) : x <+: (h ++ [t]).flatMap s := by
  obtain ⟨tail,he⟩ := hf.2.2.1
  simp only [flatMap_append, flatMap_cons, flatMap_nil, append_nil, hf.2.1]
  refine ⟨tail, ?_⟩
  rw [← he, ← append_assoc, take_append_drop]

theorem recover (hp : x <+: w.flatMap s) (hw : h ++ [t] <+: w)
    (hc : Covers s x.length h t) :
    Feasible s x (h.flatMap s).length h t := by
  have hz : x <+: (h ++ [t]).flatMap s := by
    rcases prefix_or_prefix_of_prefix hp (emit_prefix s hw) with h1|h2
    · exact h1
    · exact (not_lt_of_ge h2.length_le hc.2).elim
  have hu := hc.2
  simp only [flatMap_append, flatMap_cons, flatMap_nil, append_nil, length_append] at hz hu
  obtain ⟨tail, he⟩ := hz
  have hlen := hc.1
  have htake : h.flatMap s = take (h.flatMap s).length x := by
    have ht := congrArg (take (h.flatMap s).length) he
    rw [take_append_of_le_length (le_refl _), take_of_length_le (le_refl _),
        take_append_of_le_length hlen] at ht
    exact ht.symm
  refine ⟨hlen, htake, ⟨tail, ?_⟩, by omega⟩
  apply append_cancel_left (as := h.flatMap s)
  have hfull : h.flatMap s ++ drop (h.flatMap s).length x = x :=
    (congrArg (fun a => a ++ drop (h.flatMap s).length x) htake).trans (take_append_drop _ _)
  rw [← he, ← append_assoc, hfull]

/-- The first token path to cross n exists whenever the emitted bytes extend past n. -/
theorem reaches (s : K → List B) (w : List K) (n : ℕ) (hn : n < (w.flatMap s).length) :
    ∃ h t, h ++ [t] <+: w ∧ Covers s n h t := by
  induction w generalizing n with
  | nil => simp at hn
  | cons a rest ih =>
    by_cases ha : n < (s a).length
    · refine ⟨[],a,⟨rest,rfl⟩, ?_⟩
      simpa [Covers] using ha
    · rw [flatMap_cons, length_append] at hn
      obtain ⟨g,u,⟨tail,hg⟩,hu,hv⟩ := ih (n-(s a).length) (by omega)
      refine ⟨a::g,u,⟨tail, ?_⟩, ?_⟩
      · rw [← hg]
        rfl
      · simp only [Covers, cons_append, flatMap_cons, length_append]
        omega

theorem before (hp : Covers s n h t) (hq : Covers s n g u)
    (hw : h ++ [t] <+: w) (gw : g ++ [u] <+: w) : g.length ≤ h.length := by
  have hg := (prefix_append g [u]).trans gw
  rcases prefix_or_prefix_of_prefix hw hg with he|he
  · exact (not_lt_of_ge ((emit_prefix s he).length_le.trans hq.1) hp.2).elim
  · by_contra! hh
    have heq := he.eq_of_length_le (by simp; omega)
    have hc : (g.flatMap s).length ≤ n := hq.1
    rw [heq] at hc
    exact (not_lt_of_ge hc hp.2).elim

theorem single (hp : Feasible s x j h t) (hq : Feasible s x k g u)
    (hw : h ++ [t] <+: w) (gw : g ++ [u] <+: w) :
    j = k ∧ h = g ∧ t = u := by
  have he := le_antisymm (before (covers hq) (covers hp) gw hw)
    (before (covers hp) (covers hq) hw gw)
  have hu : h ++ [t] = g ++ [u] := by
    rcases prefix_or_prefix_of_prefix hw gw with h1|h2
    · exact h1.eq_of_length (by simp [he])
    · exact (h2.eq_of_length (by simp [he])).symm
  obtain ⟨hg,ht⟩ := append_inj hu he
  refine ⟨?_,hg,by simpa using ht⟩
  rw [← cut_eq hp, ← cut_eq hq, hg]

def Cylinder (p : List K) : Set (ℕ → K) := {ω | ∀ i, ∀ hi : i < p.length, p[i] = ω i}
def block (ω : ℕ → K) (n : ℕ) := List.ofFn fun i : Fin n => ω i.val

theorem finite_witness {ω : ℕ → K} (hp : ω ∈ Cylinder h) (hm : h.length ≤ n) :
    h <+: block ω n := by
  apply prefix_iff_getElem.mpr
  refine ⟨by simpa [block] using hm, ?_⟩
  intro i hi
  simpa only [block, List.getElem_ofFn] using hp i hi

theorem stream_witness {ω : ℕ → K} (hp : h <+: block ω n) : ω ∈ Cylinder h := by
  obtain ⟨_,he⟩ := prefix_iff_getElem.mp hp
  intro i hi
  simpa only [block, List.getElem_ofFn] using he i hi

theorem unique_crossing (hp : Feasible s x j h t) (hq : Feasible s x k g u)
    {ω : ℕ → K} (hw : ω ∈ Cylinder (h ++ [t])) (gw : ω ∈ Cylinder (g ++ [u])) :
    j = k ∧ h = g ∧ t = u := by
  exact single hp hq
    (finite_witness hw (le_max_left _ (g++[u]).length))
    (finite_witness gw (le_max_right _ _))

theorem disjoint_cylinders (hp : Feasible s x j h t) (hq : Feasible s x k g u)
    (hne : (j,h,t) ≠ (k,g,u)) :
    Disjoint (Cylinder (h++[t])) (Cylinder (g++[u])) := by
  apply Set.disjoint_left.mpr
  intro ω hw gw
  obtain ⟨rfl,rfl,rfl⟩ := unique_crossing hp hq hw gw
  exact hne rfl

theorem byte_length (hs : ∀ i, 0 < (s i).length) (w : List K) :
    w.length ≤ (w.flatMap s).length := by
  induction w with
  | nil => simp
  | cons a w ih =>
    rw [length_cons, flatMap_cons, length_append]
    have h := hs a
    omega

/-- With nonempty spellings, n+1 tokens suffice to resolve zero-based byte n. -/
def Compatible (s : K → List B) (x : List B) (ω : ℕ → K) :=
  x <+: (block ω (x.length+1)).flatMap s

theorem partition (hs : ∀ i, 0 < (s i).length) (x : List B) (ω : ℕ → K) :
    Compatible s x ω ↔ ∃ j h t, Feasible s x j h t ∧ ω ∈ Cylinder (h++[t]) := by
  constructor
  · intro hx
    have hm := byte_length hs (block ω (x.length+1))
    simp only [block, length_ofFn] at hm
    obtain ⟨hist,tok,hw,hc⟩ := reaches s (block ω (x.length+1)) x.length hm
    exact ⟨_,hist,tok,recover hx hw hc, stream_witness hw⟩
  · rintro ⟨j,h,t,hf,hw⟩
    have hm : h.length ≤ x.length := (byte_length hs h).trans (covers hf).1
    have hl : (h++[t]).length ≤ x.length+1 := by simp [hm]
    exact (visible hf).trans (emit_prefix s (finite_witness hw hl))

theorem next_byte (hf : Feasible s x j h t) (hw : h ++ [t] <+: w) :
    ∃ hn : x.length < (w.flatMap s).length,
      (w.flatMap s)[x.length]'hn = (s t)[x.length-j]'hf.2.2.2 := by
  have hp := emit_prefix s hw
  have hr := (covers hf).2
  simp only [flatMap_append, flatMap_cons, flatMap_nil, append_nil] at hp hr
  refine ⟨hr.trans_le hp.length_le, ?_⟩
  have he := hp.getElem hr
  rw [List.getElem_append_right (covers hf).1] at he
  simpa only [cut_eq hf] using he.symm

section Mass

variable {I : Type*} {T : Finset I} {p : I → ℝ}

def mass (T : Finset I) (p : I → ℝ) := ∑ i ∈ T, p i
def vote [DecidableEq B] (T : Finset I) (p : I → ℝ) (f : I → B) (b : B) :=
  ∑ i ∈ T with f i = b, p i
def predict [DecidableEq B] (T : Finset I) (p : I → ℝ) (f : I → B) (b : B) :=
  vote T p f b / mass T p

theorem nonneg (T : Finset I) (hp : ∀ i, 0 ≤ p i) : 0 ≤ mass T p :=
  Finset.sum_nonneg fun i _ => hp i

variable [DecidableEq B]

theorem vote_range (T : Finset I) (hp : ∀ i, 0 ≤ p i) (f : I → B) (b : B) :
    0 ≤ vote T p f b ∧ vote T p f b ≤ mass T p :=
  ⟨Finset.sum_nonneg (fun i _ => hp i),
    Finset.sum_le_sum_of_subset_of_nonneg (Finset.filter_subset _ _) (fun i _ _ => hp i)⟩

theorem probability (T : Finset I) (hp : ∀ i, 0 ≤ p i) (f : I → B) (b : B) :
    predict T p f b ∈ Set.Icc (0:ℝ) 1 := by
  obtain ⟨ha,hb⟩ := vote_range T hp f b
  rcases (nonneg T hp).eq_or_lt with hz|hz
  · simp [predict, ← hz]
  exact ⟨div_nonneg ha hz.le, (div_le_iff₀ hz).mpr (by simpa using hb)⟩

theorem normalized [Fintype B] (hm : 0 < mass T p) (f : I → B) :
    ∑ b, predict T p f b = 1 := by
  simp only [predict, vote, div_eq_mul_inv, ← Finset.sum_mul, Finset.sum_fiberwise]
  exact mul_inv_cancel₀ hm.ne'

theorem mass_times (T : Finset I) (hp : ∀ i, 0 ≤ p i) (f : I → B) (b : B) :
    mass T p * predict T p f b = vote T p f b := by
  rcases (nonneg T hp).eq_or_lt with hz|hz
  · obtain ⟨ha,hb⟩ := vote_range T hp f b
    rw [← hz, zero_mul]
    exact le_antisymm ha (hb.trans hz.ge)
  exact mul_div_cancel₀ _ hz.ne'

variable [DecidableEq I] {A R : Finset I}

def fraction (A R : Finset I) (p : I → ℝ) := mass A p / mass (A ∪ R) p

omit [DecidableEq B] in
theorem fraction_range (hd : Disjoint A R) (hp : ∀ i, 0 ≤ p i) (ha : 0 < mass A p) :
    fraction A R p ∈ Set.Ioc (0:ℝ) 1 := by
  have hm : mass (A ∪ R) p = mass A p + mass R p := Finset.sum_union hd
  have hu := nonneg R hp
  have ht : 0 < mass (A ∪ R) p := by linarith
  exact ⟨div_pos ha ht,(div_le_iff₀ ht).mpr (by linarith)⟩

/-- The remainder may be empty or have zero mass. -/
theorem mixture (hd : Disjoint A R) (hp : ∀ i, 0 ≤ p i) (ha : 0 < mass A p)
    (f : I → B) (b : B) :
    predict (A ∪ R) p f b =
      fraction A R p * predict A p f b + (1-fraction A R p)*predict R p f b := by
  have hm : mass (A ∪ R) p = mass A p + mass R p := Finset.sum_union hd
  have hv : vote (A ∪ R) p f b = vote A p f b + vote R p f b := by
    simp only [vote, Finset.sum_filter, Finset.sum_union hd]
  have ht : 0 < mass (A ∪ R) p := by linarith [nonneg R hp]
  apply mul_left_cancel₀ ht.ne'
  rw [mass_times _ hp, hv, mul_add, ← mul_assoc, ← mul_assoc,
      fraction, mul_div_cancel₀ _ ht.ne', mass_times _ hp, mul_sub, mul_one,
      mul_div_cancel₀ _ ht.ne', hm, add_sub_cancel_left, mass_times _ hp]

end Mass

section Error

variable {ρ P Q R : ℝ}

/-- P is the full probability, Q is the normalized retained prediction and R the remainder. -/
theorem coordinate (hρ : ρ ≤ 1) (hq : Q ∈ Set.Icc (0:ℝ) 1)
    (hr : R ∈ Set.Icc (0:ℝ) 1) (he : P = ρ*Q + (1-ρ)*R) : |P-Q| ≤ 1-ρ := by
  have hm : |R-Q| ≤ 1 := abs_le.mpr ⟨by linarith [hr.1,hq.2], by linarith [hr.2,hq.1]⟩
  rw [show P-Q=(1-ρ)*(R-Q) by rw [he]; ring, abs_mul, abs_of_nonneg (sub_nonneg.mpr hρ)]
  exact mul_le_of_le_one_right (sub_nonneg.mpr hρ) hm

theorem log_bound (hρ : ρ ∈ Set.Ioc (0:ℝ) 1) (hq : 0 < Q) (hr : 0 ≤ R)
    (he : P = ρ*Q + (1-ρ)*R) : -log P - (-log Q) ≤ -log ρ := by
  have hm : ρ*Q ≤ P := by
    rw [he]
    exact le_add_of_nonneg_right (mul_nonneg (sub_nonneg.mpr hρ.2) hr)
  have hl := log_le_log (mul_pos hρ.1 hq) hm
  rw [log_mul hρ.1.ne' hq.ne'] at hl
  linarith

theorem sharp (hρ : 0 < ρ) (hq : 0 < Q) : -log (ρ*Q) - (-log Q) = -log ρ := by
  rw [log_mul hρ.ne' hq.ne']
  ring

/-- The reverse loss difference is unbounded, even with fixed positive retained mass. -/
theorem unbounded (hρ : ρ ∈ Set.Ioo (0:ℝ) 1) (M : ℝ) (hM : 0 ≤ M) :
    ∃ q ∈ Set.Ioo (0:ℝ) 1, ∃ p ∈ Set.Ioo (0:ℝ) 1,
      p = ρ*q + (1-ρ)*1 ∧ M < -log q - (-log p) := by
  let q := (1-ρ)*exp (-M)
  let p := ρ*q + (1-ρ)*1
  have hd := sub_pos.mpr hρ.2
  have hq : 0 < q := mul_pos hd (exp_pos _)
  have hu : q < 1 := (mul_le_of_le_one_right hd.le
    (exp_le_one_iff.mpr (neg_nonpos.mpr hM))).trans_lt (sub_lt_self _ hρ.1)
  have hp : 1-ρ < p := by
    unfold p
    linarith [mul_pos hρ.1 hq]
  refine ⟨q,⟨hq,hu⟩,p,⟨hd.trans hp,?_⟩,rfl,?_⟩
  · unfold p
    linarith [mul_lt_mul_of_pos_left hu hρ.1]
  · unfold q
    rw [log_mul hd.ne' (exp_pos _).ne', log_exp]
    linarith [log_lt_log hd hp]

end Error

theorem restriction {I : Type*} [DecidableEq I] [DecidableEq B]
    {A R : Finset I} {p : I → ℝ} (hd : Disjoint A R) (hp : ∀ i, 0 ≤ p i)
    (ha : 0 < mass A p) (f : I → B) (b : B) :
    |predict (A ∪ R) p f b - predict A p f b| ≤ 1-fraction A R p ∧
    (0 < predict A p f b →
      -log (predict (A ∪ R) p f b) - (-log (predict A p f b)) ≤ -log (fraction A R p)) := by
  have hρ := fraction_range hd hp ha
  have hq := probability A hp f b
  have hr := probability R hp f b
  have he := mixture hd hp ha f b
  exact ⟨coordinate hρ.2 hq hr he, fun h => log_bound hρ h hr.1 he⟩

/-- The new retained fraction after the actual byte b is its old fraction times Q(b)/P(b). -/
theorem posterior_fraction {I : Type*} [DecidableEq I] [DecidableEq B]
    {A R : Finset I} {p : I → ℝ} (hd : Disjoint A R) (hp : ∀ i, 0 ≤ p i)
    (ha : 0 < mass A p) (f : I → B) (b : B) (hq : 0 < predict A p f b) :
    -log (predict A p f b) - (-log (predict (A ∪ R) p f b)) =
      log (fraction A R p) - log (vote A p f b / vote (A ∪ R) p f b) := by
  have hm : mass (A ∪ R) p = mass A p + mass R p := Finset.sum_union hd
  have ht : 0 < mass (A ∪ R) p := by linarith [nonneg R hp]
  have hρ := fraction_range hd hp ha
  have hu : 0 < predict (A ∪ R) p f b := by
    rw [mixture hd hp ha]
    exact add_pos_of_pos_of_nonneg (mul_pos hρ.1 hq)
      (mul_nonneg (sub_nonneg.mpr hρ.2) (probability R hp f b).1)
  rw [← mass_times A hp, ← mass_times (A ∪ R) hp, fraction,
      log_div ha.ne' ht.ne', log_div (mul_pos ha hq).ne' (mul_pos ht hu).ne',
      log_mul ha.ne' hq.ne', log_mul ht.ne' hu.ne']
  ring

end Crossing

#print axioms Crossing.emit_prefix
#print axioms Crossing.cut_eq
#print axioms Crossing.covers
#print axioms Crossing.visible
#print axioms Crossing.recover
#print axioms Crossing.reaches
#print axioms Crossing.before
#print axioms Crossing.single
#print axioms Crossing.finite_witness
#print axioms Crossing.stream_witness
#print axioms Crossing.unique_crossing
#print axioms Crossing.disjoint_cylinders
#print axioms Crossing.byte_length
#print axioms Crossing.partition
#print axioms Crossing.next_byte
#print axioms Crossing.nonneg
#print axioms Crossing.vote_range
#print axioms Crossing.probability
#print axioms Crossing.normalized
#print axioms Crossing.mass_times
#print axioms Crossing.fraction_range
#print axioms Crossing.mixture
#print axioms Crossing.coordinate
#print axioms Crossing.log_bound
#print axioms Crossing.sharp
#print axioms Crossing.unbounded
#print axioms Crossing.restriction
#print axioms Crossing.posterior_fraction
