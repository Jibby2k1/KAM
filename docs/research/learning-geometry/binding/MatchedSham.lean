import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
A matched cue/value probe. Scores in each view are log odds of V against W.
The long reader selects V,W,W,V,V,W in the given order. Its selector and
the invariance of the short reader are hypotheses of this model.
-/
namespace MatchedSham
noncomputable section

structure Six (α : Type) where
  orig : α
  val : α
  cue : α
  both : α
  sham : α
  shamVal : α

def D (z : Six ℝ) := (z.orig - z.val - z.cue + z.both) / 4
def H (z : Six ℝ) := (z.orig - z.val - z.sham + z.shamVal) / 4
def net (z : Six ℝ) := D z - H z

/-- Independent cue, dummy cue and value effects on the log-odds scale. -/
def additive (b v c s : ℝ) : Six ℝ :=
  ⟨b, b+v, b+c, b+c+v, b+s, b+s+v⟩

theorem additive_null (b v c s : ℝ) :
    D (additive b v c s) = 0 ∧ H (additive b v c s) = 0 := by
  constructor <;> simp only [D,H,additive] <;> ring

/-- Both nulls are needed. These contrasts exactly describe departure
    from the four-parameter additive family on the six observed cells. -/
theorem additive_iff (z : Six ℝ) :
    (∃ b v c s, z = additive b v c s) ↔ D z = 0 ∧ H z = 0 := by
  constructor
  · rintro ⟨b,v,c,s,rfl⟩
    exact additive_null b v c s
  · rintro ⟨d,h⟩
    rcases z with ⟨u,v,c,w,s,y⟩
    simp only [D,H] at d h
    refine ⟨u,v-u,c-u,s-u,?_⟩
    unfold additive
    congr 1 <;> linarith

theorem shared_cells_cancel (z : Six ℝ) :
    net z = (z.both - z.cue + z.sham - z.shamVal) / 4 := by
  unfold net D H
  ring

theorem equal_interaction_cancels (u v c s k : ℝ) :
    let z : Six ℝ := ⟨u,u+v,u+c,u+c+v+4*k,u+s,u+s+v+4*k⟩
    D z = k ∧ H z = k ∧ net z = 0 := by
  simp only [net,D,H]
  exact ⟨by ring,by ring,by ring⟩

/-- Positive mean signed log odds force only one favorable orientation. -/
theorem one_correct (z : Six ℝ) (hd : 0 < D z) :
    0 < z.orig ∨ z.val < 0 ∨ z.cue < 0 ∨ 0 < z.both := by
  by_contra! hn
  unfold D at hd
  linarith [hn.1,hn.2.1,hn.2.2.1,hn.2.2.2]

theorem one_is_sharp :
    let z : Six ℝ := ⟨4,1,1,-1,4,1⟩
    0 < D z ∧ H z = 0 ∧ 0 < net z ∧
    0 < z.orig ∧ 0 < z.val ∧ 0 < z.cue ∧ z.both < 0 := by
  norm_num [net,D,H]

/-- A selected-token log-odds lift has the opposite sign in V-versus-W
    coordinates whenever the selected token is W. -/
def shifted (z g : Six ℝ) : Six ℝ :=
  ⟨z.orig+g.orig,z.val-g.val,z.cue-g.cue,z.both+g.both,
   z.sham+g.sham,z.shamVal-g.shamVal⟩

theorem contrasts (z g : Six ℝ) :
    D (shifted z g) - D z = (g.orig+g.val+g.cue+g.both)/4 ∧
    H (shifted z g) - H z = (g.orig+g.val-g.sham-g.shamVal)/4 ∧
    net (shifted z g) - net z = (g.cue+g.both+g.sham+g.shamVal)/4 := by
  simp only [net,D,H,shifted]
  exact ⟨by ring,by ring,by ring⟩

theorem unchanged_sham_iff (z g : Six ℝ) :
    H (shifted z g) = H z ↔ g.orig+g.val = g.sham+g.shamVal := by
  constructor <;> intro h <;> linarith [(contrasts z g).2.1]

theorem sham_bound (z g : Six ℝ) :
    |H (shifted z g) - H z| ≤ (|g.orig-g.sham| + |g.val-g.shamVal|)/4 := by
  rw [(contrasts z g).2.1,
    show g.orig+g.val-g.sham-g.shamVal = (g.orig-g.sham)+(g.val-g.shamVal) by ring,
    abs_div,abs_of_pos (by norm_num : (0:ℝ)<4)]
  exact div_le_div_of_nonneg_right (abs_add_le _ _) (by norm_num)

/-- Bare masses in selected-token and foil order. Nonnegativity suffices,
    even if either token has zero bare mass. -/
structure Bare where
  sel : ℝ
  foil : ℝ
  hs : 0 ≤ sel
  hf : 0 ≤ foil

def mix (a p c : ℝ) := (1-a)*p + a*c
def odds (a c f : ℝ) (b : Bare) := mix a b.sel c / mix a b.foil f
def short (a c f : ℝ) (b : Bare) := Real.log (odds a c f b)
def long (a c f : ℝ) (b : Bare) := Real.log (odds a ((c+1)/2) (f/2) b)

variable {a c f : ℝ}

/-- Converting selected/foil odds back to V/W log probabilities when
    W was selected amounts to negating the log odds. -/
theorem w_selected {v w : ℝ} (hv : 0 < v) (hw : 0 < w) :
    Real.log v - Real.log w = -Real.log (w/v) := by
  rw [Real.log_div hw.ne' hv.ne']
  ring

theorem ordered_masses (ha : 0 < a) (hu : a < 1)
    (hc : 0 < c) (hl : c < 1) (hf : 0 < f) (b : Bare) :
    0 < mix a b.sel c ∧ mix a b.sel c < mix a b.sel ((c+1)/2) ∧
    0 < mix a b.foil (f/2) ∧ mix a b.foil (f/2) < mix a b.foil f := by
  have h1 := mul_nonneg (sub_nonneg.mpr hu.le) b.hs
  have h2 := mul_nonneg (sub_nonneg.mpr hu.le) b.hf
  unfold mix
  have h3 := mul_pos ha hc
  have h4 := mul_pos ha hf
  have h5 := mul_pos ha (sub_pos.mpr hl)
  exact ⟨by linarith,by linarith,by linarith,by linarith⟩

/-- At fixed decoder state and memory share, replacing C by (C+L)/2
    with L=(1,0) strictly raises both the odds and log odds. -/
theorem aligned_reader (ha : 0 < a) (hu : a < 1)
    (hc : 0 < c) (hl : c < 1) (hf : 0 < f) (b : Bare) :
    odds a c f b < odds a ((c+1)/2) (f/2) b ∧ short a c f b < long a c f b := by
  obtain ⟨s,ds,w,dw⟩ := ordered_masses ha hu hc hl hf b
  have hw := w.trans dw
  have h : odds a c f b < odds a ((c+1)/2) (f/2) b := by
    apply (div_lt_div_iff₀ hw w).mpr
    exact (mul_lt_mul_of_pos_right ds w).trans (mul_lt_mul_of_pos_left dw (s.trans ds))
  exact ⟨h,Real.log_lt_log (div_pos s hw) h⟩

/-- c and f now denote C(V) and C(W) in fixed token order. The bare
    decoder can depend on the view. Its two entries use selected order. -/
def scores (c f : ℝ) (b : Six Bare) (r : ℝ → ℝ → Bare → ℝ) : Six ℝ :=
  ⟨r c f b.orig, -r f c b.val, -r f c b.cue, r c f b.both,
   r c f b.sham, -r f c b.shamVal⟩

def lifts (a c f : ℝ) (b : Six Bare) : Six ℝ :=
  let g := fun u v x => long a u v x - short a u v x
  ⟨g c f b.orig,g f c b.val,g f c b.cue,g c f b.both,g c f b.sham,g f c b.shamVal⟩

theorem reader_shift (a c f : ℝ) (b : Six Bare) :
    scores c f b (long a) = shifted (scores c f b (short a)) (lifts a c f b) := by
  unfold scores shifted lifts
  dsimp only
  congr 1 <;> ring

theorem all_lifts (ha : 0 < a) (hu : a < 1) (hc : 0 < c) (hl : c < 1)
    (hf : 0 < f) (hf' : f < 1) (b : Six Bare) :
    let g := lifts a c f b
    0 < g.orig ∧ 0 < g.val ∧ 0 < g.cue ∧ 0 < g.both ∧ 0 < g.sham ∧ 0 < g.shamVal := by
  have v := fun x => sub_pos.mpr (aligned_reader ha hu hc hl hf x).2
  have w := fun x => sub_pos.mpr (aligned_reader ha hu hf hf' hc x).2
  exact ⟨v _,w _,w _,v _,v _,w _⟩

theorem reader_improves_both (ha : 0 < a) (hu : a < 1)
    (hc : 0 < c) (hl : c < 1) (hf : 0 < f) (hf' : f < 1) (b : Six Bare) :
    let old := scores c f b (short a)
    let new := scores c f b (long a)
    D old < D new ∧ net old < net new := by
  obtain ⟨u,v,w,x,y,z⟩ := all_lifts ha hu hc hl hf hf' b
  dsimp only
  rw [reader_shift]
  obtain ⟨d,_,n⟩ := contrasts (scores c f b (short a)) (lifts a c f b)
  exact ⟨by linarith,by linarith⟩

/-- Bare states have equal V and W mass. Other tokens carry the remainder. -/
def quarter : Bare := ⟨1/4,1/4,by norm_num,by norm_num⟩
def third : Bare := ⟨1/3,1/3,by norm_num,by norm_num⟩
def twoBlocks (x y : Bare) : Six Bare := ⟨x,x,x,x,y,y⟩

theorem equal_counts (r : ℝ → ℝ → Bare → ℝ) (x y : Bare) :
    let z := scores (1/2) (1/2) (twoBlocks x y) r
    D z = r (1/2) (1/2) x ∧
    H z = (r (1/2) (1/2) x - r (1/2) (1/2) y)/2 := by
  simp only [scores,D,H,twoBlocks]
  exact ⟨by ring,by ring⟩

/-- A decoder constant across all six inputs with symmetric token masses
    has zero bare interaction. The inserted reader alone supplies log (8/5) at a memory share of 30%. -/
theorem external_only :
    let b := twoBlocks quarter quarter
    let old := scores (1/2) (1/2) b (short (3/10))
    let new := scores (1/2) (1/2) b (long (3/10))
    D old = 0 ∧ H old = 0 ∧ D new = Real.log (8/5) ∧ H new = 0 ∧ 0 < net new := by
  obtain ⟨d,h⟩ := equal_counts (short (3/10)) quarter quarter
  obtain ⟨d',h'⟩ := equal_counts (long (3/10)) quarter quarter
  norm_num [quarter,short,long,odds,mix] at d h d' h'
  dsimp only [net,quarter]
  rw [d,h,d',h']
  exact ⟨rfl,rfl,rfl,rfl,by simpa using Real.log_pos (by norm_num : (1:ℝ) < 8/5)⟩

/-- Preserving the memory votes in the sham need not preserve the effect
    of adding memory. Different bare masses alone can give either sign. -/
theorem sham_either_sign :
    let sh := fun x y => H (scores (1/2) (1/2) (twoBlocks x y) (short (3/10)))
    let ln := fun x y => H (scores (1/2) (1/2) (twoBlocks x y) (long (3/10)))
    sh quarter third = 0 ∧ sh third quarter = 0 ∧
    0 < ln quarter third ∧ ln third quarter < 0 := by
  have lo := Real.log_lt_log (by norm_num : (0:ℝ) < 55/37) (by norm_num : (55:ℝ)/37 < 8/5)
  dsimp only
  rw [(equal_counts _ _ _).2,(equal_counts _ _ _).2,(equal_counts _ _ _).2,
    (equal_counts _ _ _).2]
  norm_num [quarter,third,short,long,odds,mix]
  constructor <;> linarith


/-- Increasing the preference for V in one cell can leave every decision
    unchanged and make both the raw and corrected scores arbitrarily large. -/
theorem no_reversal (k : ℝ) (hp : 0 < k) :
    let z : Six ℝ := ⟨1+4*k,1,1,1,1+4*k,1⟩
    D z = k ∧ H z = 0 ∧ net z = k ∧
    0 < z.orig ∧ 0 < z.val ∧ 0 < z.cue ∧ 0 < z.both ∧ 0 < z.sham ∧ 0 < z.shamVal := by
  simp only [net,D,H]
  exact ⟨by ring,by ring,by ring,by linarith,one_pos,one_pos,one_pos,by linarith,one_pos⟩

#print axioms additive_null
#print axioms additive_iff
#print axioms shared_cells_cancel
#print axioms equal_interaction_cancels
#print axioms one_correct
#print axioms one_is_sharp
#print axioms contrasts
#print axioms unchanged_sham_iff
#print axioms sham_bound
#print axioms w_selected
#print axioms ordered_masses
#print axioms aligned_reader
#print axioms reader_shift
#print axioms all_lifts
#print axioms reader_improves_both
#print axioms equal_counts
#print axioms external_only
#print axioms sham_either_sign
#print axioms no_reversal
end
end MatchedSham
