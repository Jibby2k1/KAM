import Gate

/-! Transfer to finite panels with bounded conditional slope drift and group shift. -/
namespace Shift
noncomputable section
open Blend Gate
variable {I J : Type*} [Fintype I] [Fintype J]
variable {a h x r : ℝ}

structure Law (w : J → ℝ) : Prop where
  pos : ∀ j, 0 ≤ w j
  total : ∑ j, w j = 1

def tv (u w : J → ℝ) := (∑ j, |u j - w j|)/2

theorem shift_cost {u w : J → ℝ} (hu : Law u) (hw : Law w)
    (f : J → ℝ) {l b : ℝ} (range : ∀ j, l ≤ f j ∧ f j ≤ b) :
    avg u f - tv u w * (b-l) ≤ avg w f := by
  let m := (l+b)/2
  have cell (j : J) : u j * f j - w j * f j ≤
      (u j - w j)*m + |u j - w j| *((b-l)/2) := by
    unfold m
    rcases le_total (u j) (w j) with hl|hr
    · rw [abs_of_nonpos (sub_nonpos.mpr hl)]
      nlinarith [mul_nonneg (sub_nonneg.mpr hl) (sub_nonneg.mpr (range j).1)]
    · rw [abs_of_nonneg (sub_nonneg.mpr hr)]
      nlinarith [mul_nonneg (sub_nonneg.mpr hr) (sub_nonneg.mpr (range j).2)]
  have g := Finset.sum_le_sum (s := Finset.univ) (fun j _ => cell j)
  simp only [Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.sum_mul,
    hu.total, hw.total] at g
  unfold avg tv
  linarith

theorem shift_sharp (δ : ℝ) (hδ : 0 ≤ δ) (h1 : δ ≤ 1) (l b : ℝ) :
    let u := fun j : Bool => if j then (1:ℝ) else 0
    let w := fun j : Bool => if j then 1-δ else δ
    let f := fun j : Bool => if j then b else l
    Law u ∧ Law w ∧ tv u w = δ ∧ avg u f - δ*(b-l) = avg w f := by
  dsimp only
  refine ⟨⟨?_,?_⟩,⟨?_,?_⟩,?_,?_⟩
  · intro j
    cases j <;> norm_num
  · norm_num
  · intro j
    cases j <;> simp [hδ,h1]
  · simp
  · simp [tv,abs_of_nonneg hδ]
  · simp [avg]
    ring

def proxy (a h d ε R x : ℝ) := (x-(a+h))*d - |x-(a+h)| *ε - h^2/R

theorem box_bound {d t ε k : ℝ} (he : |t-d| ≤ ε) :
    k*d - |k| *ε ≤ k*t := by
  have hm := mul_le_mul_of_nonneg_left he (abs_nonneg k)
  rw [← abs_mul] at hm
  linarith [(abs_le.mp hm).1]

theorem box_sharp (d k ε : ℝ) (he : 0 ≤ ε) :
    ∃ t, |t-d| ≤ ε ∧ k*d - |k| *ε = k*t := by
  rcases le_total 0 k with h|h
  · refine ⟨d-ε, ?_, ?_⟩
    · rw [abs_le]; constructor <;> linarith
    · rw [abs_of_nonneg h]; ring
  · refine ⟨d+ε, ?_, ?_⟩
    · rw [abs_le]; constructor <;> linarith
    · rw [abs_of_nonpos h]; ring

theorem cell_bound (P : Panel I) (ha : a ∈ unit) (hr : 0 < r) (safe : Safe P a h r)
    (hx : x ∈ unit) {d ε : ℝ} (he : |derivAt P a-d| ≤ ε) :
    proxy a h d ε (r^2) x ≤ risk P x - risk P (a+h) := by
  unfold proxy
  linarith [box_bound (k := x-(a+h)) he, conditional_bound P ha hr safe,
    supports_risk P a ha x hx]

variable {p c : ℝ}
def interior (a : ℝ) := 0 < a ∧ a < 1
def denom (a b : ℝ) := min (a*b) ((1-a)*(1-b))

theorem ratio_bounds (hp : 0 < p) (hc : 0 < c) (ha : interior a) :
    -(1/a) ≤ Blend.slope p c a ∧ Blend.slope p c a ≤ 1/(1-a) := by
  have h := mass_pos hp hc (show a ∈ unit from ⟨ha.1.le,ha.2.le⟩)
  unfold Blend.slope
  rw [← neg_div, div_le_div_iff₀ ha.1 h, div_le_div_iff₀ h (sub_pos.mpr ha.2)]
  unfold mass
  constructor <;> linarith

theorem ratio_abs (hp : 0 < p) (hc : 0 < c) (ha : interior a) :
    |Blend.slope p c a| ≤ 1/min a (1-a) := by
  have h := ratio_bounds hp hc ha
  have hm := lt_min ha.1 (sub_pos.mpr ha.2)
  exact abs_le.mpr ⟨le_trans (neg_le_neg (one_div_le_one_div_of_le hm (min_le_left _ _))) h.1,
    le_trans h.2 (one_div_le_one_div_of_le hm (min_le_right _ _))⟩

theorem ratio_product (hp : 0 < p) (hc : 0 < c) (ha : interior a) (hx : interior x) :
    Blend.slope p c a * Blend.slope p c x ≤ 1/denom a x := by
  have aa := ratio_bounds hp hc ha
  have xx := ratio_bounds hp hc hx
  have ma := mass_pos hp hc (show a ∈ unit from ⟨ha.1.le,ha.2.le⟩)
  have mx := mass_pos hp hc (show x ∈ unit from ⟨hx.1.le,hx.2.le⟩)
  have h : 0 < denom a x := lt_min (mul_pos ha.1 hx.1)
    (mul_pos (sub_pos.mpr ha.2) (sub_pos.mpr hx.2))
  rcases le_total p c with hpc|hcp
  · apply le_trans _ (one_div_le_one_div_of_le h (min_le_right _ _))
    rw [← one_mul (1:ℝ), ← div_mul_div_comm]
    simp only [one_mul]
    exact mul_le_mul aa.2 xx.2 (div_nonneg (sub_nonneg.mpr hpc) mx.le)
      (one_div_nonneg.mpr (sub_nonneg.mpr ha.2.le))
  · apply le_trans _ (one_div_le_one_div_of_le h (min_le_left _ _))
    rw [← one_mul (1:ℝ), ← div_mul_div_comm, ← neg_mul_neg]
    exact mul_le_mul (neg_le.mp aa.1) (neg_le.mp xx.1)
      (neg_nonneg.mpr (div_nonpos_of_nonpos_of_nonneg (sub_nonpos.mpr hcp) mx.le))
      (one_div_nonneg.mpr ha.1.le)

theorem token_free (hp : 0 < p) (hc : 0 < c) (ha : interior a) (hb : interior (a+h)) :
    -h*Blend.slope p c a - h^2/denom a (a+h) ≤ loss p c a - loss p c (a+h) := by
  have a' : a ∈ unit := ⟨ha.1.le,ha.2.le⟩
  have b' : a+h ∈ unit := ⟨hb.1.le,hb.2.le⟩
  have eq : h*Blend.slope p c (a+h) - h*Blend.slope p c a =
      h^2*(Blend.slope p c a*Blend.slope p c (a+h)) := by
    have m := mass_pos hp hc a'
    have n := mass_pos hp hc b'
    unfold Blend.slope
    field_simp
    unfold mass
    ring
  have hq := mul_le_mul_of_nonneg_left (ratio_product hp hc ha hb) (sq_nonneg h)
  rw [← mul_div_assoc, mul_one] at hq
  linarith [tangent hp hc b' a']

theorem group_free (P : Panel I) (ha : interior a) (hb : interior (a+h)) :
    -h*derivAt P a - h^2/denom a (a+h) ≤ risk P a - risk P (a+h) := by
  have he := Finset.sum_le_sum (s := Finset.univ) (fun i _ =>
    mul_le_mul_of_nonneg_left (token_free (P.hp i) (P.hc i) ha hb) (P.hw i))
  unfold risk derivAt
  simp only [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, P.norm, one_mul] at he
  simp_rw [mul_left_comm _ (-h) _, ← Finset.mul_sum] at he
  exact he

/-- u = source frequencies, w = target frequencies. d = source slope forecast.
The reference point a may vary with j. Letting a equal the gate and h=0 is allowed. -/
structure Transfer (P : J → Panel I) (u w a h d ε : J → ℝ) : Prop where
  src : Law u
  dst : Law w
  before : ∀ j, interior (a j)
  after : ∀ j, interior (a j+h j)
  error : ∀ j, |derivAt (P j) (a j) - d j| ≤ ε j

def score (a h d ε : J → ℝ) (x : ℝ) (j : J) :=
  proxy (a j) (h j) (d j) (ε j) (denom (a j) (a j+h j)) x

def linear (P : J → Panel I) (a h : J → ℝ) (x : ℝ) (j : J) :=
  (x-(a j+h j))*derivAt (P j) (a j) - h j^2/denom (a j) (a j+h j)

def gain (P : J → Panel I) (w a h : J → ℝ) (x : ℝ) :=
  avg w (fun j => risk (P j) x) - avg w (fun j => risk (P j) (a j + h j))

variable {P : J → Panel I} {u w f s d ε : J → ℝ}

theorem transfer_chain (t : Transfer P u w f s d ε) (hx : x ∈ unit) :
    avg w (score f s d ε x) ≤ avg w (linear P f s x) ∧
    avg w (linear P f s x) ≤ gain P w f s x := by
  constructor
  · apply Finset.sum_le_sum
    intro j _
    exact mul_le_mul_of_nonneg_left (sub_le_sub_right (box_bound (t.error j)) _) (t.dst.pos j)
  · unfold gain avg
    rw [← Finset.sum_sub_distrib]
    apply Finset.sum_le_sum
    intro j _
    rw [← mul_sub]
    apply mul_le_mul_of_nonneg_left _ (t.dst.pos j)
    unfold linear
    have hj : f j ∈ unit := ⟨(t.before j).1.le,(t.before j).2.le⟩
    linarith [supports_risk (P j) _ hj _ hx, group_free (P j) (t.before j) (t.after j)]

def robust (u f s d ε : J → ℝ) (δ l b x : ℝ) :=
  avg u (score f s d ε x) - δ*(b-l)

theorem robust_bound (t : Transfer P u w f s d ε) (hx : x ∈ unit) {l b δ : ℝ}
    (hδ : tv u w ≤ δ) (hlb : l ≤ b) (range : ∀ j, l ≤ score f s d ε x j ∧ score f s d ε x j ≤ b) :
    robust u f s d ε δ l b x ≤ avg w (linear P f s x) := by
  apply le_trans _ (transfer_chain t hx).1
  exact le_trans (sub_le_sub_left (mul_le_mul_of_nonneg_right hδ (sub_nonneg.mpr hlb)) _)
    (shift_cost t.src t.dst _ range)

theorem linear_interpolation (P : J → Panel I) (w f s : J → ℝ) (x : ℝ) :
    avg w (linear P f s x) =
      (1-x)*avg w (linear P f s 0) + x*avg w (linear P f s 1) := by
  unfold avg
  rw [Finset.mul_sum,Finset.mul_sum,← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro j _
  unfold linear
  ring

theorem from_endpoints (t : Transfer P u w f s d ε) (hx : x ∈ unit) {b₀ b₁ : ℝ}
    (zero : b₀ ≤ avg w (linear P f s 0)) (one : b₁ ≤ avg w (linear P f s 1)) :
    min b₀ b₁ ≤ gain P w f s x := by
  apply le_trans _ (transfer_chain t hx).2
  rw [linear_interpolation]
  have l := mul_le_mul_of_nonneg_left ((min_le_left b₀ b₁).trans zero) (sub_nonneg.mpr hx.2)
  have b := mul_le_mul_of_nonneg_left ((min_le_right b₀ b₁).trans one) hx.1
  linarith

theorem all_fixed (t : Transfer P u w f s d ε) (hx : x ∈ unit) {l b : ℝ → ℝ} {δ : ℝ}
    (hδ : tv u w ≤ δ) (hlb : ∀ i ∈ unit, l i ≤ b i)
    (range : ∀ i ∈ unit, ∀ j, l i ≤ score f s d ε i j ∧ score f s d ε i j ≤ b i) :
    min (robust u f s d ε δ (l 0) (b 0) 0) (robust u f s d ε δ (l 1) (b 1) 1) ≤
      gain P w f s x := by
  have hz : (0:ℝ) ∈ unit := ⟨le_rfl,zero_le_one⟩
  have ho : (1:ℝ) ∈ unit := ⟨zero_le_one,le_rfl⟩
  exact from_endpoints t hx (robust_bound t hz hδ (hlb 0 hz) (range 0 hz))
    (robust_bound t ho hδ (hlb 1 ho) (range 1 ho))

/- One-sided second-moment certificate on a finite space of random panels. -/
variable {Ω : Type*} [Fintype Ω]
def tail (X : Ω → ℝ) (μ t : ℝ) (ω : Ω) := if X ω < μ-t then (1:ℝ) else 0

theorem cantelli {π X : Ω → ℝ} (hπ : Law π) {μ t V : ℝ} (ht : 0 < t) (hv : 0 ≤ V)
    (centered : avg π (fun ω => μ-X ω) = 0)
    (variance : avg π (fun ω => (μ-X ω)^2) ≤ V) :
    avg π (tail X μ t) ≤ V/(V+t^2) := by
  have hden : 0 < V+t^2 := by positivity
  have bound (ω : Ω) : tail X μ t ω*(V+t^2)^2 ≤
      t^2*(μ-X ω)^2 + (2*t*V)*(μ-X ω) + V^2 := by
    have eq : t^2*(μ-X ω)^2 + (2*t*V)*(μ-X ω) + V^2 = (t*(μ-X ω)+V)^2 := by ring
    rw [eq]
    unfold tail
    split
    · rename_i h
      rw [one_mul]
      have h' : V+t^2 ≤ t*(μ-X ω)+V := by nlinarith
      exact pow_le_pow_left₀ hden.le h' _
    · rw [zero_mul]
      exact sq_nonneg _
  have g := Finset.sum_le_sum (s := Finset.univ) (fun ω _ =>
    mul_le_mul_of_nonneg_left (bound ω) (hπ.pos ω))
  simp only [mul_add, ← mul_assoc, Finset.sum_add_distrib, ← Finset.sum_mul, hπ.total] at g
  have e : avg π (tail X μ t)*(V+t^2)^2 ≤
      t^2 * avg π (fun ω => (μ-X ω)^2) + 2*t*V * avg π (fun ω => μ-X ω) + 1*V^2 := by
    unfold avg
    rw [Finset.mul_sum (a := t^2), Finset.mul_sum (a := 2*t*V)]
    simpa only [mul_left_comm, mul_comm, mul_assoc] using g
  rw [centered] at e
  apply (le_div_iff₀ hden).mpr
  apply le_of_mul_le_mul_right _ hden
  nlinarith [mul_le_mul_of_nonneg_left variance (sq_nonneg t)]

/-- Use one index per independent sampling unit. Centered errors may be dependent
across endpoints, but pairwise cross-moments across draws vanish here. -/
theorem mean_square {π : Ω → ℝ} (Z : I → Ω → ℝ) (V : I → ℝ)
    (orth : ∀ i j, i ≠ j → avg π (fun ω => Z i ω * Z j ω) = 0)
    (budget : ∀ i, avg π (fun ω => (Z i ω)^2) ≤ V i) :
    avg π (fun ω => (∑ i, Z i ω)^2) ≤ ∑ i, V i := by
  classical
  have rearrange (ω : Ω) : π ω * (∑ i, Z i ω)^2 =
      ∑ i, ∑ j, π ω * (Z i ω * Z j ω) := by
    rw [sq, Finset.sum_mul]
    simp only [Finset.mul_sum]
  unfold avg
  simp_rw [rearrange]
  rw [Finset.sum_comm]
  apply Finset.sum_le_sum
  intro i _
  rw [Finset.sum_comm, Finset.sum_eq_single i]
  · simpa only [avg, sq] using budget i
  · intro j _ h
    exact orth i j (Ne.symm h)
  · simp

def endpoint (P : Ω → J → Panel I) (w : Ω → J → ℝ) (f s : J → ℝ)
    (x : ℝ) (ω : Ω) := avg (w ω) (linear (P ω) f s x)

open Classical in
def fail (P : Ω → J → Panel I) (w : Ω → J → ℝ) (f s : J → ℝ) (B : ℝ) (ω : Ω) :=
  if ∃ x ∈ unit, gain (P ω) (w ω) f s x < B then (1:ℝ) else 0

structure Budget (π X : Ω → ℝ) (μ V t : ℝ) : Prop where
  pos : 0 < t
  var : 0 ≤ V
  centered : avg π (fun ω => μ-X ω) = 0
  variance : avg π (fun ω => (μ-X ω)^2) ≤ V

theorem finite_panel {π : Ω → ℝ} (hπ : Law π) (A : Ω → J → Panel I) (W : Ω → J → ℝ)
    (hw : ∀ ω, Law (W ω)) (hf : ∀ j, interior (f j)) (hs : ∀ j, interior (f j + s j))
    {μ₀ μ₁ V₀ V₁ t₀ t₁ : ℝ}
    (b₀ : Budget π (endpoint A W f s 0) μ₀ V₀ t₀)
    (b₁ : Budget π (endpoint A W f s 1) μ₁ V₁ t₁) :
    avg π (fail A W f s (min (μ₀-t₀) (μ₁-t₁))) ≤ V₀/(V₀+t₀^2) + V₁/(V₁+t₁^2) := by
  have ht (ω : Ω) : Transfer (A ω) (W ω) (W ω) f s
      (fun j => derivAt (A ω j) (f j)) (fun _ => 0) :=
    ⟨hw ω, hw ω, hf, hs, by simp⟩
  refine le_trans ?_ (add_le_add
    (cantelli hπ b₀.pos b₀.var b₀.centered b₀.variance)
    (cantelli hπ b₁.pos b₁.var b₁.centered b₁.variance))
  unfold avg
  rw [← Finset.sum_add_distrib]
  apply Finset.sum_le_sum
  intro ω _
  rw [← mul_add]
  apply mul_le_mul_of_nonneg_left _ (hπ.pos ω)
  unfold fail tail
  split
  · rename_i h
    obtain ⟨x,hx,hlt⟩ := h
    split
    · split <;> norm_num
    · rename_i h₀
      split
      · norm_num
      · rename_i h₁
        exact False.elim (hlt.not_ge (from_endpoints (ht ω) hx (le_of_not_gt h₀) (le_of_not_gt h₁)))
  · split <;> split <;> norm_num

end
end Shift
#print axioms Shift.shift_cost
#print axioms Shift.shift_sharp
#print axioms Shift.box_bound
#print axioms Shift.box_sharp
#print axioms Shift.cell_bound
#print axioms Shift.ratio_bounds
#print axioms Shift.ratio_abs
#print axioms Shift.ratio_product
#print axioms Shift.token_free
#print axioms Shift.group_free
#print axioms Shift.transfer_chain
#print axioms Shift.robust_bound
#print axioms Shift.linear_interpolation
#print axioms Shift.from_endpoints
#print axioms Shift.all_fixed
#print axioms Shift.cantelli
#print axioms Shift.mean_square
#print axioms Shift.finite_panel
