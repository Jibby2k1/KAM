import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.FieldSimp

open Filter Topology
namespace AdamClock
noncomputable section

-- x is the nonnegative magnitude of the numerator, u the square root of
-- the stored second moment. P and r are the two bias corrections.
def term (x u ε P r : ℝ) := x / (P * (u / r + ε))

def factor (u ε P Q r s : ℝ) := (Q / P) * ((u / s + ε) / (u / r + ε))

theorem rescale {u ε P Q r s : ℝ} (hu : 0 ≤ u) (he : 0 < ε)
    (hp : 0 < P) (hq : 0 < Q) (hr : 0 < r) (hs : 0 < s) (x : ℝ) :
    term x u ε P r = factor u ε P Q r s * term x u ε Q s := by
  have h : 0 < u / s + ε := by positivity
  have k : 0 < u / r + ε := by positivity
  unfold factor term
  field_simp

theorem factor_bounds {u ε P Q r s : ℝ} (hu : 0 ≤ u) (he : 0 < ε)
    (hp : 0 < P) (hq : 0 < Q) (hr : 0 < r) (hrs : r ≤ s) :
    Q/P * (r/s) ≤ factor u ε P Q r s ∧ factor u ε P Q r s ≤ Q/P := by
  have hs : 0 < s := hr.trans_le hrs
  have k : 0 < u / r + ε := by positivity
  have hqp : 0 ≤ Q/P := by positivity
  unfold factor
  constructor
  · apply mul_le_mul_of_nonneg_left _ hqp
    rw [le_div_iff₀ k]
    calc
      _ = u / s + (r/s)*ε := by field_simp
      _ ≤ _ := add_le_add_left (mul_le_of_le_one_left he.le ((div_le_one hs).mpr hrs)) _
  · apply mul_le_of_le_one_right hqp
    exact (div_le_one k).mpr (add_le_add_right (div_le_div_of_nonneg_left hu hr hrs) _)

theorem zero_epsilon {u P Q r s : ℝ} (hu : 0 < u) (hp : 0 < P)
    (hq : 0 < Q) (hr : 0 < r) (hs : 0 < s) (x : ℝ) :
    term x u 0 P r = Q/P * (r/s) * term x u 0 Q s := by
  unfold term
  simp only [add_zero]
  field_simp

def bias (a : ℝ) (n : ℕ) := 1-a^n
def root (b : ℝ) (n : ℕ) := Real.sqrt (bias b n)
def upper (a : ℝ) (n d : ℕ) := bias a (n+d) / bias a n
def lower (a b : ℝ) (n d : ℕ) := upper a n d * (root b n / root b (n+d))
def mag (a b ε x u : ℝ) (n : ℕ) := term x u ε (bias a n) (root b n)

theorem regular {a : ℝ} (ha : 0 ≤ a) (ha' : a < 1) {n : ℕ} (hn : 0 < n) (d : ℕ) :
    0 < bias a n ∧ bias a n ≤ bias a (n+d) ∧ bias a (n+d) ≤ 1 := by
  unfold bias
  exact ⟨sub_pos.mpr (pow_lt_one₀ ha ha' hn.ne'),
    sub_le_sub_left (pow_le_pow_of_le_one ha ha'.le (Nat.le_add_right n d)) _,
    sub_le_self _ (pow_nonneg ha _)⟩

theorem mag_bounds {a b ε x u : ℝ} (ha : 0 ≤ a) (ha' : a < 1)
    (hb : 0 ≤ b) (hb' : b < 1) (he : 0 < ε) (hx : 0 ≤ x) (hu : 0 ≤ u)
    {n : ℕ} (hn : 0 < n) (d : ℕ) :
    lower a b n d * mag a b ε x u (n+d) ≤ mag a b ε x u n ∧
    mag a b ε x u n ≤ upper a n d * mag a b ε x u (n+d) := by
  obtain ⟨hp,hpq,_⟩ := regular ha ha' hn d
  obtain ⟨hv,hvw,_⟩ := regular hb hb' hn d
  have hr : 0 < root b n := Real.sqrt_pos.2 hv
  have hrs : root b n ≤ root b (n+d) := Real.sqrt_le_sqrt hvw
  have hq := hp.trans_le hpq
  have hs := hr.trans_le hrs
  have h := factor_bounds hu he hp hq hr hrs
  have nn : 0 ≤ term x u ε (bias a (n+d)) (root b (n+d)) := by unfold term; positivity
  unfold mag
  rw [rescale hu he hp hq hr hs x]
  exact ⟨mul_le_mul_of_nonneg_right h.1 nn,mul_le_mul_of_nonneg_right h.2 nn⟩


-- Euclidean lengths on any finite set of active coordinates.
def length {ι : Type*} (S : Finset ι) (x : ι → ℝ) :=
  Real.sqrt (∑ i ∈ S, (x i)^2)

theorem length_scaled {ι : Type*} {S : Finset ι} {x y : ι → ℝ} {k : ℝ}
    (hk : 0 ≤ k) (hx : ∀ i ∈ S, 0 ≤ x i) (hle : ∀ i ∈ S, k * x i ≤ y i) :
    k * length S x ≤ length S y := by
  have h : k^2 * (∑ i ∈ S, (x i)^2) ≤ ∑ i ∈ S, (y i)^2 := by
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum ?_
    intro i hi
    rw [← mul_pow]
    exact pow_le_pow_left₀ (mul_nonneg hk (hx i hi)) (hle i hi) 2
  simpa only [Real.sqrt_mul (sq_nonneg k), Real.sqrt_sq hk, length] using Real.sqrt_le_sqrt h

theorem length_bounds {ι : Type*} {S : Finset ι} {x y : ι → ℝ} {l h : ℝ}
    (hl : 0 ≤ l) (hh : 0 ≤ h) (hy : ∀ i ∈ S, 0 ≤ y i)
    (hxy : ∀ i ∈ S, l*y i ≤ x i ∧ x i ≤ h*y i) :
    l * length S y ≤ length S x ∧ length S x ≤ h * length S y := by
  refine ⟨length_scaled hl hy fun i hi => (hxy i hi).1, ?_⟩
  have z : (∑ i ∈ S, (x i)^2) ≤ h^2 * (∑ i ∈ S, (y i)^2) := by
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum ?_
    intro i hi
    rw [← mul_pow]
    exact pow_le_pow_left₀ ((mul_nonneg hl (hy i hi)).trans (hxy i hi).1) (hxy i hi).2 2
  simpa only [Real.sqrt_mul (sq_nonneg h), Real.sqrt_sq hh, length] using Real.sqrt_le_sqrt z

def adaptive {ι : Type*} (S : Finset ι) (a b ε η : ℝ) (m v : ι → ℝ) (n : ℕ) :=
  length S fun i => mag a b ε (η * |m i|) (Real.sqrt (v i)) n

theorem vector_bounds {ι : Type*} (S : Finset ι) {a b ε η : ℝ} (ha : 0 ≤ a) (ha' : a < 1)
    (hb : 0 ≤ b) (hb' : b < 1) (he : 0 < ε) (hη : 0 ≤ η)
    (m v : ι → ℝ) {n : ℕ} (hn : 0 < n) (d : ℕ) :
    lower a b n d * adaptive S a b ε η m v (n+d) ≤ adaptive S a b ε η m v n ∧
    adaptive S a b ε η m v n ≤ upper a n d * adaptive S a b ε η m v (n+d) := by
  obtain ⟨hp,hpq,_⟩ := regular ha ha' hn d
  have hq := hp.trans_le hpq
  have hh : 0 ≤ upper a n d := by unfold upper; positivity
  have hl : 0 ≤ lower a b n d := by unfold lower root; positivity
  apply length_bounds hl hh
  · intro i _
    unfold mag term root
    positivity
  · intro i _
    exact mag_bounds ha ha' hb hb' he (mul_nonneg hη (abs_nonneg _)) (Real.sqrt_nonneg _) hn d

theorem envelope {a b : ℝ} (ha : 0 ≤ a) (ha' : a < 1) (hb : 0 ≤ b) (hb' : b < 1)
    {n : ℕ} (hn : 0 < n) (d : ℕ) :
    root b n ≤ lower a b n d ∧ upper a n d ≤ 1 / bias a n := by
  obtain ⟨hp,hpq,hq⟩ := regular ha ha' hn d
  obtain ⟨hv,hvw,hw⟩ := regular hb hb' hn d
  have hs : 0 < root b (n+d) := Real.sqrt_pos.mpr (hv.trans_le hvw)
  have hs' : root b (n+d) ≤ 1 := by simpa [root] using Real.sqrt_le_sqrt hw
  have hr : 0 ≤ root b n := Real.sqrt_nonneg _
  have h : 1 ≤ upper a n d := (one_le_div hp).mpr hpq
  constructor
  · exact (le_div_iff₀ hs |>.mpr (mul_le_of_le_one_right hr hs')).trans
      (le_mul_of_one_le_left (div_nonneg hr hs.le) h)
  · exact div_le_div_of_nonneg_right hq hp.le


theorem ratio_bounds {ι : Type*} (S : Finset ι) {a b ε η : ℝ} (ha : 0 ≤ a) (ha' : a < 1)
    (hb : 0 ≤ b) (hb' : b < 1) (he : 0 < ε) (hη : 0 ≤ η)
    (m v : ι → ℝ) {n : ℕ} (hn : 0 < n) (d : ℕ)
    (hy : 0 < adaptive S a b ε η m v (n+d)) :
    lower a b n d ≤ adaptive S a b ε η m v n / adaptive S a b ε η m v (n+d) ∧
    adaptive S a b ε η m v n / adaptive S a b ε η m v (n+d) ≤ upper a n d := by
  have h := vector_bounds S ha ha' hb hb' he hη m v hn d
  exact ⟨(le_div_iff₀ hy).mpr h.1, (div_le_iff₀ hy).mpr h.2⟩

theorem first_constants :
    2.236067 < lower 0.9 0.95 1 512 ∧ upper 0.9 1 512 < 10 := by
  have he : (0.9:ℝ)^(1+512:ℕ) ≤ (0.9:ℝ)^160 :=
    pow_le_pow_of_le_one (by norm_num) (by norm_num) (by decide)
  have hf : (0.9:ℝ)^160 < 0.0000001 := by norm_num
  have him : 9.999999 < upper 0.9 1 512 := by
    unfold upper bias
    rw [pow_one, lt_div_iff₀ (by norm_num : (0:ℝ) < 1-0.9)]
    linarith only [lt_of_le_of_lt he hf]
  have hr : 0.22360679 ≤ root 0.95 1 := Real.le_sqrt_of_sq_le (by norm_num [bias])
  obtain ⟨hx,hxy,hy⟩ := regular (a:=0.95) (by norm_num) (by norm_num) (n:=1) (by decide) 512
  have h : 0 < root 0.95 (1+512) := Real.sqrt_pos.mpr (hx.trans_le hxy)
  have s : root 0.95 (1+512) ≤ 1 := by simpa [root] using Real.sqrt_le_sqrt hy
  have g : 0.22360679 ≤ root 0.95 1 / root 0.95 (1+512) :=
    (le_div_iff₀ h).mpr ((mul_le_of_le_one_right (by norm_num) s).trans hr)
  constructor
  · unfold lower
    exact lt_of_lt_of_le (by norm_num : (2.236067:ℝ) < 9.999999 * 0.22360679)
      (mul_le_mul him.le g (by norm_num) (by linarith))
  · have hz : 0 < (0.9:ℝ)^(1+512:ℕ) := pow_pos (by norm_num) _
    unfold upper bias
    rw [pow_one, div_lt_iff₀ (by norm_num : (0:ℝ) < 1-0.9)]
    linarith only [hz]

theorem later_constants {n : ℕ} (hn : 128 ≤ n) (d : ℕ) :
    0.99929 < lower 0.9 0.95 n d ∧ upper 0.9 n d < 1.000002 := by
  have hn' : 0 < n := lt_of_lt_of_le (by decide : 0 < 128) hn
  have h := envelope (a:=0.9) (b:=0.95) (by norm_num) (by norm_num)
    (by norm_num) (by norm_num) hn' d
  have hb : (0.95:ℝ)^n ≤ 0.95^128 := pow_le_pow_of_le_one (by norm_num) (by norm_num) hn
  have ha : (0.9:ℝ)^n ≤ 0.9^128 := pow_le_pow_of_le_one (by norm_num) (by norm_num) hn
  have hb' : (0.95:ℝ)^128 < 0.00141 := by norm_num
  have ha' : (0.9:ℝ)^128 < 0.0000015 := by norm_num
  constructor
  · refine lt_of_lt_of_le ?_ h.1
    exact lt_of_lt_of_le (by norm_num : (0.99929:ℝ) < 0.999291)
      (Real.le_sqrt_of_sq_le (by unfold bias; linarith only [hb,hb']))
  · refine lt_of_le_of_lt h.2 ?_
    unfold bias
    rw [div_lt_iff₀ (by linarith only [ha,ha'] : (0:ℝ) < 1-0.9^n)]
    linarith only [ha,ha']

theorem ratio_limit {ι : Type*} (S : Finset ι) {a b ε η : ℝ} (ha : 0 ≤ a) (ha' : a < 1)
    (hb : 0 ≤ b) (hb' : b < 1) (he : 0 < ε) (hη : 0 ≤ η)
    (m v : ℕ → ι → ℝ) (d : ℕ → ℕ)
    (hy : ∀ᶠ n in atTop, 0 < adaptive S a b ε η (m n) (v n) (n+d n)) :
    Tendsto (fun n => adaptive S a b ε η (m n) (v n) n /
      adaptive S a b ε η (m n) (v n) (n+d n)) atTop (𝓝 1) := by
  have one : Tendsto (fun _ : ℕ => (1:ℝ)) atTop (𝓝 1) := tendsto_const_nhds
  have low : Tendsto (fun n => root b n) atTop (𝓝 1) := by
    simpa [root,bias] using (one.sub (tendsto_pow_atTop_nhds_zero_of_lt_one hb hb')).sqrt
  have h : Tendsto (fun n => bias a n) atTop (𝓝 1) := by
    simpa [bias] using one.sub (tendsto_pow_atTop_nhds_zero_of_lt_one ha ha')
  have high : Tendsto (fun n => 1 / bias a n) atTop (𝓝 1) := by
    simpa [Pi.div_def] using one.div h one_ne_zero
  apply tendsto_of_tendsto_of_tendsto_of_le_of_le' low high
  · filter_upwards [hy, eventually_gt_atTop (0:ℕ)] with n hpos hn
    exact (envelope ha ha' hb hb' hn (d n)).1.trans
      (ratio_bounds S ha ha' hb hb' he hη (m n) (v n) hn (d n) hpos).1
  · filter_upwards [hy, eventually_gt_atTop (0:ℕ)] with n hpos hn
    exact (ratio_bounds S ha ha' hb hb' he hη (m n) (v n) hn (d n) hpos).2.trans
      (envelope ha ha' hb hb' hn (d n)).2

theorem first_ratio {ι : Type*} (S : Finset ι) {ε η : ℝ} (he : 0 < ε) (hη : 0 ≤ η)
    (m v : ι → ℝ) (hy : 0 < adaptive S 0.9 0.95 ε η m v 513) :
    2.236067 < adaptive S 0.9 0.95 ε η m v 1 / adaptive S 0.9 0.95 ε η m v 513 ∧
    adaptive S 0.9 0.95 ε η m v 1 / adaptive S 0.9 0.95 ε η m v 513 < 10 := by
  have h := ratio_bounds (a:=0.9) (b:=0.95) S (by norm_num) (by norm_num)
    (by norm_num) (by norm_num) he hη m v (n:=1) (by decide) 512 hy
  exact ⟨first_constants.1.trans_le h.1,h.2.trans_lt first_constants.2⟩

theorem later_ratio {ι : Type*} (S : Finset ι) {ε η : ℝ} (he : 0 < ε) (hη : 0 ≤ η)
    (m v : ι → ℝ) {n : ℕ} (hn : 128 ≤ n) (d : ℕ)
    (hy : 0 < adaptive S 0.9 0.95 ε η m v (n+d)) :
    0.99929 < adaptive S 0.9 0.95 ε η m v n / adaptive S 0.9 0.95 ε η m v (n+d) ∧
    adaptive S 0.9 0.95 ε η m v n / adaptive S 0.9 0.95 ε η m v (n+d) < 1.000002 := by
  have h := ratio_bounds (a:=0.9) (b:=0.95) S (by norm_num) (by norm_num)
    (by norm_num) (by norm_num) he hη m v (lt_of_lt_of_le (by decide : 0 < 128) hn) d hy
  exact ⟨(later_constants hn d).1.trans_le h.1,h.2.trans_lt (later_constants hn d).2⟩

-- At a fixed post-moment, a younger clock can also attenuate.
theorem attenuation_at_32 :
    mag 0.9 0.95 0.00000001 1 1 32 < 0.94 * mag 0.9 0.95 0.00000001 1 1 544 := by
  have hp : (0.965:ℝ) ≤ bias 0.9 32 := by norm_num [bias]
  have hr : root 0.95 32 ≤ 0.9 := by
    apply (Real.sqrt_le_iff).mpr
    norm_num [bias]
  have hs : (0.999:ℝ) ≤ root 0.95 544 := by
    have h : (0.95:ℝ)^544 ≤ 0.95^160 :=
      pow_le_pow_of_le_one (by norm_num) (by norm_num) (by decide)
    have h' : (0.95:ℝ)^160 < 0.001 := by norm_num
    apply Real.le_sqrt_of_sq_le
    unfold bias
    linarith only [h,h']
  have hp' : 0 < bias 0.9 32 := by linarith
  have hr' : 0 < root 0.95 32 := Real.sqrt_pos.mpr (by norm_num [bias])
  have hs' : 0 < root 0.95 544 := by linarith
  have hq' : 0 < bias 0.9 544 :=
    sub_pos.mpr (pow_lt_one₀ (by norm_num) (by norm_num) (by decide))
  have hq : bias 0.9 544 ≤ 1 := sub_le_self _ (by positivity)
  have h1 : 1/0.9 ≤ 1/root 0.95 32 := div_le_div_of_nonneg_left zero_le_one hr' hr
  have h2 : 1/root 0.95 544 ≤ 1/0.999 :=
    div_le_div_of_nonneg_left zero_le_one (by norm_num) hs
  have h3 := mul_le_mul hp (add_le_add_left h1 (0.00000001:ℝ)) (by norm_num) hp'.le
  have h4 := mul_le_mul hq (add_le_add_left h2 (0.00000001:ℝ)) (by positivity) zero_le_one
  unfold mag term
  rw [← mul_div_assoc, div_lt_div_iff₀ (by positivity) (by positivity)]
  linarith only [h3,h4]

-- Adding the same decay term need not preserve a magnitude inequality.
theorem common_shift_counterexample :
    ∃ x y c : ℝ, 2.236067 * |y| < |x| ∧ |x| < 10 * |y| ∧ |x+c| < |y+c| := by
  exact ⟨3,1,-3,by norm_num⟩


def postFirst {ι : Type*} (m g : ι → ℝ) (i : ι) := 0.9 * m i + (1-0.9) * g i
def postSecond {ι : Type*} (v g : ι → ℝ) (i : ι) := 0.95 * v i + (1-0.95) * (g i)^2

theorem second_nonnegative {ι : Type*} (v g : ι → ℝ) (i : ι) (hv : 0 ≤ v i) :
    0 ≤ postSecond v g i := by
  unfold postSecond
  exact add_nonneg (mul_nonneg (by norm_num) hv) (mul_nonneg (by norm_num) (sq_nonneg _))

theorem study_first_step {ι : Type*} (S : Finset ι) (m v g : ι → ℝ)
    (hy : 0 < adaptive S 0.9 0.95 0.00000001 0.000601884765625
      (postFirst m g) (postSecond v g) 513) :
    let u := adaptive S 0.9 0.95 0.00000001 0.000601884765625
      (postFirst m g) (postSecond v g)
    2.236067 < u 1 / u 513 ∧ u 1 / u 513 < 10 :=
  first_ratio S (by norm_num) (by norm_num) (postFirst m g) (postSecond v g) hy

#print axioms rescale
#print axioms factor_bounds
#print axioms zero_epsilon
#print axioms regular
#print axioms mag_bounds
#print axioms length_scaled
#print axioms length_bounds
#print axioms vector_bounds
#print axioms envelope
#print axioms ratio_bounds
#print axioms first_constants
#print axioms later_constants
#print axioms ratio_limit
#print axioms first_ratio
#print axioms later_ratio
#print axioms attenuation_at_32
#print axioms common_shift_counterexample
#print axioms second_nonnegative
#print axioms study_first_step

end
end AdamClock
