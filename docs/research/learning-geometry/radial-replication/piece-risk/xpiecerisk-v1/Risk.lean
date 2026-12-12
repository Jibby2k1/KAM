import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity
open Filter Topology Finset
namespace Risk
noncomputable section
variable {ι : Type}

theorem scalar (x : ℝ) (hx : -(1/2) ≤ x) :
    -x ≤ -Real.log (1+x) ∧ -Real.log (1+x) ≤ -x+2*x^2 := by
  have hp : 0 < 1+x := by linarith
  constructor
  · linarith [Real.log_le_sub_one_of_pos hp]
  · have h := Real.log_le_sub_one_of_pos (inv_pos.mpr hp)
    rw [Real.log_inv] at h
    apply h.trans
    rw [sub_le_iff_le_add, inv_eq_one_div, div_le_iff₀ hp]
    nlinarith [mul_nonneg (sq_nonneg x) (show 0 ≤ 1+2*x by linarith)]

def r (p q : ℝ) := q/p - 1
def mix (p q t : ℝ) := (1-t)*p+t*q

theorem term {p q t : ℝ} (hp : 0 < p) (hq : 0 < q) (ht : 0 ≤ t) (hu : t ≤ 1/2) :
    let Δ := -Real.log (mix p q t) - (-Real.log p)
    t * (1-q/p) ≤ Δ ∧ Δ ≤ t * (1-q/p) + 2*t^2*(r p q)^2 := by
  have hx : -(1/2) ≤ t*r p q := by
    unfold r
    nlinarith [mul_nonneg ht (div_pos hq hp).le]
  have h : mix p q t = p*(1+t*r p q) := by
    unfold mix r
    field_simp
    ring
  have hb := scalar _ hx
  have pos : 0 < 1+t*r p q := by linarith
  dsimp only
  rw [h, Real.log_mul hp.ne' pos.ne']
  unfold r at *
  constructor <;> nlinarith [hb.1,hb.2]

variable (s : Finset ι) (p q : ι → ℝ)
def loss (t : ℝ) := (∑ i ∈ s, -Real.log (mix (p i) (q i) t)) / s.card
def slope := (∑ i ∈ s, (1 - q i/p i)) / s.card
def moment := (∑ i ∈ s, (r (p i) (q i))^2) / s.card

theorem moment_pos : 0 ≤ moment s p q := by
  unfold moment
  exact div_nonneg (sum_nonneg fun _ _ => sq_nonneg _) (by positivity)

variable (hp : ∀ i ∈ s, 0 < p i) (hq : ∀ i ∈ s, 0 < q i)
include hp hq
theorem bounds {t : ℝ} (ht : 0 ≤ t) (hu : t ≤ 1/2) :
    t * slope s p q ≤ loss s p q t - loss s p q 0 ∧
    loss s p q t - loss s p q 0 ≤ t * slope s p q + 2*t^2*moment s p q := by
  have lo := sum_le_sum (s:=s) fun i hi => (term (hp i hi) (hq i hi) ht hu).1
  have up := sum_le_sum (s:=s) fun i hi => (term (hp i hi) (hq i hi) ht hu).2
  rw [sum_sub_distrib, ← mul_sum] at lo
  rw [sum_add_distrib, ← mul_sum, ← mul_sum, sum_sub_distrib] at up
  have zero (i : ι) : mix (p i) (q i) 0 = p i := by simp [mix]
  unfold loss slope moment
  simp only [zero, ← mul_div_assoc, ← sub_div, ← add_div]
  exact ⟨div_le_div_of_nonneg_right lo (by positivity),div_le_div_of_nonneg_right up (by positivity)⟩

theorem derivative :
    Tendsto (fun t => (loss s p q t - loss s p q 0) / t)
      (𝓝[>] 0) (𝓝 (slope s p q)) := by
  have tv : Tendsto (fun x : ℝ => x) (𝓝[>] 0) (𝓝 0) :=
    tendsto_id.mono_left nhdsWithin_le_nhds
  have ts : Tendsto (fun _ : ℝ => slope s p q) (𝓝[>] 0) (𝓝 (slope s p q)) :=
    tendsto_const_nhds
  have upper : Tendsto (fun x : ℝ => slope s p q + (2*moment s p q)*x)
      (𝓝[>] 0) (𝓝 (slope s p q)) := by
    simpa using ts.add ((tendsto_const_nhds (x:=2*moment s p q)).mul tv)
  have small : ∀ᶠ t : ℝ in 𝓝[>] 0, t < 1/2 :=
    eventually_nhdsWithin_of_eventually_nhds (Iio_mem_nhds (by norm_num : (0:ℝ) < 1/2))
  apply tendsto_of_tendsto_of_tendsto_of_le_of_le' ts upper
  · filter_upwards [self_mem_nhdsWithin,small] with t ht hu
    have ht' : 0 < t := ht
    rw [le_div_iff₀ ht',mul_comm]
    exact (bounds s p q hp hq ht'.le hu.le).1
  · filter_upwards [self_mem_nhdsWithin,small] with t ht hu
    have ht' : 0 < t := ht
    rw [div_le_iff₀ ht']
    exact (bounds s p q hp hq ht'.le hu.le).2.trans_eq (by ring)

omit hp hq in
theorem strict_moment (h : slope s p q < 0) : 0 < moment s p q := by
  have hex : ∃ i ∈ s, q i / p i ≠ 1 := by
    by_contra! hn
    have he : slope s p q = 0 := by
      unfold slope
      rw [sum_eq_zero (fun i hi => sub_eq_zero.mpr (hn i hi).symm), zero_div]
    exact h.ne he
  obtain ⟨i,hi,hne⟩ := hex
  have hn : 0 < s.card := card_pos.mpr ⟨i,hi⟩
  exact div_pos (sum_pos' (fun _ _ => sq_nonneg _) ⟨i,hi,sq_pos_of_ne_zero
    (sub_ne_zero.mpr hne)⟩) (by positivity)

def limitStep := min (1/2) (-slope s p q / (4*moment s p q))

theorem guarantee (h : slope s p q < 0) :
    0 < limitStep s p q ∧ ∀ t : ℝ, 0 < t → t ≤ limitStep s p q →
      loss s p q t - loss s p q 0 ≤ t*slope s p q/2 ∧ loss s p q t < loss s p q 0 := by
  have hm := strict_moment s p q h
  have hd : 0 < 4*moment s p q := by positivity
  unfold limitStep
  refine ⟨lt_min (by norm_num) (div_pos (neg_pos.mpr h) hd), ?_⟩
  intro t ht ht'
  obtain ⟨hu,hv⟩ := le_min_iff.mp ht'
  have step := mul_le_mul_of_nonneg_left ((le_div_iff₀ hd).mp hv) ht.le
  have hb := (bounds s p q hp hq ht.le hu).2
  have hw : loss s p q t - loss s p q 0 ≤ t*slope s p q/2 := by linarith
  exact ⟨hw,sub_neg.mp (hw.trans_lt (by nlinarith [mul_neg_of_pos_of_neg ht h]))⟩

theorem descent_of_derivative {d : ℝ}
    (hd : Tendsto (fun t => (loss s p q t - loss s p q 0) / t)
      (𝓝[>] 0) (𝓝 d)) (h : d < 0) :
    ∃ δ : ℝ, 0 < δ ∧ ∀ t : ℝ, 0 < t → t ≤ δ → loss s p q t < loss s p q 0 := by
  have hneg : slope s p q < 0 :=
    (tendsto_nhds_unique (derivative s p q hp hq) hd).trans_lt h
  have hg := guarantee s p q hp hq hneg
  exact ⟨limitStep s p q,hg.1,fun t ht hu => (hg.2 t ht hu).2⟩

omit hp hq
variable [DecidableEq ι]
def protect (S : Finset ι) (c x : ι → ℝ) (i : ι) :=
  if i ∈ S then x i * ((∑ j ∈ S, c j)/(∑ j ∈ S, x j)) else c i

theorem outside (S : Finset ι) (c x b α : ι → ℝ) (i : ι) (hi : i ∉ S) (t : ℝ) :
    mix (b i + α i * c i) (b i + α i * protect S c x i) t = b i + α i * c i := by
  simp only [mix,protect,if_neg hi]
  ring

theorem preserve (S : Finset ι) (c x : ι → ℝ) (hx : ∀ i ∈ S, 0 < x i) :
    ∑ i ∈ S, protect S c x i = ∑ i ∈ S, c i := by
  rcases S.eq_empty_or_nonempty with h|h
  · simp [h]
  have hsum := sum_pos hx h
  calc
    _ = ∑ i ∈ S, x i * ((∑ j ∈ S, c j)/(∑ j ∈ S, x j)) :=
      sum_congr rfl (fun i hi => if_pos hi)
    _ = _ := by rw [← sum_mul, mul_div_cancel₀ _ hsum.ne']

theorem positive_protected (S : Finset ι) (c x : ι → ℝ)
    (hc : ∀ i, 0 < c i) (hx : ∀ i, 0 < x i) (i : ι) : 0 < protect S c x i := by
  unfold protect
  split
  next hi =>
    exact mul_pos (hx i) (div_pos (sum_pos (fun j _ => hc j) ⟨i,hi⟩)
      (sum_pos (fun j _ => hx j) ⟨i,hi⟩))
  next => exact hc i

theorem total (S : Finset ι) (h : S ⊆ s) (c x : ι → ℝ) (hx : ∀ i ∈ S, 0 < x i) :
    ∑ i ∈ s, protect S c x i = ∑ i ∈ s, c i := by
  have e : ∑ i ∈ s \ S, protect S c x i = ∑ i ∈ s \ S, c i :=
    sum_congr rfl (fun i hi => if_neg (mem_sdiff.mp hi).2)
  rw [← sum_sdiff h, ← sum_sdiff h (f:=c), e, preserve S c x hx]

end
end Risk
#print axioms Risk.scalar
#print axioms Risk.term
#print axioms Risk.moment_pos
#print axioms Risk.bounds
#print axioms Risk.derivative
#print axioms Risk.strict_moment
#print axioms Risk.guarantee
#print axioms Risk.outside
#print axioms Risk.preserve
#print axioms Risk.descent_of_derivative
#print axioms Risk.positive_protected
#print axioms Risk.total
