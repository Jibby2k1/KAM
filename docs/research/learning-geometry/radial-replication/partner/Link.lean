import Anchor

/-! Inverting the Bayes act of the half-neural, half-mixture score. -/
namespace Link
noncomputable section
open Anchor Real
variable {I : Type*} [Fintype I]
def raw (x b : ℝ) := x*(x+b)/(2*x+b)
def scale (p c : I → ℝ) := ∑ i, raw (p i) (c i)
def decode (p c : I → ℝ) (i : I) := raw (p i) (c i) / scale p c

variable {p q c : I → ℝ} {x b t : ℝ}

theorem raw_bounds (hx : 0 ≤ x) (hb : 0 ≤ b) : x/2 ≤ raw x b ∧ raw x b ≤ x := by
  rcases hx.eq_or_lt with h|h
  · simp [← h,raw]
  have d : 0 < 2*x+b := by linarith
  unfold raw
  rw [le_div_iff₀ d,div_le_iff₀ d]
  constructor <;> nlinarith [mul_nonneg hx hb]

theorem raw_root (hx : 0 ≤ x) (hb : 0 ≤ b) : raw (root x b) b = x := by
  rcases hx.eq_or_lt with h|h
  · have z := root_bounds hx hb
    rw [show root x b = 0 by linarith [z.1,z.2], ← h]
    simp [raw]
  have d : 0 < 2*root x b+b := by linarith [(root_bounds hx hb).1]
  exact (div_eq_iff d.ne').mpr (root_equation x b)

theorem root_raw (hx : 0 ≤ x) (hb : 0 ≤ b) : root (raw x b) b = x := by
  have he : x*(x+b) = raw x b*(2*x+b) := by
    rcases hx.eq_or_lt with h|h
    · simp [← h,raw]
    have d : 0 < 2*x+b := by linarith
    exact (div_mul_cancel₀ _ d.ne').symm
  have hs : 0 ≤ x - raw x b + b/2 := by linarith [(raw_bounds hx hb).2]
  have hv : (raw x b)^2 + (b/2)^2 = (x-raw x b+b/2)^2 := by nlinarith only [he]
  unfold root
  rw [hv,sqrt_sq hs]
  ring

theorem discrepancy (hx : 0 ≤ x) (hb : 0 ≤ b) :
    (5*x+b)/9 - raw x b = (x-b)^2 / (9*(2*x+b)) := by
  rcases (show 0 ≤ 2*x+b by linarith).eq_or_lt with h|h
  · rw [show x = 0 by linarith,show b = 0 by linarith]
    norm_num [raw]
  unfold raw
  generalize he : 2*x+b = d at *
  field_simp
  rw [← he]
  ring

theorem scale_discrepancy (hp : Law p) (hc : Law c) :
    2/3 - scale p c = ∑ i, (p i-c i)^2 / (9*(2*p i+c i)) := by
  have u : ∑ i, (5*p i+c i)/9 = 2/3 := by
    simp only [div_eq_mul_inv, ← Finset.sum_mul, Finset.sum_add_distrib,
      ← Finset.mul_sum, hp.total, hc.total]
    norm_num
  rw [← u,scale, ← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl (fun i _ => discrepancy (hp.nonneg i) (hc.nonneg i))

theorem scale_bounds (hp : Law p) (hc : Law c) : scale p c ∈ Set.Icc (1/2:ℝ) (2/3) := by
  constructor
  · have h := Finset.sum_le_sum (s := Finset.univ)
      (fun i _ => (raw_bounds (hp.nonneg i) (hc.nonneg i)).1)
    simp only [div_eq_mul_inv, ← Finset.sum_mul, hp.total] at h
    simpa only [scale,div_eq_mul_inv] using h
  apply sub_nonneg.mp
  rw [scale_discrepancy hp hc]
  apply Finset.sum_nonneg
  intro i _
  have x := hp.nonneg i
  have y := hc.nonneg i
  positivity

theorem positive_scale (hp : Law p) (hc : Law c) : 0 < scale p c := by
  linarith [(scale_bounds hp hc).1]

theorem decode_valid (hp : Law p) (hc : Law c) : Law (decode p c) := by
  have ht := positive_scale hp hc
  constructor
  · intro i
    exact div_nonneg ((div_nonneg (hp.nonneg i) (show (0:ℝ) ≤ 2 by norm_num)).trans
      (raw_bounds (hp.nonneg i) (hc.nonneg i)).1) ht.le
  · simp only [decode, div_eq_mul_inv, ← Finset.sum_mul]
    exact mul_inv_cancel₀ ht.ne'

theorem decode_support (hp : Law p) (hc : Law c) (i : I) :
    0 < decode p c i ↔ 0 < p i := by
  have ht := positive_scale hp hc
  unfold decode
  rw [lt_div_iff₀ ht,zero_mul]
  exact ⟨fun h => h.trans_le (raw_bounds (hp.nonneg i) (hc.nonneg i)).2,
    fun h => (half_pos h).trans_le (raw_bounds (hp.nonneg i) (hc.nonneg i)).1⟩

theorem forward_after_decode (hp : Law p) (hc : Law c) :
    solution (decode p c) c (scale p c) = p := by
  funext i
  rw [solution,decode,mul_div_cancel₀ _ (positive_scale hp hc).ne']
  exact root_raw (hp.nonneg i) (hc.nonneg i)

theorem decoded_optimum (hp : Law p) (hc : Law c) : optimal (decode p c) c p := by
  have e := forward_after_decode hp hc
  have h : mass (decode p c) c (scale p c) = 1 := by
    unfold mass
    rw [e]
    exact hp.total
  have ho := solves (decode_valid hp hc) hc (scale_bounds hp hc) h
  rw [e] at ho
  exact ho

theorem decode_after_forward (hq : Law q) (hc : Law c) (ht : 0 < t) :
    scale (solution q c t) c = t ∧ decode (solution q c t) c = q := by
  have h (i : I) : raw (solution q c t i) (c i) = t*q i :=
    raw_root (mul_nonneg ht.le (hq.nonneg i)) (hc.nonneg i)
  have he : scale (solution q c t) c = t := by
    simp only [scale,h,← Finset.mul_sum,hq.total,mul_one]
  refine ⟨he, ?_⟩
  funext i
  rw [decode,he,h,mul_div_cancel_left₀ _ ht.ne']

theorem optimal_iff (hp : Law p) (hc : Law c) (hq : Law q) :
    optimal q c p ↔ decode p c = q := by
  constructor
  · intro ho
    obtain ⟨t,ht,hm⟩ := exists_scale hq hc
    rw [(unique_optimum hq hc).unique ho (solves hq hc ht hm)]
    exact (decode_after_forward hq hc (by linarith [ht.1] : 0 < t)).2
  · intro he
    rw [← he]
    exact decoded_optimum hp hc

theorem unique_target (hp : Law p) (hc : Law c) :
    ∃! q, Law q ∧ optimal q c p :=
  ⟨decode p c, ⟨decode_valid hp hc, decoded_optimum hp hc⟩,
    fun _ h => ((optimal_iff hp hc h.1).mp h.2).symm⟩

theorem unique_report (hq : Law q) (hc : Law c) :
    ∃! p, Law p ∧ decode p c = q := by
  obtain ⟨p,hp,h⟩ := unique_optimum hq hc
  exact ⟨p, ⟨hp.1,(optimal_iff hp.1 hc hq).mp hp⟩,
    fun _ hz => h _ ((optimal_iff hz.1 hc hq).mpr hz.2)⟩

def kl (q p : I → ℝ) := ∑ i, q i*(log (q i)-log (p i))

theorem entropy_gap (q p : I → ℝ) : neural q p - neural q q = kl q p := by
  unfold kl neural
  rw [← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro i _
  ring

theorem divergence_split (q p c : I → ℝ) :
    value q c p = neural q q + (kl q p + kl q (blend c p))/2 := by
  unfold value deployed
  rw [← entropy_gap,← entropy_gap]
  ring

theorem cost_of_decoding (hp : Law p) (hc : Law c) (h : decode p c ≠ p) :
    let q := decode p c
    0 < kl q p ∧ kl q p < kl q (blend c q) - kl q (blend c p) := by
  dsimp only
  have g := tradeoff (decode_valid hp hc) hc (decoded_optimum hp hc) h
  unfold deployed at g
  rw [← entropy_gap,← entropy_gap,← entropy_gap]
  constructor <;> linarith [g.1,g.2]

theorem fixed_point (hp : Law p) (hc : Law c) (pos : ∀ i, 0 < p i) :
    decode p c = p ↔ p = c := by
  constructor
  · intro h
    have row (i : I) : p i + c i = scale p c * (2*p i+c i) := by
      have e := congrFun h i
      unfold decode raw at e
      rw [div_eq_iff (positive_scale hp hc).ne',
        div_eq_iff (show 0 < 2*p i+c i by linarith [pos i,hc.nonneg i]).ne'] at e
      apply mul_left_cancel₀ (pos i).ne'
      linarith
    have total := Finset.sum_congr (s₁ := Finset.univ) rfl (fun i _ => row i)
    simp only [Finset.sum_add_distrib, ← Finset.mul_sum,hp.total,hc.total] at total
    have hs : scale p c = 2/3 := by linarith
    funext i
    have he := row i
    rw [hs] at he
    linarith
  · rintro rfl
    have h : scale p p = 2/3 := by
      have he := scale_discrepancy hp hp
      simp at he
      linarith
    funext i
    rw [decode,h,raw]
    have hi := pos i
    have h3 : 0 < 2*p i+p i := by linarith
    field_simp
    ring

/-- Pearson chi-square divergence of p relative to a two-to-one blend. -/
def baseline (p c : I → ℝ) (i : I) := (2*p i+c i)/3

theorem baseline_valid (hp : Law p) (hc : Law c) : Law (baseline p c) := by
  constructor
  · intro i
    unfold baseline
    have a := hp.nonneg i
    have b' := hc.nonneg i
    positivity
  · simp only [baseline,div_eq_mul_inv, ← Finset.sum_mul,Finset.sum_add_distrib,
      ← Finset.mul_sum,hp.total,hc.total]
    norm_num

theorem scale_chi (hp : Law p) (hc : Law c) :
    scale p c = 2/3 - chi p (baseline p c)/3 := by
  have h : 2/3 - scale p c = chi p (baseline p c)/3 := by
    rw [scale_discrepancy hp hc]
    unfold chi
    rw [div_eq_mul_inv, Finset.sum_mul]
    apply Finset.sum_congr rfl
    intro i _
    unfold chiRow baseline
    rw [show p i - (2*p i+c i)/3 = (p i-c i)/3 by ring]
    simp only [div_eq_mul_inv, mul_inv_rev,inv_inv]
    ring
  linarith

end
end Link
#print axioms Link.raw_bounds
#print axioms Link.raw_root
#print axioms Link.root_raw
#print axioms Link.discrepancy
#print axioms Link.scale_discrepancy
#print axioms Link.scale_bounds
#print axioms Link.positive_scale
#print axioms Link.decode_valid
#print axioms Link.decode_support
#print axioms Link.forward_after_decode
#print axioms Link.decoded_optimum
#print axioms Link.decode_after_forward
#print axioms Link.optimal_iff
#print axioms Link.unique_target
#print axioms Link.unique_report
#print axioms Link.entropy_gap
#print axioms Link.divergence_split
#print axioms Link.cost_of_decoding
#print axioms Link.fixed_point
#print axioms Link.baseline_valid
#print axioms Link.scale_chi
