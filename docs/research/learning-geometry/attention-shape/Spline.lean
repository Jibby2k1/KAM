import Fisher

/-!
Piecewise-linear interpolation of finite key utilities and the resulting
span in the entropy-neutral tangent space of a fixed softmax row.
Only the first m+2 entries of each real sequence are used.
-/
noncomputable section
namespace Spline
open Transport Hinge Fisher Real Finset

def ordered (z : ℕ → ℝ) (m : ℕ) :=
  ∀ i j : ℕ, i < j → j ≤ m+1 → z i < z j

def slope (z y : ℕ → ℝ) (i : ℕ) := (y (i+1) - y i) / (z (i+1) - z i)
def jump (z y : ℕ → ℝ) (i : ℕ) := slope z y (i+1) - slope z y i
def knot (z : ℕ → ℝ) (i : ℕ) := z (i+1)
def curve (m : ℕ) (a b : ℝ) (k w : ℕ → ℝ) (t : ℝ) :=
  a * t + b + ∑ i ∈ range m, w i * hinge (t - k i)
def fit (z y : ℕ → ℝ) (m : ℕ) :=
  curve m (slope z y 0) (y 0 - slope z y 0 * z 0) (knot z) (jump z y)

theorem step (m : ℕ) (a b : ℝ) (k w : ℕ → ℝ) (t : ℝ) :
    curve (m+1) a b k w t = curve m a b k w t + w m * hinge (t - k m) := by
  rw [curve, curve, sum_range_succ, ← add_assoc]

theorem slope_exact (z y : ℕ → ℝ) (i : ℕ) (h : z i < z (i+1)) :
    slope z y i * (z (i+1) - z i) = y (i+1) - y i :=
  div_mul_cancel₀ _ (sub_ne_zero.mpr h.ne')

/-- To the right of the latest knot the fitted line has the next secant slope. -/
theorem extension (z y : ℕ → ℝ) (m : ℕ) (h : ordered z m) (t : ℝ) (ht : z m ≤ t) :
    fit z y m t = y m + slope z y m * (t - z m) := by
  induction m with
  | zero => simp [fit, curve]; ring
  | succ m ih =>
    have hm : z m < z (m+1) := h m _ (by omega) (by omega)
    have hs := slope_exact z y m hm
    have hp : ordered z m := fun i j hij hj => h i j hij (by omega)
    have he := ih hp (le_trans hm.le ht)
    have hf : fit z y (m+1) t = fit z y m t + jump z y m * hinge (t - z (m+1)) :=
      step _ _ _ _ _ _
    rw [hf, he, hinge, max_eq_left (sub_nonneg.mpr ht), jump]
    linarith

theorem interpolate (z y : ℕ → ℝ) (m : ℕ) (h : ordered z m) (j : ℕ) (hj : j ≤ m+1) :
    fit z y m (z j) = y j := by
  induction m with
  | zero =>
    rcases (show j = 0 ∨ j = 1 by omega) with rfl|rfl
    · rw [extension _ _ _ h _ le_rfl]; ring
    · have h01 := h 0 1 (by decide) le_rfl
      rw [extension _ _ _ h _ h01.le, slope_exact _ _ _ h01]
      ring
  | succ m ih =>
    rcases le_or_gt j (m+1) with ha|ha
    · have hp : ordered z m := fun i n hin hn => h i n hin (by omega)
      have le : z j ≤ z (m+1) := by
        rcases ha.eq_or_lt with e|l
        · rw [e]
        · exact (h _ _ l (by omega)).le
      have hf : fit z y (m+1) (z j) =
          fit z y m (z j) + jump z y m * hinge (z j - z (m+1)) := step _ _ _ _ _ _
      rw [hf, ih hp ha, hinge, max_eq_right (sub_nonpos.mpr le), mul_zero, add_zero]
    · have e : j = m+1+1 := by omega
      subst j
      have hs := h (m+1) (m+1+1) (by omega) le_rfl
      rw [extension _ _ _ h _ hs.le, slope_exact _ _ _ hs]
      ring

variable {ι : Type} [Fintype ι] [Nonempty ι]

def feature (s : ι → ℝ) (k : ℝ) (i : ι) := hinge (s i - k)
def bend (s : ι → ℝ) (k : ℝ) := proj s (feature s k)
def edits (s : ι → ℝ) (m : ℕ) (k w : ℕ → ℝ) (i : ι) :=
  ∑ j ∈ range m, w j * bend s (k j) i

theorem projected (s u : ι → ℝ) (i : ι) :
    proj s u i = u i - avg (soft s) u - coeff s u (x s) * x s i := by
  rw [proj, rest, coeff, ip_dc, center, mul_zero, sub_zero, dc, coeff]

theorem ip_add (s u v w : ι → ℝ) :
    ip s (fun i => u i + v i) w = ip s u w + ip s v w := by
  simp only [ip, add_mul, avg_add]

theorem proj_sum (s u v : ι → ℝ) :
    proj s (fun i => u i + v i) = fun i => proj s u i + proj s v i := by
  funext i
  rw [projected, projected, projected, avg_add, coeff, coeff, coeff, ip_add, add_div]
  ring

theorem proj_scale (s u : ι → ℝ) (a : ℝ) :
    proj s (fun i => a * u i) = fun i => a * proj s u i := by
  funext i
  rw [projected, projected, avg_scale, coeff, coeff, ip_scale]
  ring

theorem proj_linear (s : ι → ℝ) (a b : ℝ) :
    proj s (fun i => a * s i + b) = fun _ => 0 :=
  (energy_zero _ _).mp ((affine_iff _ _).mpr ⟨a,b,fun _ => rfl⟩)

/-- The entropy-neutral part of a spline depends only on the projected bends. -/
theorem proj_curve (s : ι → ℝ) (m : ℕ) (a b : ℝ) (k w : ℕ → ℝ) :
    proj s (fun i => curve m a b k w (s i)) = edits s m k w := by
  induction m with
  | zero => simpa [curve, edits] using proj_linear s a b
  | succ m ih =>
    have he : (fun i => curve (m+1) a b k w (s i)) =
        fun i => curve m a b k w (s i) + w m * feature s (k m) i :=
      funext (fun _ => step _ _ _ _ _ _)
    rw [he, proj_sum, ih, proj_scale]
    funext i
    simp only [edits, sum_range_succ, bend]

theorem edits_ortho (s : ι → ℝ) (m : ℕ) (k w : ℕ → ℝ) :
    ortho s (edits s m k w) := by
  rw [← proj_curve s m 0 0]
  exact proj_ortho _ _

omit [Fintype ι] [Nonempty ι] in
theorem represent (s u : ι → ℝ) (z y : ℕ → ℝ) (m : ℕ) (h : ordered z m)
    (cover : ∀ i, ∃ j ≤ m+1, s i = z j ∧ u i = y j) :
    u = fun i => fit z y m (s i) := by
  funext i
  obtain ⟨j,hj,hs,hu⟩ := cover i
  rw [hs, hu, interpolate _ _ _ h _ hj]

theorem span (s u : ι → ℝ) (z y : ℕ → ℝ) (m : ℕ) (h : ordered z m)
    (cover : ∀ i, ∃ j ≤ m+1, s i = z j ∧ u i = y j) :
    proj s u = edits s m (knot z) (jump z y) := by
  rw [represent _ _ _ _ _ h cover]
  exact proj_curve _ _ _ _ _ _

theorem span_unit (s u : ι → ℝ) (z y : ℕ → ℝ) (m : ℕ) (h : ordered z m)
    (cover : ∀ i, ∃ j ≤ m+1, s i = z j ∧ u i = y j) :
    unit s (proj s u) =
      edits s m (knot z) (fun i => (size s (proj s u))⁻¹ * jump z y i) := by
  funext i
  rw [unit, span _ _ _ _ _ h cover]
  simp only [edits, mul_sum, mul_assoc]

theorem captures (s u : ι → ℝ) (z y : ℕ → ℝ) (m : ℕ) (h : ordered z m)
    (cover : ∀ i, ∃ j ≤ m+1, s i = z j ∧ u i = y j)
    (L : (ι → ℝ) → ℝ) (D : (ι → ℝ) →L[ℝ] ℝ)
    (hd : HasFDerivAt L D (soft s).a) (hu : ∀ v, D v = ∑ i, u i * v i) :
    ∃ w, let f := edits s m (knot z) w
         HasDerivAt (fun t => entropy (soft (along s f t))) 0 0 ∧
         energy s (dc s f) ≤ 1 ∧ HasDerivAt (L ∘ path s f) (size s (proj s u)) 0 := by
  have he := downstream_sharp s u L D hd hu
  rw [span_unit _ _ _ _ _ h cover] at he
  exact ⟨_,he⟩

/-- A knot at an endpoint does not bend the curve inside that interval. -/
theorem straight (l r : ℝ) (m : ℕ) (a b : ℝ) (k w : ℕ → ℝ)
    (gap : ∀ n < m, k n ≤ l ∨ r ≤ k n) :
    ∃ A B : ℝ, ∀ t, l ≤ t → t ≤ r → curve m a b k w t = A * t + B := by
  induction m with
  | zero => exact ⟨a,b, fun t _ _ => by simp [curve]⟩
  | succ m ih =>
    obtain ⟨A,B,h⟩ := ih (fun n hn => gap n (by omega))
    rcases gap m (by omega) with h'|h'
    · refine ⟨A+w m,B-w m*k m, fun t ht hr => ?_⟩
      rw [step,h t ht hr,hinge,max_eq_left (sub_nonneg.mpr (h'.trans ht))]
      ring
    · refine ⟨A,B, fun t ht hr => ?_⟩
      rw [step,h t ht hr,hinge,max_eq_right (sub_nonpos.mpr (hr.trans h')),mul_zero,add_zero]

def contrast (s : ι → ℝ) (i j k : ι) (v : ι → ℝ) :=
  (s k - s i) * v j - (s k - s j) * v i - (s j - s i) * v k

/-- Subtracting an affine function leaves the local shape contrast unchanged. -/
theorem contrast_proj (s v : ι → ℝ) (i j k : ι) :
    contrast s i j k (proj s v) = contrast s i j k v := by
  unfold contrast
  rw [projected, projected, projected, x, x, x]
  ring

theorem gap_zero (s : ι → ℝ) (i j k : ι) (hij : s i < s j) (hjk : s j < s k)
    (m : ℕ) (knots w : ℕ → ℝ) (gap : ∀ n < m, knots n ≤ s i ∨ s k ≤ knots n) :
    contrast s i j k (edits s m knots w) = 0 := by
  obtain ⟨A,B,h⟩ := straight (s i) (s k) m 0 0 knots w gap
  rw [← proj_curve s m 0 0, contrast_proj, contrast, h _ hij.le hjk.le,
    h _ le_rfl (hij.trans hjk).le, h _ (hij.trans hjk).le le_rfl]
  ring

def atom (s : ι → ℝ) (i : ι) (j : ι) :=
  open scoped Classical in if j = i then ((soft s).a i)⁻¹ else 0

def dual (s : ι → ℝ) (i j k : ι) (n : ι) :=
  (s k - s i) * atom s j n - (s k - s j) * atom s i n - (s j - s i) * atom s k n

theorem atom_ip (s v : ι → ℝ) (i : ι) : ip s (atom s i) v = v i := by
  classical
  simp only [ip, avg, atom, ite_mul, zero_mul, mul_ite, mul_zero,
    sum_ite_eq', mem_univ, ite_true]
  rw [← mul_assoc, mul_inv_cancel₀ (score_mass s i).ne', one_mul]

theorem dual_ip (s v : ι → ℝ) (i j k : ι) : ip s (dual s i j k) v = contrast s i j k v := by
  unfold dual
  rw [ip_sub, ip_sub, ip_scale, ip_scale, ip_scale, atom_ip, atom_ip, atom_ip, contrast]

theorem dual_ortho (s : ι → ℝ) (i j k : ι) : ortho s (dual s i j k) := by
  constructor
  · have h := dual_ip s (fun _ => 1) i j k
    rw [ip_comm, ip_const, one_mul, contrast] at h
    linarith
  · rw [dual_ip, contrast, x, x, x]
    ring

theorem dual_energy (s : ι → ℝ) (i j k : ι) (hij : s i < s j) (hjk : s j < s k) :
    energy s (dual s i j k) =
      (s k - s i)^2 / (soft s).a j + (s k - s j)^2 / (soft s).a i +
        (s j - s i)^2 / (soft s).a k := by
  have ij : i ≠ j := fun he => hij.ne (congrArg s he)
  have jk : j ≠ k := fun he => hjk.ne (congrArg s he)
  have ik : i ≠ k := fun he => (hij.trans hjk).ne (congrArg s he)
  rw [energy, dual_ip, contrast]
  simp only [dual, atom, ij, ij.symm, ik, ik.symm, jk, jk.symm,
    ite_true, ite_false, mul_zero, sub_zero, zero_sub]
  ring

theorem dual_live (s : ι → ℝ) (i j k : ι) (hij : s i < s j) (hjk : s j < s k) :
    0 < energy s (dual s i j k) := by
  rw [dual_energy _ _ _ _ hij hjk]
  have hp := score_mass s i
  have hq := score_mass s j
  have hr := score_mass s k
  have hg : 0 < s k - s i := sub_pos.mpr (hij.trans hjk)
  positivity

/-- Any fit with no knot strictly inside the triple has an irreducible cost. -/
theorem gap_floor (s u : ι → ℝ) (i j k : ι) (hij : s i < s j) (hjk : s j < s k)
    (m : ℕ) (knots w : ℕ → ℝ) (gap : ∀ n < m, knots n ≤ s i ∨ s k ≤ knots n) :
    contrast s i j k u ^ 2 / energy s (dual s i j k) ≤
      energy s (fun n => proj s u n - edits s m knots w n) := by
  let e := fun n => proj s u n - edits s m knots w n
  have he : ip s e (dual s i j k) = contrast s i j k u := by
    unfold e
    rw [ip_sub, ip_comm s (proj s u), ip_comm s (edits s m knots w), dual_ip, dual_ip,
      contrast_proj, gap_zero _ _ _ _ hij hjk _ _ _ gap, sub_zero]
  rw [← he]
  exact (div_le_iff₀ (dual_live _ _ _ _ hij hjk)).mpr (cauchy _ _ _)

/-- The lower bound is attained for the contrast utility itself at the zero edit. -/
theorem gap_blind (s : ι → ℝ) (i j k : ι) (hij : s i < s j) (hjk : s j < s k)
    (m : ℕ) (knots : ℕ → ℝ) (gap : ∀ n < m, knots n ≤ s i ∨ s k ≤ knots n) :
    let u := dual s i j k
    0 < energy s (proj s u) ∧ (∀ w, ip s u (edits s m knots w) = 0) ∧
      contrast s i j k u ^ 2 / energy s u = energy s (proj s u) := by
  dsimp only
  rw [proj_fixed _ _ (dual_ortho _ _ _ _)]
  have hp := dual_live s i j k hij hjk
  refine ⟨hp, fun w => ?_, ?_⟩
  · rw [dual_ip, gap_zero _ _ _ _ hij hjk _ _ _ gap]
  · rw [← dual_ip, ← energy, sq, mul_div_cancel_right₀ _ hp.ne']

/-- General contrast inequality for an arbitrary approximant, including one with a knot. -/
theorem contrast_floor (s u v : ι → ℝ) (i j k : ι) :
    (contrast s i j k u - contrast s i j k v)^2 ≤
      energy s (fun n => proj s u n - v n) * energy s (dual s i j k) := by
  have h := cauchy s (fun n => proj s u n - v n) (dual s i j k)
  rw [ip_sub, ip_comm s (proj s u), ip_comm s v, dual_ip, dual_ip, contrast_proj] at h
  exact h

theorem contrast_edits (s : ι → ℝ) (i j k : ι) (m : ℕ) (knots w : ℕ → ℝ) :
    contrast s i j k (edits s m knots w) =
      ∑ n ∈ range m, w n * contrast s i j k (feature s (knots n)) := by
  unfold contrast edits
  rw [mul_sum, mul_sum, mul_sum, ← sum_sub_distrib, ← sum_sub_distrib]
  apply sum_congr rfl
  intro n _
  have he := contrast_proj s (feature s (knots n)) i j k
  change contrast s i j k (bend s (knots n)) = _ at he
  unfold contrast at he
  rw [← he]
  ring

omit [Fintype ι] [Nonempty ι] in
theorem outside (s : ι → ℝ) (i j k : ι) (hij : s i < s j) (hjk : s j < s k)
    (q : ℝ) (h : q ≤ s i ∨ s k ≤ q) : contrast s i j k (feature s q) = 0 := by
  unfold contrast feature hinge
  rcases h with hl|hr
  · rw [max_eq_left (sub_nonneg.mpr (hl.trans hij.le)), max_eq_left (sub_nonneg.mpr hl),
      max_eq_left (sub_nonneg.mpr (hl.trans (hij.trans hjk).le))]
    ring
  · rw [max_eq_right (sub_nonpos.mpr (hjk.le.trans hr)),
      max_eq_right (sub_nonpos.mpr ((hij.trans hjk).le.trans hr)),
      max_eq_right (sub_nonpos.mpr hr)]
    ring

/-- The isolated middle coefficient is identifiable after projection. -/
theorem isolated (s : ι → ℝ) (i j k : ι) (hij : s i < s j) (hjk : s j < s k)
    (m : ℕ) (knots w : ℕ → ℝ) (l : ℕ) (hl : l < m) (hk : knots l = s j)
    (gap : ∀ n < m, n ≠ l → knots n ≤ s i ∨ s k ≤ knots n) :
    contrast s i j k (edits s m knots w) = -((s j - s i)*(s k - s j))*w l := by
  rw [contrast_edits, sum_eq_single_of_mem l (mem_range.mpr hl)]
  · rw [hk]
    unfold contrast feature hinge
    rw [sub_self, max_self, max_eq_right (sub_nonpos.mpr hij.le),
      max_eq_left (sub_nonneg.mpr hjk.le)]
    ring
  · intro n hn hnl
    rw [outside s i j k hij hjk _ (gap n (mem_range.mp hn) hnl), mul_zero]

/-- Every interior knot on a grid of distinct levels has a unique coefficient. -/
theorem independent (s : ι → ℝ) (z : ℕ → ℝ) (m : ℕ) (h : ordered z m)
    (hits : ∀ l ≤ m+1, ∃ i, s i = z l) (w v : ℕ → ℝ)
    (he : edits s m (knot z) w = edits s m (knot z) v) :
    ∀ l < m, w l = v l := by
  intro l hl
  obtain ⟨i,hi⟩ := hits l (by omega)
  obtain ⟨j,hj⟩ := hits (l+1) (by omega)
  obtain ⟨k,hk⟩ := hits (l+2) (by omega)
  have hij : s i < s j := by rw [hi,hj]; exact h _ _ (by omega) (by omega)
  have hjk : s j < s k := by rw [hj,hk]; exact h _ _ (by omega) (by omega)
  have gap : ∀ n < m, n ≠ l → knot z n ≤ s i ∨ s k ≤ knot z n := by
    intro n hn hn'
    rw [knot,hi,hk]
    rcases lt_or_gt_of_ne hn' with lt|gt
    · left
      rcases (show n+1 ≤ l by omega).eq_or_lt with e|e
      · rw [e]
      · exact (h _ _ e (by omega)).le
    · right
      rcases (show l+2 ≤ n+1 by omega).eq_or_lt with e|e
      · rw [e]
      · exact (h _ _ e (by omega)).le
  have hw := isolated s i j k hij hjk m (knot z) w l hl hj.symm gap
  rw [he, isolated s i j k hij hjk m (knot z) v l hl hj.symm gap] at hw
  exact (mul_left_cancel₀ (neg_ne_zero.mpr (mul_ne_zero (sub_pos.mpr hij).ne'
    (sub_pos.mpr hjk).ne')) hw).symm

/-- A close triple with midpoint utility one and endpoints zero needs a large coefficient. -/
theorem spike (s u : ι → ℝ) (i j k : ι) (ε : ℝ) (hp : 0 < ε)
    (hi : s j - s i = ε) (hk : s k - s j = ε) (ui : u i = 0) (uj : u j = 1) (uk : u k = 0)
    (m : ℕ) (knots w : ℕ → ℝ) (l : ℕ) (hl : l < m) (mid : knots l = s j)
    (gap : ∀ n < m, n ≠ l → knots n ≤ s i ∨ s k ≤ knots n)
    (hit : proj s u = edits s m knots w) : w l = -2 / ε := by
  have hij : s i < s j := by linarith
  have hjk : s j < s k := by linarith
  have he : contrast s i j k u = 2 * ε := by rw [contrast,ui,uj,uk]; linarith
  rw [← contrast_proj, hit, isolated s i j k hij hjk m knots w l hl mid gap, hi, hk] at he
  apply (eq_div_iff hp.ne').mpr
  apply mul_left_cancel₀ hp.ne'
  linarith

/-- The coefficient blow-up cannot be evaded by a uniformly accurate bounded fit. -/
theorem spike_floor (s u : ι → ℝ) (i j k : ι) (ε : ℝ) (hp : 0 < ε)
    (hi : s j - s i = ε) (hk : s k - s j = ε) (ui : u i = 0) (uj : u j = 1) (uk : u k = 0)
    (m : ℕ) (knots w : ℕ → ℝ) (l : ℕ) (hl : l < m) (mid : knots l = s j)
    (gap : ∀ n < m, n ≠ l → knots n ≤ s i ∨ s k ≤ knots n)
    (bound : ε * |w l| ≤ 1) (pi : 1/6 ≤ (soft s).a i)
    (pj : 1/6 ≤ (soft s).a j) (pk : 1/6 ≤ (soft s).a k) :
    1/36 ≤ energy s (fun n => proj s u n - edits s m knots w n) := by
  have hij : s i < s j := by linarith
  have hjk : s j < s k := by linarith
  have he : contrast s i j k u = 2 * ε := by rw [contrast,ui,uj,uk]; linarith
  have hb : -1 ≤ ε * w l := by
    have ha := mul_le_mul_of_nonneg_left (neg_le_abs (w l)) hp.le
    linarith
  have hc := contrast_floor s u (edits s m knots w) i j k
  rw [he,isolated s i j k hij hjk m knots w l hl mid gap,hi,hk] at hc
  have low : ε ≤ 2*ε - -(ε*ε)*w l := by
    have h := mul_le_mul_of_nonneg_left hb hp.le
    linarith
  have key : ∀ p : ℝ, 1/6 ≤ p → ε^2 / p ≤ 6 * ε^2 := by
    intro p ph
    have pp : 0 < p := by linarith
    apply (div_le_iff₀ pp).mpr
    have h := mul_le_mul_of_nonneg_left ph (sq_nonneg ε)
    linarith
  have du : energy s (dual s i j k) ≤ 36 * ε^2 := by
    rw [dual_energy _ _ _ _ hij hjk, hi, hk, show s k - s i = 2*ε by linarith,
      mul_pow, mul_div_assoc]
    linarith [key _ pi, key _ pj, key _ pk]
  let e := fun n => proj s u n - edits s m knots w n
  have chain := ((sq_le_sq₀ hp.le (hp.le.trans low)).mpr low).trans
    (hc.trans (mul_le_mul_of_nonneg_left du (energy_nonneg s e)))
  apply (mul_le_mul_iff_left₀ (show 0 < ε^2 by positivity)).mp
  change (1/36) * ε^2 ≤ energy s e * ε^2
  linarith

/-- All three weights are safely bounded away from zero as the scores merge. -/
theorem triple_mass (s : Fin 3 → ℝ) (h : ∀ i, 0 ≤ s i ∧ s i ≤ log 2) (j : Fin 3) :
    1/6 ≤ (soft s).a j := by
  have hb (i : Fin 3) : exp (s i) ≤ 2 := by
    have e := exp_le_exp.mpr (h i).2
    rw [exp_log (by norm_num : (0:ℝ) < 2)] at e
    exact e
  have hl : 1 ≤ exp (s j) := by simpa only [exp_zero] using exp_le_exp.mpr (h j).1
  apply (le_div_iff₀ (z_pos s)).mpr
  rw [z, Fin.sum_univ_three]
  linarith [hb 0, hb 1, hb 2]

/-- A single score level with a common utility has no neutral gradient to explain. -/
theorem constant_case (s u : ι → ℝ) (c : ℝ) (h : ∀ i, u i = c) :
    proj s u = fun _ => 0 :=
  (energy_zero _ _).mp ((affine_iff _ _).mpr ⟨0,c,fun i => by rw [h,zero_mul,zero_add]⟩)

/- Exact representation forces identical utility at every score tie. -/
omit [Fintype ι] [Nonempty ι] in
theorem tie_limit (s u : ι → ℝ) (m : ℕ) (a b : ℝ) (knots w : ℕ → ℝ)
    (h : ∀ i, u i = curve m a b knots w (s i)) (i j : ι) (tie : s i = s j) :
    u i = u j := by rw [h i,h j,tie]


theorem tie_projected (s u : ι → ℝ) (m : ℕ) (knots w : ℕ → ℝ)
    (fit : proj s u = edits s m knots w) (i j : ι) (tie : s i = s j) :
    u i = u j := by
  have hi := congrFun fit i
  have hj := congrFun fit j
  have he : edits s m knots w i = edits s m knots w j := by
    unfold edits
    apply sum_congr rfl
    intro n _
    rw [bend, projected, projected, x, x, feature, feature, tie]
  rw [projected, x, tie] at hi
  rw [projected, x] at hj
  linarith


/-- A dual certificate on the four distinct scores of Fisher.four_miss. -/
def witness (i : Fin 4) : ℝ :=
  if i.val = 0 then 52 else if i.val = 1 then -28 else if i.val = 2 then -11 else 6

theorem witness_avg (v : Fin 4 → ℝ) :
    ip fourScore witness v = (52*v 0 - 56*v 1 - 44*v 2 + 48*v 3)/15 := by
  have y0 : witness 0 = 52 := by rfl
  have y1 : witness 1 = -28 := by rfl
  have y2 : witness 2 = -11 := by rfl
  have y3 : witness 3 = 6 := by rfl
  rw [ip, four_avg, y0, y1, y2, y3]
  ring

theorem utility_avg (v : Fin 4 → ℝ) :
    ip fourScore fourUtility v = (v 0 - 2*v 1 + v 2)/15 := by
  have y0 : fourUtility 0 = 1 := by rfl
  have y1 : fourUtility 1 = -1 := by rfl
  have y2 : fourUtility 2 = 1/4 := by rfl
  have y3 : fourUtility 3 = 0 := by rfl
  rw [ip, four_avg, y0, y1, y2, y3]
  ring

theorem witness_energy : energy fourScore witness = 5044/15 := by
  have y0 : witness 0 = 52 := by rfl
  have y1 : witness 1 = -28 := by rfl
  have y2 : witness 2 = -11 := by rfl
  have y3 : witness 3 = 6 := by rfl
  rw [energy, witness_avg, y0, y1, y2, y3]
  norm_num

/-- The certificate applies to any direction with both second differences nonnegative. -/
theorem convex_limit (v : Fin 4 → ℝ)
    (h₁ : 0 ≤ v 0 - 2*v 1 + v 2) (h₂ : 0 ≤ v 1 - 2*v 2 + v 3) :
    fraction fourScore fourUtility v ≤ 97/169 := by
  have hl : 0 ≤ ip fourScore fourUtility v := by rw [utility_avg]; linarith
  have hw : 52 * ip fourScore fourUtility v ≤ ip fourScore witness v := by
    rw [witness_avg, utility_avg]
    linarith
  have hs := (sq_le_sq₀ (mul_nonneg (by norm_num : (0:ℝ) ≤ 52) hl)
    ((mul_nonneg (by norm_num : (0:ℝ) ≤ 52) hl).trans hw)).mpr hw
  have hc := hs.trans (cauchy _ _ _)
  rw [witness_energy, mul_pow] at hc
  rw [fraction, four_miss.1, captured]
  rcases (energy_nonneg fourScore v).eq_or_lt with hz|hp
  · rw [← hz, div_zero, zero_div]; norm_num
  rw [div_le_iff₀ (by norm_num : (0:ℝ) < 13/60), div_le_iff₀ hp]
  linarith

theorem hinge_convex (a b c : ℝ) (h : a+c = 2*b) :
    0 ≤ hinge a - 2 * hinge b + hinge c := by
  unfold hinge
  have ha := le_max_left a 0
  have hc := le_max_left c 0
  have ha' := le_max_right a 0
  have hc' := le_max_right c 0
  rcases le_total b 0 with l | r
  · rw [max_eq_right l]; linarith
  · rw [max_eq_left r]; linarith

theorem projected_convex (v : Fin 4 → ℝ) (i j k : Fin 4)
    (h : fourScore i + fourScore k = 2 * fourScore j)
    (hc : 0 ≤ v i - 2*v j + v k) :
    0 ≤ proj fourScore v i - 2*proj fourScore v j + proj fourScore v k := by
  have hx : x fourScore i + x fourScore k = 2 * x fourScore j := by
    rw [x,x,x]; linarith
  rw [projected,projected,projected]
  linarith [congrArg (fun z => coeff fourScore v (x fourScore) * z) hx]

/-- The location of a single knot can be chosen after seeing the utility. -/
theorem one_bend_limit (t : ℝ) :
    fraction fourScore fourUtility (bend fourScore t) ≤ 97/169 := by
  apply convex_limit
  · apply projected_convex
    · norm_num [fourScore]
    · apply hinge_convex
      norm_num [fourScore]; ring
  · apply projected_convex
    · norm_num [fourScore]; ring
    · apply hinge_convex
      norm_num [fourScore]; ring


theorem witness_neutral : ortho fourScore witness := by
  have h := witness_avg (fun _ => 1)
  rw [ip_comm, ip_const, one_mul] at h
  constructor
  · linarith
  · rw [witness_avg, x, x, x, x]
    norm_num [fourScore]
    ring

theorem first_bend :
    bend fourScore (log 2) = fun i => (log 2 / 97) * witness i := by
  have hp : 0 < log 2 := log_pos (by norm_num)
  have he : feature fourScore (log 2) = fun i =>
      (log 2/97)*witness i + ((80/97)*fourScore i + (-52/97)*log 2) := by
    funext i
    have y0 : witness 0 = 52 := by rfl
    have y1 : witness 1 = -28 := by rfl
    have y2 : witness 2 = -11 := by rfl
    have y3 : witness 3 = 6 := by rfl
    rcases (show i = 0 ∨ i = 1 ∨ i = 2 ∨ i = 3 by omega) with rfl|rfl|rfl|rfl
    · rw [feature, hinge, y0]
      norm_num [fourScore]
      rw [max_eq_right (by linarith : -log 2 ≤ 0)]; ring
    · rw [feature, hinge, y1]
      norm_num [fourScore]
      ring
    · rw [feature, hinge, y2]
      norm_num [fourScore]
      rw [max_eq_left (by linarith : 0 ≤ 2 * log 2 - log 2)]; ring
    · rw [feature, hinge, y3]
      norm_num [fourScore]
      rw [max_eq_left (by linarith : 0 ≤ 3 * log 2 - log 2)]; ring
  rw [bend, he, proj_sum, proj_scale, proj_fixed _ _ witness_neutral, proj_linear]
  simp

theorem one_bend_sharp :
    fraction fourScore fourUtility (bend fourScore (log 2)) = 97/169 := by
  have hp : 0 < log 2 := log_pos (by norm_num)
  have hw : ip fourScore fourUtility witness = 97/15 := by
    have y0 : witness 0 = 52 := by rfl
    have y1 : witness 1 = -28 := by rfl
    have y2 : witness 2 = -11 := by rfl
    rw [utility_avg, y0, y1, y2]
    norm_num
  rw [fraction, captured, four_miss.1, first_bend, ip_comm, ip_scale, ip_comm, hw]
  unfold energy
  rw [ip_scale, ip_comm, ip_scale, ← energy, witness_energy]
  field_simp
  ring

def grid (j : ℕ) : ℝ := j * log 2

theorem two_bends :
    ∃ w, proj fourScore fourUtility = edits fourScore 2 (knot grid) w ∧
      knot grid 0 = log 2 ∧ knot grid 1 = 2 * log 2 := by
  let y : ℕ → ℝ := fun j => if j = 0 then 1 else if j = 1 then -1 else
    if j = 2 then 1/4 else 0
  have hg : ordered grid 2 := by
    intro i j h _
    exact mul_lt_mul_of_pos_right (by exact_mod_cast h) (log_pos (by norm_num : (1:ℝ)<2))
  have hc : ∀ i, ∃ j ≤ 2+1, fourScore i = grid j ∧ fourUtility i = y j := by
    intro i
    exact ⟨i.val, by omega, rfl, rfl⟩
  refine ⟨jump grid y, span _ _ _ _ _ hg hc, ?_, ?_⟩ <;> norm_num [knot, grid]

end Spline
#print axioms Spline.step
#print axioms Spline.slope_exact
#print axioms Spline.extension
#print axioms Spline.interpolate
#print axioms Spline.projected
#print axioms Spline.ip_add
#print axioms Spline.proj_sum
#print axioms Spline.proj_scale
#print axioms Spline.proj_linear
#print axioms Spline.proj_curve
#print axioms Spline.edits_ortho
#print axioms Spline.represent
#print axioms Spline.span
#print axioms Spline.span_unit
#print axioms Spline.captures
#print axioms Spline.straight
#print axioms Spline.contrast_proj
#print axioms Spline.gap_zero
#print axioms Spline.atom_ip
#print axioms Spline.dual_ip
#print axioms Spline.dual_ortho
#print axioms Spline.dual_energy
#print axioms Spline.dual_live
#print axioms Spline.gap_floor
#print axioms Spline.gap_blind
#print axioms Spline.contrast_floor
#print axioms Spline.contrast_edits
#print axioms Spline.outside
#print axioms Spline.isolated
#print axioms Spline.independent
#print axioms Spline.spike
#print axioms Spline.spike_floor
#print axioms Spline.triple_mass
#print axioms Spline.constant_case
#print axioms Spline.tie_limit
#print axioms Spline.tie_projected
#print axioms Spline.witness_avg
#print axioms Spline.utility_avg
#print axioms Spline.witness_energy
#print axioms Spline.convex_limit
#print axioms Spline.hinge_convex
#print axioms Spline.projected_convex
#print axioms Spline.one_bend_limit
#print axioms Spline.witness_neutral
#print axioms Spline.first_bend
#print axioms Spline.one_bend_sharp
#print axioms Spline.two_bends
