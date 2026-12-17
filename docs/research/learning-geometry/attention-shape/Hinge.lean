import Transport

/-! Scalar score residual after removing its weighted linear part. -/
noncomputable section
namespace Hinge
open Real Finset Transport
variable {ι : Type} [Fintype ι]

theorem avg_add (p : Row ι) (v w : ι → ℝ) :
    avg p (fun i => v i + w i) = avg p v + avg p w := by
  simp only [avg, mul_add, sum_add_distrib]

theorem avg_scale (p : Row ι) (c : ℝ) (v : ι → ℝ) :
    avg p (fun i => c * v i) = c * avg p v := by
  unfold avg
  rw [mul_sum]
  exact sum_congr rfl (fun i _ => by ring)

theorem avg_shift (p : Row ι) (v : ι → ℝ) (c : ℝ) :
    avg p (fun i => v i + c) = avg p v + c := by rw [avg_add, avg_const]

theorem avg_mono (p : Row ι) (f g : ι → ℝ) (h : ∀ i, f i ≤ g i) : avg p f ≤ avg p g :=
  sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (h i) (p.nn i)

def hinge (x : ℝ) := max x 0

theorem hinge_sandwich (x : ℝ) : 0 ≤ x * hinge x ∧ x * hinge x ≤ x*x := by
  rcases le_total x 0 with h | h
  · rw [hinge, max_eq_right h, mul_zero]
    exact ⟨le_rfl, mul_self_nonneg _⟩
  · rw [hinge, max_eq_left h]
    exact ⟨mul_self_nonneg _, le_rfl⟩

theorem hinge_slopes {x y : ℝ} (h : x ≤ y) : 0 ≤ hinge y - hinge x ∧ hinge y - hinge x ≤ y - x := by
  unfold hinge
  rcases le_total y 0 with a | a
  · rw [max_eq_right a, max_eq_right (h.trans a), sub_self]
    exact ⟨le_rfl, sub_nonneg.mpr h⟩
  rw [max_eq_left a]
  rcases le_total x 0 with b | b
  · rw [max_eq_right b]; constructor <;> linarith
  · rw [max_eq_left b]; exact ⟨sub_nonneg.mpr h, le_rfl⟩

def along (s f : ι → ℝ) (t : ℝ) (i : ι) := s i + t * f i
def entropy (p : Row ι) := -(avg p (fun i => log (p.a i)))

variable [Nonempty ι]
def x (s : ι → ℝ) (i : ι) := s i - avg (soft s) s
def num (s : ι → ℝ) := avg (soft s) (fun i => x s i * hinge (x s i))
def den (s : ι → ℝ) := avg (soft s) (fun i => x s i * x s i)
def beta (s : ι → ℝ) := num s / den s
def g (s : ι → ℝ) (i : ι) := hinge (x s i) - beta s * x s i

theorem center (s : ι → ℝ) : avg (soft s) (x s) = 0 := by
  unfold x
  rw [avg_sub, avg_const, sub_self]

theorem x_shift (s : ι → ℝ) (c : ℝ) : x (fun i => s i + c) = x s := by
  funext i
  rw [x, x, shift, avg_shift]; ring

theorem g_shift (s : ι → ℝ) (c : ℝ) : g (fun i => s i + c) = g s := by
  funext i
  simp only [g, beta, den, num, shift, x_shift]

theorem row_shift (s : ι → ℝ) (c t : ℝ) :
    soft (along (fun i => s i + c) (g (fun i => s i + c)) t) = soft (along s (g s) t) := by
  rw [g_shift]
  have H : along (fun i => s i + c) (g s) t = (fun i => along s (g s) t i + c) := by
    funext i; unfold along; ring
  rw [H, shift]

theorem sandwich (s : ι → ℝ) : 0 ≤ num s ∧ num s ≤ den s :=
  ⟨avg_nonneg _ (fun i => (hinge_sandwich (x s i)).1), avg_mono _ _ _ (fun i => (hinge_sandwich (x s i)).2)⟩

theorem beta_valid (s : ι → ℝ) : 0 ≤ beta s ∧ beta s ≤ 1 ∧ beta s * den s = num s := by
  obtain ⟨a,b⟩ := sandwich s
  rcases (a.trans b).eq_or_lt with h | h
  · have n : num s = 0 := by linarith
    simp [beta, n]
  · exact ⟨div_nonneg a h.le, (div_le_one h).mpr b, div_mul_cancel₀ _ h.ne'⟩

theorem orthogonal (s : ι → ℝ) :
    avg (soft s) (fun i => x s i * g s i) = 0 := by
  have H (i : ι) : x s i * g s i =
      x s i * hinge (x s i) - beta s * (x s i * x s i) := by unfold g; ring
  simp only [H, avg_sub, avg_scale]
  exact sub_eq_zero.mpr (beta_valid s).2.2.symm

theorem g_lip (s : ι → ℝ) (i j : ι) (h : s i ≤ s j) :
    |g s j - g s i| ≤ s j - s i := by
  have e : x s j - x s i = s j - s i := by unfold x; ring
  have ne : 0 ≤ x s j - x s i := e.symm ▸ sub_nonneg.mpr h
  obtain ⟨d,f⟩ := hinge_slopes (sub_nonneg.mp ne)
  obtain ⟨b,c,_⟩ := beta_valid s
  rw [abs_le, g, g]
  constructor <;> linarith [mul_nonneg b ne, mul_le_mul_of_nonneg_right c ne]

theorem preserves (s : ι → ℝ) (i j : ι) {t : ℝ} (ht : |t| < 1) (h : s i < s j) :
    along s (g s) t i < along s (g s) t j := by
  have a : |t * (g s j - g s i)| < s j - s i := by
    rw [abs_mul]
    exact (mul_le_mul_of_nonneg_left (g_lip s i j h.le) (abs_nonneg t)).trans_lt
      (mul_lt_of_lt_one_left (sub_pos.mpr h) ht)
  unfold along
  linarith [(abs_lt.mp a).1]

theorem preserves_ties (s : ι → ℝ) (i j : ι) (t : ℝ) (h : s i = s j) :
    along s (g s) t i = along s (g s) t j := by simp only [along, g, x, h]

theorem perturbation (s : ι → ℝ) (t : ℝ) {D : ℝ}
    (h : ∀ i j, s j - s i ≤ D) :
    tv (soft s) (soft (along s (g s) t)) ≤ tanh ((|t| *D)/4) := by
  apply tv_soft
  intro i j
  have e : (along s (g s) t i - s i) - (along s (g s) t j - s j) =
      t * (g s i - g s j) := by unfold along; ring
  rw [e]
  apply (le_abs_self _).trans
  rw [abs_mul]
  apply mul_le_mul_of_nonneg_left _ (abs_nonneg _)
  rcases le_total (s i) (s j) with h'|h'
  · rw [abs_sub_comm]; exact (g_lip _ _ _ h').trans (h i j)
  · exact (g_lip _ _ _ h').trans (h j i)

theorem score_mass (s : ι → ℝ) (i : ι) : 0 < (soft s).a i := div_pos (exp_pos _) (z_pos _)

theorem entropy_formula (s : ι → ℝ) : entropy (soft s) = log (z s) - avg (soft s) s := by
  have he (i : ι) : log ((soft s).a i) = s i - log (z s) := by
    change log (exp (s i) / z s) = _
    rw [log_div (exp_pos _).ne' (z_pos _).ne', log_exp]
  unfold entropy
  simp only [he, avg_sub, avg_const, neg_sub]

omit [Fintype ι] [Nonempty ι] in
theorem along_zero (s f : ι → ℝ) : along s f 0 = s := by
  funext i
  simp [along]

theorem z_dx (s f : ι → ℝ) :
    HasDerivAt (fun t => z (along s f t)) (z s * avg (soft s) f) 0 := by
  have a (i : ι) : z s * ((soft s).a i * f i) = exp (s i) * f i := by
    change z s * (exp (s i) / z s * f i) = _
    rw [← mul_assoc, mul_div_cancel₀ _ (z_pos s).ne']
  rw [avg, mul_sum]
  simp only [a]
  apply HasDerivAt.fun_sum (A := fun i t => exp (along s f t i))
  intro i _
  simpa [along] using (((hasDerivAt_id' (0:ℝ)).mul_const (f i)).const_add (s i)).exp

theorem p_dx (s f : ι → ℝ) (i : ι) :
    HasDerivAt (fun t => (soft (along s f t)).a i) ((soft s).a i * (f i - avg (soft s) f)) 0 := by
  have de : HasDerivAt (fun t => exp (along s f t i)) (exp (s i) * f i) 0 := by
    simpa [along] using (((hasDerivAt_id' (0:ℝ)).mul_const (f i)).const_add (s i)).exp
  have hn : z (along s f 0) ≠ 0 := (z_pos _).ne'
  have hh := de.fun_div (z_dx s f) hn
  convert hh using 1
  rw [along_zero]
  change exp (s i) / z s * (f i - avg (soft s) f) = _
  have hp := z_pos s
  field_simp

theorem content_dx (s f v : ι → ℝ) :
    HasDerivAt (fun t => avg (soft (along s f t)) v)
      (avg (soft s) (fun i => (f i - avg (soft s) f) * v i)) 0 := by
  apply HasDerivAt.fun_sum (A := fun i t => (soft (along s f t)).a i * v i)
  intro i _
  rw [← mul_assoc]
  exact (p_dx _ _ _).mul_const _

theorem covariance (s f : ι → ℝ) : avg (soft s) (fun i => (f i - avg (soft s) f) * s i) =
    avg (soft s) (fun i => x s i * f i) := by
  have H (i : ι) : (f i - avg (soft s) f) * s i =
      x s i * f i + (avg (soft s) s * f i - avg (soft s) f * s i) := by unfold x; ring
  simp only [H, avg_add, avg_sub, avg_scale, mul_comm (avg (soft s) s) (avg (soft s) f), sub_self, add_zero]

theorem entropy_dx (s f : ι → ℝ) :
    HasDerivAt (fun t => entropy (soft (along s f t)))
      (-avg (soft s) (fun i => x s i * f i)) 0 := by
  have h := ((z_dx s f).log (z_pos (along s f 0)).ne').sub
    ((content_dx s f s).add ((hasDerivAt_id' (0:ℝ)).mul (content_dx s f f)))
  have e (t : ℝ) : entropy (soft (along s f t)) =
      log (z (along s f t)) - (avg (soft (along s f t)) s + t * avg (soft (along s f t)) f) := by
    rw [entropy_formula]
    unfold along
    rw [avg_add, avg_scale]
  simp_rw [e]
  convert h using 1
  simp only [along_zero, zero_mul, add_zero, one_mul, covariance,
    mul_div_cancel_left₀ _ (z_pos s).ne']
  ring

theorem entropy_flat (s : ι → ℝ) :
    HasDerivAt (fun t => entropy (soft (along s (g s) t))) 0 0 := by
  simpa only [orthogonal, neg_zero] using entropy_dx s (g s)

/-- Any affine function of the original scores is invisible at first order. -/
theorem affine_blind (s : ι → ℝ) (a b : ℝ) :
    HasDerivAt (fun t => avg (soft (along s (g s) t)) (fun i => a * s i + b)) 0 0 := by
  have hp := (content_dx s (g s) s).const_mul a
  have H := hp.add_const b
  simpa only [avg_add, avg_scale, avg_const, covariance, orthogonal, mul_zero] using
    (show HasDerivAt (fun t => avg (soft (along s (g s) t)) (fun i => a * s i + b))
      (a * avg (soft s) (fun i => (g s i - avg (soft s) (g s)) * s i)) 0 from by
        simp_rw [avg_add, avg_scale, avg_const]; exact H)

theorem weighted_square_zero (s v : ι → ℝ)
    (h : avg (soft s) (fun i => v i * v i) = 0) : ∀ i, v i = 0 := by
  have a := (sum_eq_zero_iff_of_nonneg (s := univ)
    (fun i _ => mul_nonneg (score_mass s i).le (mul_self_nonneg (v i)))).mp h
  intro i
  have b := (mul_eq_zero.mp (a i (mem_univ i))).resolve_left (score_mass s i).ne'
  exact (mul_eq_zero.mp b).elim id id

theorem affine_support (s : ι → ℝ) {a b : ℝ}
    (h : ∀ i, hinge (x s i) = a * x s i + b) : ∃ c, ∀ i, g s i = c := by
  by_cases hz : den s = 0
  · have hx := weighted_square_zero s (x s) hz
    refine ⟨0, fun i => ?_⟩
    simp [g, hx, hinge]
  have hh (i : ι) : x s i * hinge (x s i) = a * (x s i * x s i) + b * x s i := by
    rw [h i]; ring
  have hn : num s = a * den s := by
    simp only [num, den, hh, avg_add, avg_scale, center, mul_zero, add_zero]
  have hb : beta s = a := by rw [beta, hn, mul_div_cancel_right₀ _ hz]
  exact ⟨b, fun i => by rw [g, hb, h i]; ring⟩

theorem two_levels (s : ι → ℝ) {l u : ℝ} (h : ∀ i, s i = l ∨ s i = u) :
    ∀ t, soft (along s (g s) t) = soft s := by
  let a := l - avg (soft s) s
  let b := u - avg (soft s) s
  let m := (hinge b - hinge a)/(b-a)
  have slope : m * (b-a) = hinge b - hinge a := by
    by_cases e : b = a
    · rw [e]; ring
    · exact div_mul_cancel₀ _ (sub_ne_zero.mpr e)
  have fit (i : ι) : hinge (x s i) = m * x s i + (hinge a - m * a) := by
    rcases h i with h'|h'
    · have e : x s i = a := by unfold x; rw [h']
      rw [e]; ring
    · have e : x s i = b := by unfold x; rw [h']
      rw [e]; linarith
  obtain ⟨c, hc⟩ := affine_support s fit
  intro t
  have e : along s (g s) t = fun i => s i + t * c := by funext i; rw [along, hc]
  rw [e, shift]

/-- Distinct triplets spanning the kink cannot all lie on one affine graph. -/
theorem three_levels (s : ι → ℝ) (i j k : ι)
    (ha : x s i < 0) (hb : 0 < x s k)
    (hij : x s i < x s j) (hjk : x s j < x s k) :
    ¬ ∃ c, ∀ m, g s m = c := by
  rintro ⟨c, hc⟩
  have hi := hc i
  have hj := hc j
  have hk := hc k
  rw [g, hinge, max_eq_right ha.le] at hi
  rw [g, hinge, max_eq_left hb.le] at hk
  rcases le_total (x s j) 0 with h|h
  · rw [g, hinge, max_eq_right h] at hj
    have hz : beta s * (x s j - x s i) = 0 := by linarith
    have he := (mul_eq_zero.mp hz).resolve_right (sub_ne_zero.mpr hij.ne')
    rw [he] at hi hk
    linarith
  · rw [g, hinge, max_eq_left h] at hj
    have hz : (1 - beta s) * (x s k - x s j) = 0 := by linarith
    have he := (mul_eq_zero.mp hz).resolve_right (sub_ne_zero.mpr hjk.ne')
    rw [← sub_eq_zero.mp he] at hi hk
    linarith

def centered (s : ι → ℝ) (i : ι) := g s i - avg (soft s) (g s)
def info (s : ι → ℝ) := avg (soft s) (fun i => centered s i * centered s i)

theorem centered_mean (s : ι → ℝ) : avg (soft s) (centered s) = 0 := by
  unfold centered
  rw [avg_sub, avg_const, sub_self]

theorem info_pos (s : ι → ℝ) (h : ¬ ∃ c, ∀ i, g s i = c) : 0 < info s := by
  have hn : 0 ≤ info s := avg_nonneg _ (fun i => mul_self_nonneg _)
  apply hn.lt_of_ne
  intro e
  have he := weighted_square_zero s (centered s) e.symm
  exact h ⟨_, fun i => sub_eq_zero.mp (he i)⟩

theorem centered_orthogonal (s : ι → ℝ) :
    avg (soft s) (fun i => centered s i * x s i) = 0 := by
  have hh (i : ι) : centered s i * x s i = x s i * g s i - avg (soft s) (g s) * x s i := by
    unfold centered
    ring
  simp only [hh, avg_sub, avg_scale, orthogonal, center, mul_zero, sub_self]

/-- A nonlinear choice of content responds at exactly the row Fisher information. -/
theorem hinge_readout (s : ι → ℝ) :
    HasDerivAt (fun t => avg (soft (along s (g s) t)) (fun i => hinge (x s i))) (info s) 0 := by
  have hh (i : ι) : centered s i * hinge (x s i) =
      centered s i * centered s i + avg (soft s) (g s) * centered s i +
        beta s * (centered s i * x s i) := by
    unfold centered g
    ring
  have he : avg (soft s) (fun i => centered s i * hinge (x s i)) = info s := by
    simp only [hh, avg_add, avg_scale, centered_mean, centered_orthogonal, mul_zero, add_zero, info]
  rw [← he]
  exact content_dx s (g s) (fun i => hinge (x s i))

theorem score_dx (s : ι → ℝ) (i : ι) :
    HasDerivAt (fun t => log ((soft (along s (g s) t)).a i)) (centered s i) 0 := by
  have h := (p_dx s (g s) i).log (score_mass (along s (g s) 0) i).ne'
  rw [along_zero, mul_div_cancel_left₀ _ (score_mass s i).ne'] at h
  exact h

end Hinge
#print axioms Hinge.avg_add
#print axioms Hinge.avg_scale
#print axioms Hinge.avg_shift
#print axioms Hinge.avg_mono
#print axioms Hinge.hinge_sandwich
#print axioms Hinge.hinge_slopes
#print axioms Hinge.center
#print axioms Hinge.x_shift
#print axioms Hinge.g_shift
#print axioms Hinge.row_shift
#print axioms Hinge.sandwich
#print axioms Hinge.beta_valid
#print axioms Hinge.orthogonal
#print axioms Hinge.g_lip
#print axioms Hinge.preserves
#print axioms Hinge.preserves_ties
#print axioms Hinge.perturbation
#print axioms Hinge.score_mass
#print axioms Hinge.entropy_formula
#print axioms Hinge.along_zero
#print axioms Hinge.z_dx
#print axioms Hinge.p_dx
#print axioms Hinge.content_dx
#print axioms Hinge.covariance
#print axioms Hinge.entropy_dx
#print axioms Hinge.entropy_flat
#print axioms Hinge.affine_blind
#print axioms Hinge.weighted_square_zero
#print axioms Hinge.affine_support
#print axioms Hinge.two_levels
#print axioms Hinge.three_levels
#print axioms Hinge.centered_mean
#print axioms Hinge.info_pos
#print axioms Hinge.centered_orthogonal
#print axioms Hinge.hinge_readout
#print axioms Hinge.score_dx
