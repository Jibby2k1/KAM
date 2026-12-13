import Envelope

/-! A fixed-token identity and certificates for arbitrary finite logit edits. -/
namespace TokenGain
open Real ClampStability
noncomputable section

variable {I : Type*} [Fintype I]
def divergence (p q : I → ℝ) := ∑ i, p i * log (p i / q i)
def centered (p δ : I → ℝ) (y : I) := δ y - ∑ i, p i * δ i

structure Edit (p q δ : I → ℝ) (C : ℝ) : Prop where
  pp : ∀ i, 0 < p i
  pq : ∀ i, 0 < q i
  sp : ∑ i, p i = 1
  sq : ∑ i, q i = 1
  tilt : ∀ i, log (q i / p i) = δ i - C

variable {p q δ : I → ℝ} {C a b : ℝ}

theorem normalizer (h : Edit p q δ C) :
    divergence p q = C - ∑ i, p i * δ i := by
  have e : ∀ i, log (p i / q i) = C - δ i := by
    intro i
    have hi := h.tilt i
    rw [log_div (h.pq i).ne' (h.pp i).ne'] at hi
    rw [log_div (h.pp i).ne' (h.pq i).ne']
    linarith
  simp only [divergence, e, mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, h.sp, one_mul]

theorem identity (h : Edit p q δ C) (y : I) :
    (-log (p y)) - (-log (q y)) = centered p δ y - divergence p q := by
  have hi := h.tilt y
  rw [log_div (h.pq y).ne' (h.pp y).ne'] at hi
  rw [normalizer h, centered]
  linarith

theorem improves_iff (h : Edit p q δ C) (y : I) :
    -log (q y) < -log (p y) ↔ divergence p q < centered p δ y := by
  rw [← sub_pos, identity h, sub_pos]

variable [Nonempty I]

theorem actual_logits (z v : I → ℝ) :
    Edit (prob z) (prob v) (fun i => v i - z i) (log (partition v) - log (partition z)) := by
  refine ⟨prob_pos _, prob_pos _, prob_sum _, prob_sum _, ?_⟩
  intro i
  rw [log_ratio, loss_eq, loss_eq]
  ring

omit [Nonempty I] in
theorem recover {s : I → ℝ} (hs : ∀ i, 0 < s i) (hn : ∑ i, s i = 1) :
    prob (fun i => log (s i)) = s := by
  funext i
  simp only [prob, partition, exp_log (hs _), hn, div_one]

omit [Nonempty I] in
theorem log_bounds (h : Edit p q δ C) (bounds : ∀ i, a ≤ δ i ∧ δ i ≤ b) :
    ∀ i, a-C ≤ log (q i) - log (p i) ∧ log (q i) - log (p i) ≤ b-C := by
  intro i
  rw [← log_div (h.pq i).ne' (h.pp i).ne', h.tilt]
  exact ⟨sub_le_sub_right (bounds i).1 _, sub_le_sub_right (bounds i).2 _⟩

theorem envelope_bound (h : Edit p q δ C) (bounds : ∀ i, a ≤ δ i ∧ δ i ≤ b) :
    0 ≤ divergence p q ∧ divergence p q ≤ envelope (b-a) := by
  let z := fun i => log (p i)
  let v := fun i => log (q i)
  have eq : divergence p q = kl z v := by
    unfold kl z v
    rw [recover h.pp h.sp, recover h.pq h.sq]
    rfl
  rw [eq]
  have upper := kl_envelope (z := z) (v := v) (log_bounds h bounds)
  rw [show b-C-(a-C) = b-a by ring] at upper
  exact ⟨kl_nonneg _ _, by linarith [kl_nonneg v z]⟩

theorem sufficient (h : Edit p q δ C) (bounds : ∀ i, a ≤ δ i ∧ δ i ≤ b)
    (y : I) (margin : (b-a)^2 / 4 < centered p δ y) : -log (q y) < -log (p y) := by
  have d := sub_nonneg.mpr ((bounds y).1.trans (bounds y).2)
  exact (improves_iff h y).mpr (((envelope_bound h bounds).2.trans
    (envelope_le_quarter d)).trans_lt margin)

def mid (z v : I → ℝ) (i : I) := (z i + v i) / 2

theorem split_kl (z v : I → ℝ) :
    kl z v = kl z (mid z v) + kl (mid z v) v + (kl z (mid z v) + kl (mid z v) z) := by
  let m := mid z v
  have e (x y : I → ℝ) : kl x y =
      log (partition y) - log (partition x) - ∑ i, prob x i * (y i - x i) :=
    normalizer (actual_logits x y)
  have f : (∑ i, prob z i * (v i - z i)) = 2 * ∑ i, prob z i * (m i - z i) := by
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro i _
    dsimp [m, mid]
    ring
  have g : (∑ i, prob m i * (z i - m i)) = - ∑ i, prob m i * (v i - m i) := by
    rw [← Finset.sum_neg_distrib]
    apply Finset.sum_congr rfl
    intro i _
    dsimp [m, mid]
    ring
  rw [e, e, e, e, f, g]
  ring

theorem iterate (n : ℕ) {z v : I → ℝ} (h : ∀ i, a ≤ v i - z i ∧ v i - z i ≤ b) :
    kl z v ≤ (b-a)^2/8 + (b-a)^2/8/2^n := by
  induction n generalizing a b z v with
  | zero =>
    rw [pow_zero, div_one]
    linarith [kl_quarter h, kl_nonneg v z]
  | succ n ih =>
    have left : ∀ i, a/2 ≤ mid z v i - z i ∧ mid z v i - z i ≤ b/2 := by
      intro i
      unfold mid
      constructor <;> linarith [(h i).1, (h i).2]
    have right : ∀ i, a/2 ≤ v i - mid z v i ∧ v i - mid z v i ≤ b/2 := by
      intro i
      unfold mid
      constructor <;> linarith [(h i).1, (h i).2]
    rw [split_kl]
    refine le_trans (add_le_add (add_le_add (ih left) (ih right)) (kl_quarter left)) ?_
    rw [pow_succ]
    exact le_of_eq (by ring)

theorem eighth {z v : I → ℝ} (h : ∀ i, a ≤ v i - z i ∧ v i - z i ≤ b) :
    kl z v ≤ (b-a)^2/8 := by
  by_contra! hn
  have gap := sub_pos.mpr hn
  obtain ⟨n, hpow⟩ := pow_unbounded_of_one_lt ((b-a)^2/8/(kl z v - (b-a)^2/8))
    (by norm_num : (1:ℝ)<2)
  rw [div_lt_iff₀ gap, mul_comm] at hpow
  have tooSmall : (b-a)^2/8/2^n < kl z v - (b-a)^2/8 :=
    (div_lt_iff₀ (pow_pos (by norm_num : (0:ℝ)<2) n)).mpr hpow
  linarith [iterate n h]

theorem one_way_bound (h : Edit p q δ C) (bounds : ∀ i, a ≤ δ i ∧ δ i ≤ b) :
    divergence p q ≤ (b-a)^2/8 := by
  have upper := eighth (z := fun i => log (p i)) (v := fun i => log (q i)) (log_bounds h bounds)
  rw [show b-C-(a-C) = b-a by ring, kl, recover h.pp h.sp, recover h.pq h.sq] at upper
  exact upper

theorem stronger_sufficient (h : Edit p q δ C) (bounds : ∀ i, a ≤ δ i ∧ δ i ≤ b)
    (y : I) (margin : (b-a)^2 / 8 < centered p δ y) : -log (q y) < -log (p y) :=
  (improves_iff h y).mpr ((one_way_bound h bounds).trans_lt margin)

theorem eighth_optimal {k : ℝ} (hk : k < 1/8) :
    ∃ (z v : Bool → ℝ) (a b : ℝ), (∀ i, a ≤ v i - z i ∧ v i - z i ≤ b) ∧
      k * (b-a)^2 < kl z v := by
  obtain ⟨z, v, a, b, bound, large⟩ := quarter_optimal (k := 2*k) (by linarith)
  by_cases h : k * (b-a)^2 < kl z v
  · exact ⟨z, v, a, b, bound, h⟩
  · refine ⟨v, z, -b, -a, ?_, ?_⟩
    · intro i
      constructor <;> linarith [(bound i).1, (bound i).2]
    · rw [show -a - -b = b-a by ring]
      linarith

end
end TokenGain
#print axioms TokenGain.normalizer
#print axioms TokenGain.identity
#print axioms TokenGain.improves_iff
#print axioms TokenGain.actual_logits
#print axioms TokenGain.recover
#print axioms TokenGain.log_bounds
#print axioms TokenGain.envelope_bound
#print axioms TokenGain.sufficient
#print axioms TokenGain.split_kl
#print axioms TokenGain.iterate
#print axioms TokenGain.eighth
#print axioms TokenGain.one_way_bound
#print axioms TokenGain.stronger_sufficient
#print axioms TokenGain.eighth_optimal
