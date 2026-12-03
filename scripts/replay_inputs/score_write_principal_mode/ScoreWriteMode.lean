import ScoreWriteGram
import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Tactic.Linarith

namespace KAM.ScoreWriteGram

open scoped BigOperators

variable {I D : Type*} [Fintype I] [Fintype D]

theorem weighted_pair_le_norm_product (p f g : I → ℝ) (hp : ∀ i, 0 ≤ p i) :
    pair p f g ≤ Real.sqrt (pair p f f) * Real.sqrt (pair p g g) := by
  rw [weighted_pair_whitening p f g hp, weighted_pair_whitening p f f hp,
    weighted_pair_whitening p g g hp]
  simp only [← pow_two]
  exact Real.sum_mul_le_sqrt_mul_sqrt Finset.univ
    (fun i => Real.sqrt (p i) * f i) (fun i => Real.sqrt (p i) * g i)

noncomputable def gramApply (p : I → ℝ) (v : I → D → ℝ) (u : D → ℝ) (j : D) : ℝ :=
  ∑ k, gram p v j k * u k

theorem rayleigh_bounds_score_to_write (p h : I → ℝ) (v : I → D → ℝ) (lam : ℝ)
    (hp : ∀ i, 0 ≤ p i) (hlam : 0 ≤ lam) (hunit : pair p h h ≤ 1)
    (envelope : ∀ u, euclidean (gramApply p v u) u ≤ lam * euclidean u u) :
    euclidean (scoreToWrite p v h) (scoreToWrite p v h) ≤ lam := by
  let u := scoreToWrite p v h
  let x := euclidean u u
  change x ≤ lam
  have hx : 0 ≤ x := Finset.sum_nonneg (fun j _ => mul_self_nonneg (u j))
  have hg : pair p (writeAdjoint v u) (writeAdjoint v u) ≤ lam * x := by
    rw [adjoint_pair_is_gram]
    exact envelope u
  have hcs := weighted_pair_le_norm_product p (writeAdjoint v u) h hp
  change _ ≤ Real.sqrt _ * Real.sqrt _ at hcs
  rw [← adjoint_identity] at hcs
  have hs : x ≤ Real.sqrt (lam * x) := calc
    _ ≤ _ := hcs
    _ ≤ Real.sqrt (lam * x) * 1 :=
      mul_le_mul (Real.sqrt_le_sqrt hg) (by simpa using Real.sqrt_le_sqrt hunit)
        (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)
    _ = _ := mul_one _
  have hsq : x ^ 2 ≤ lam * x := calc
    _ ≤ (Real.sqrt (lam * x)) ^ 2 := by gcongr
    _ = _ := Real.sq_sqrt (mul_nonneg hlam hx)
  by_contra! hgt
  exact (not_lt_of_ge hsq) (by
    simpa only [sq, mul_comm x lam] using mul_lt_mul_of_pos_left hgt (hlam.trans_lt hgt))

theorem gram_eigenvector_yields_unit_score_mode (p : I → ℝ) (v : I → D → ℝ)
    (u : D → ℝ) (lam : ℝ) (hlam : 0 < lam) (hu : euclidean u u = 1)
    (eigen : ∀ j, gramApply p v u j = lam * u j) :
    let h := fun i => writeAdjoint v u i / Real.sqrt lam
    pair p h h = 1 ∧ ∀ j, scoreToWrite p v h j = Real.sqrt lam * u j := by
  dsimp
  have hsq := Real.sq_sqrt hlam.le
  have hs0 := (Real.sqrt_pos.2 hlam).ne'
  have adjEnergy : pair p (writeAdjoint v u) (writeAdjoint v u) = lam := by
    rw [adjoint_pair_is_gram]
    change (∑ j, gramApply p v u j * u j) = _
    simp_rw [eigen, mul_assoc]
    rw [← Finset.mul_sum, ← euclidean, hu, mul_one]
  constructor
  · calc
      pair p (fun i => writeAdjoint v u i / Real.sqrt lam)
          (fun i => writeAdjoint v u i / Real.sqrt lam) =
          pair p (writeAdjoint v u) (writeAdjoint v u) / (Real.sqrt lam) ^ 2 := by
        unfold pair
        rw [Finset.sum_div]
        refine Finset.sum_congr rfl (fun i _ => ?_)
        ring
      _ = 1 := by rw [adjEnergy, hsq, div_self hlam.ne']
  · intro j
    calc
      scoreToWrite p v (fun i => writeAdjoint v u i / Real.sqrt lam) j =
          scoreToWrite p v (writeAdjoint v u) j / Real.sqrt lam := by
        unfold scoreToWrite pair
        rw [Finset.sum_div]
        refine Finset.sum_congr rfl (fun i _ => ?_)
        ring
      _ = _ := by
        rw [gram_action]
        change gramApply p v u j / Real.sqrt lam = _
        rw [eigen]
        calc
          _ = (Real.sqrt lam) ^ 2 * u j / Real.sqrt lam := by rw [hsq]
          _ = _ := by field_simp

theorem score_mode_is_centered (p : I → ℝ) (v : I → D → ℝ)
    (u : D → ℝ) (lam : ℝ) (hcenter : ∀ j, mean p (fun i => v i j) = 0) :
    mean p (fun i => writeAdjoint v u i / Real.sqrt lam) = 0 := by
  unfold mean writeAdjoint euclidean
  have within (i : I) : p i * ((∑ j, v i j * u j) / Real.sqrt lam) =
      (∑ j, p i * (v i j * u j)) / Real.sqrt lam := by rw [← Finset.mul_sum, mul_div_assoc]
  simp_rw [within, ← Finset.sum_div]
  rw [Finset.sum_comm]
  have each (j : D) : (∑ i, p i * (v i j * u j)) = 0 := by
    simp_rw [← mul_assoc]
    rw [← Finset.sum_mul, show (∑ i, p i * v i j) = 0 from hcenter j, zero_mul]
  simp only [each, Finset.sum_const_zero, zero_div]

theorem score_mode_stays_orthogonal (p g : I → ℝ) (v : I → D → ℝ)
    (u : D → ℝ) (lam : ℝ) (orth : ∀ j, pair p (fun i => v i j) g = 0) :
    pair p (fun i => writeAdjoint v u i / Real.sqrt lam) g = 0 := by
  calc
    _ = pair p (writeAdjoint v u) g / Real.sqrt lam := by
      unfold pair
      rw [Finset.sum_div]
      refine Finset.sum_congr rfl (fun i _ => ?_)
      ring
    _ = 0 := by rw [restricted_adjoint_is_orthogonal p g v u orth, zero_div]

theorem principal_score_mode_sharp (p : I → ℝ) (v : I → D → ℝ) (u : D → ℝ) (lam : ℝ)
    (hp : ∀ i, 0 ≤ p i) (hlam : 0 < lam) (hu : euclidean u u = 1)
    (eigen : ∀ j, gramApply p v u j = lam * u j)
    (envelope : ∀ w, euclidean (gramApply p v w) w ≤ lam * euclidean w w) :
    ∃ h : I → ℝ, pair p h h = 1 ∧
      euclidean (scoreToWrite p v h) (scoreToWrite p v h) = lam ∧
      ∀ g : I → ℝ, pair p g g ≤ 1 →
        euclidean (scoreToWrite p v g) (scoreToWrite p v g) ≤ lam := by
  obtain ⟨h₁, h₂⟩ := gram_eigenvector_yields_unit_score_mode p v u lam hlam hu eigen
  refine ⟨fun i => writeAdjoint v u i / Real.sqrt lam, h₁, ?_, fun g hg =>
    rayleigh_bounds_score_to_write p g v lam hp hlam.le hg envelope⟩
  simp only [euclidean, h₂]
  calc
    (∑ j, Real.sqrt lam * u j * (Real.sqrt lam * u j)) =
        ∑ j, (Real.sqrt lam) ^ 2 * (u j * u j) := by
      refine Finset.sum_congr rfl (fun i _ => ?_)
      ring
    _ = lam := by rw [← Finset.mul_sum, ← euclidean, hu, mul_one, Real.sq_sqrt hlam.le]

end KAM.ScoreWriteGram
