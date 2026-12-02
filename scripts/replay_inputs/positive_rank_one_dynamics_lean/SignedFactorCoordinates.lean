import BipartiteScoreGauge
import PositiveRankOneLogistic
import PositiveRankOneSquared

namespace KAM.SignedFactorCoordinates

open scoped BigOperators
open BipartiteScoreGauge (Connected equal_along_path)

variable {I J : Type*}

def chart {A : Type*} (sign x : A → ℝ) : A → ℝ := fun i => sign i * x i

theorem chart_involution {A : Type*} (sign x : A → ℝ) (h : ∀ i, (sign i)^2=1) :
    chart sign (chart sign x) = x := by
  funext i
  unfold chart
  calc
    sign i * (sign i * x i) = (sign i)^2*x i := by ring
    _ = x i := by rw [h, one_mul]

theorem gauge_product (u v s t : ℝ) (hs : s^2=1) (ht : t^2=1) :
    (s*t)*((s*u)*(t*v)) = u*v := by
  calc
    _ = s^2*t^2*(u*v) := by ring
    _ = _ := by rw [hs, ht, one_mul, one_mul]

theorem gauged_logistic_entry (u v s t : ℝ) (hs : s^2=1) (ht : t^2=1) :
    PositiveRankOneLogistic.loss ((s*t)*((s*u)*(t*v))) = PositiveRankOneLogistic.loss (u*v) := by
  rw [gauge_product u v s t hs ht]

theorem gauged_square_entry (u v y s t : ℝ) (hs : s^2=1) (ht : t^2=1) :
    ((s*u)*(t*v)-(s*t)*y)^2 = (u*v-y)^2 := by
  calc
    _ = (s^2*t^2)*(u*v-y)^2 := by ring
    _ = _ := by rw [hs, ht, one_mul, one_mul]

theorem gauged_ridge_coordinate (u s : ℝ) (hs : s^2=1) : (s*u)^2=u^2 := by
  rw [mul_pow, hs, one_mul]

theorem connected_positive_edge_sign (observed : I → J → Prop) (u : I → ℝ) (v : J → ℝ)
    (ur : ∀ i, u i ≠ 0) (vr : ∀ j, v j ≠ 0)
    (fit : ∀ i j, observed i j → 0 < u i*v j) (i : I) (j : J)
    (path : Connected observed (.inl i) (.inr j)) : 0 < u i*v j := by
  have contact (i' : I) (j' : J) (e : observed i' j') : (0 < u i') = (0 < v j') := by
    apply propext
    rcases mul_pos_iff.mp (fit i' j' e) with same | same
    · exact ⟨fun _ => same.2, fun _ => same.1⟩
    · exact ⟨fun h => False.elim (not_lt_of_ge same.1.le h),
             fun h => False.elim (not_lt_of_ge same.2.le h)⟩
  have same : (0 < u i) = (0 < v j) :=
    equal_along_path observed (Sum.elim (fun q => 0 < u q) (fun k => 0 < v k)) contact path
  rcases lt_or_gt_of_ne (ur i) with neg | pos
  · have no : ¬ 0 < v j := by rw [←same]; exact not_lt_of_ge neg.le
    have vneg : v j < 0 := lt_of_le_of_ne (le_of_not_gt no) (vr j)
    exact mul_pos_of_neg_of_neg neg vneg
  · exact mul_pos pos (same ▸ pos)

theorem connected_signed_label_forced (observed : I → J → Prop) (u s : I → ℝ) (v t : J → ℝ)
    (hs : ∀ i, (s i)^2=1) (ht : ∀ j, (t j)^2=1)
    (ur : ∀ i, u i ≠ 0) (vr : ∀ j, v j ≠ 0)
    (fit : ∀ i j, observed i j → 0 < (s i*t j)*(u i*v j)) (i : I) (j : J)
    (path : Connected observed (.inl i) (.inr j)) : 0 < (s i*t j)*(u i*v j) := by
  have sq (x : ℝ) (h : x^2=1) : x ≠ 0 := by
    intro e
    rw [e] at h
    norm_num at h
  have product_eq (i' : I) (j' : J) : chart s u i' * chart t v j' = (s i'*t j')*(u i'*v j') := by
    unfold chart
    ring
  rw [← product_eq i j]
  exact connected_positive_edge_sign observed (chart s u) (chart t v)
    (fun i' => mul_ne_zero (sq _ (hs i')) (ur i')) (fun j' => mul_ne_zero (sq _ (ht j')) (vr j'))
    (fun i' j' e => by rw [product_eq]; exact fit i' j' e) i j path

open PositiveRankOneSquared (curvature force)

theorem gauged_squared_row_step (edges : Finset J) (w y v t : J → ℝ) (x s η ridge : ℝ)
    (ht : ∀ j, (t j)^2=1) :
    (1-η*curvature edges w (chart t v) ridge)*(s*x) +
      η*force edges w (fun j => (s*t j)*y j) (chart t v) =
    s*((1-η*curvature edges w v ridge)*x + η*force edges w y v) := by
  have hcurv : curvature edges w (chart t v) ridge = curvature edges w v ridge := by
    unfold curvature
    congr 1
    apply Finset.sum_congr rfl
    intro j _
    rw [chart, gauged_ridge_coordinate _ _ (ht j)]
  have hforce : force edges w (fun j => (s*t j)*y j) (chart t v) = s*force edges w y v := by
    unfold force
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro j _
    calc
      w j * (s * t j * y j) * chart t v j = (t j)^2 * (s*(w j*y j*v j)) := by
        unfold chart
        ring
      _ = _ := by rw [ht, one_mul]
  rw [hcurv,hforce]
  ring

theorem signed_squared_step_equivariant [Fintype I] [Fintype J]
    (w y : I → J → ℝ) (s u : I → ℝ) (t v : J → ℝ) (η ridge : ℝ)
    (hs : ∀ i, (s i)^2=1) (ht : ∀ j, (t j)^2=1) :
    PositiveRankOneSquared.step w (fun i j => (s i*t j)*y i j) η ridge (chart s u) (chart t v) =
      (chart s (PositiveRankOneSquared.step w y η ridge u v).1,
       chart t (PositiveRankOneSquared.step w y η ridge u v).2) := by
  apply Prod.ext
  · funext i
    exact gauged_squared_row_step Finset.univ (w i) (y i) v t (u i) (s i) η ridge ht
  · funext j
    simp only [PositiveRankOneSquared.step]
    have turn : (fun i => s i*t j*y i j) = (fun i => t j*s i*y i j) := by
      funext i
      ring
    rw [turn]
    exact gauged_squared_row_step Finset.univ (fun i => w i j) (fun i => y i j) u s (v j) (t j) η ridge hs

end KAM.SignedFactorCoordinates
