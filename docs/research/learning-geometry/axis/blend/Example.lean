import Calibration

noncomputable section
namespace Routing
namespace Example

def one : Row := ⟨1/2,9/10,by norm_num,by norm_num⟩
def two : Row := ⟨1/2,4/5,by norm_num,by norm_num⟩
def high : Weight := ⟨1,by constructor <;> norm_num⟩
def low : Weight := ⟨0,by constructor <;> norm_num⟩
def cases : Fin 2 → Row := fun i => if i = 0 then one else two
def weights : Fin 2 → Weight := fun i => if i = 0 then high else low

theorem ordered (i j : Fin 2) : 0 ≤ gap (cases i) (cases j) (weights i) (weights j) := by
  by_cases hi : i = 0 <;> by_cases hj : j = 0 <;>
    norm_num [cases, weights, hi, hj, gap, high, low, skill, one, two]

theorem distinct : 0 < gap (cases 0) (cases 1) (weights 0) (weights 1) := by
  norm_num [cases, weights, gap, high, low, skill, one, two]

theorem wins_shuffle : shuffled cases weights < assigned cases weights :=
  sorted_gain cases weights ordered 0 1 distinct

theorem mean_half : (mean weights).val = 1/2 := by
  norm_num [avg, mean, weights, high, low, Fin.sum_univ_two]

theorem loses_mean : assigned cases weights < fixed cases (mean weights) := by
  have h : score one high + score two low <
      score one (mean weights) + score two (mean weights) := by
    unfold score
    rw [← Real.log_mul (mix_pos _ _).ne' (mix_pos _ _).ne',
        ← Real.log_mul (mix_pos _ _).ne' (mix_pos _ _).ne',
        Real.log_lt_log_iff (mul_pos (mix_pos _ _) (mix_pos _ _))
          (mul_pos (mix_pos _ _) (mix_pos _ _))]
    norm_num [mix, one, two, high, low, mean_half]
  unfold assigned fixed avg
  rw [Fin.sum_univ_two, Fin.sum_univ_two]
  apply div_lt_div_of_pos_right _ (by norm_num)
  simpa [cases, weights] using h

theorem shrink_helps :
    ∃ u : Weight, 0 < u.val ∧
    fixed cases (mean weights) < assigned cases (fun i => step (mean weights) (weights i) u) :=
  monotone_viable cases weights ordered 0 1 distinct

end Example
end Routing

#print axioms Routing.Example.ordered
#print axioms Routing.Example.distinct
#print axioms Routing.Example.wins_shuffle
#print axioms Routing.Example.mean_half
#print axioms Routing.Example.loses_mean
#print axioms Routing.Example.shrink_helps
