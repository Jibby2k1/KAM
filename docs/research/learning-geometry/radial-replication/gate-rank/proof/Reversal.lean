import Rank
import Slack

/-! Loss reversals with changing leading sets, including ties and weighted panels. -/
namespace Reversal
noncomputable section
open Real Finset TokenRank RankSlack

variable {V : Type*} [Fintype V] [LinearOrder V]
def orderCost (p : V → ℝ) (y : V) := log (TokenRank.rank p y : ℝ)
def concentration (p : V → ℝ) (y : V) := withinHead p (leading p y) y
def missing (p : V → ℝ) (y : V) := outside p (leading p y)
def loss (p : V → ℝ) (y : V) := -log (p y)

variable {p q : V → ℝ} {y : V}

theorem leading_facts (p : V → ℝ) (y : V) :
    y ∈ leading p y ∧ ∀ i ∈ leading p y, p y ≤ p i := by
  refine ⟨by simp [leading], ?_⟩
  intro i hi
  rcases (mem_filter.mp hi).2 with h|h
  · exact h.le
  · exact h.1.le

theorem actual_split (hp : 0 < p y) :
    loss p y = orderCost p y + concentration p y + missing p y := by
  obtain ⟨hm,hl⟩ := leading_facts p y
  unfold loss orderCost concentration missing TokenRank.rank
  rw [split_loss hm hp hl]
  ring

theorem terms_nonneg (law : Law p) (hp : 0 < p y) :
    0 ≤ concentration p y ∧ 0 ≤ missing p y := by
  obtain ⟨hm,hl⟩ := leading_facts p y
  exact (slack_nonnegative law hm hp hl).symm

theorem order_iff (p q : V → ℝ) (y : V) :
    orderCost q y < orderCost p y ↔ TokenRank.rank q y < TokenRank.rank p y := by
  unfold orderCost
  rw [Real.log_lt_log_iff (Nat.cast_pos.mpr (rank_pos q y)) (Nat.cast_pos.mpr (rank_pos p y))]
  exact Nat.cast_lt

theorem threshold (hp : 0 < p y) (hq : 0 < q y) :
    loss p y < loss q y ↔ orderCost p y - orderCost q y <
      (concentration q y - concentration p y) + (missing q y - missing p y) := by
  rw [actual_split hp,actual_split hq]
  constructor <;> intro h <;> linarith

theorem reversal (hp : 0 < p y) (hq : 0 < q y) :
    (orderCost q y < orderCost p y ∧ loss p y < loss q y) ↔
      (TokenRank.rank q y < TokenRank.rank p y ∧ q y < p y) := by
  rw [order_iff, loss, loss, neg_lt_neg_iff, Real.log_lt_log_iff hq hp]

theorem must_rise (hp : 0 < p y) (hq : 0 < q y) (hr : orderCost q y < orderCost p y)
    (hw : loss p y < loss q y) :
    0 < orderCost p y-orderCost q y ∧ (
    (orderCost p y-orderCost q y)/2 < concentration q y - concentration p y ∨
    (orderCost p y-orderCost q y)/2 < missing q y - missing p y) := by
  refine ⟨sub_pos.mpr hr, ?_⟩
  have h := (threshold hp hq).mp hw
  by_contra! neg
  linarith [neg.1, neg.2]

variable {I : Type*} [Fintype I]
def delta (w : I → ℝ) (p q : I → V → ℝ) (y : I → V) (f : (V → ℝ) → V → ℝ) :=
  ∑ i, w i * (f (q i) (y i) - f (p i) (y i))

theorem panel (w : I → ℝ) (p q : I → V → ℝ) (y : I → V)
    (hp : ∀ i, 0 < p i (y i)) (hq : ∀ i, 0 < q i (y i)) :
    delta w p q y loss =
      delta w p q y orderCost + delta w p q y concentration + delta w p q y missing := by
  unfold delta
  rw [← sum_add_distrib, ← sum_add_distrib]
  apply sum_congr rfl
  intro i _
  rw [actual_split (hp i), actual_split (hq i)]
  ring

theorem panel_reversal (w : I → ℝ) (p q : I → V → ℝ) (y : I → V)
    (hp : ∀ i, 0 < p i (y i)) (hq : ∀ i, 0 < q i (y i)) :
    (delta w p q y orderCost < 0 ∧ 0 < delta w p q y loss) ↔
      (0 < -delta w p q y orderCost ∧
      -delta w p q y orderCost < delta w p q y concentration + delta w p q y missing) := by
  rw [panel w p q y hp hq]
  constructor <;> intro h <;> constructor <;> linarith [h.1,h.2]

/-- One target, two contrasting explanations. All entries are probabilities. -/
def table (a b c d : ℝ) (i : Fin 4) :=
  if i = 0 then a else if i = 1 then b else if i = 2 then c else d

def baseline := table (23/100) (39/100) (34/100) (4/100)
def concentrated := table (22/100) (76/100) (1/100) (1/100)
def dispersed := table (22/100) (35/100) (215/1000) (215/1000)

theorem four : (univ : Finset (Fin 4)) = {0,1,2,3} := by decide

theorem table_law {a b c d : ℝ} (ha : 0 < a) (hb : 0 < b) (hc : 0 < c)
    (hd : 0 < d) (hs : a+b+c+d=1) : Law (table a b c d) := by
  constructor
  · intro i
    unfold table
    split_ifs <;> linarith
  · rw [four]
    simp +decide [table]
    linarith

theorem valid : Law baseline ∧ Law concentrated ∧ Law dispersed := by
  refine ⟨?_,?_,?_⟩ <;> apply table_law <;> norm_num

theorem leaders :
    leading baseline 0 = {0,1,2} ∧ leading concentrated 0 = {0,1} ∧
    leading dispersed 0 = {0,1} := by
  simp only [leading, four]
  simp +decide [baseline,concentrated,dispersed,table,filter_insert,filter_singleton]
  norm_num

theorem witnesses :
    (orderCost concentrated 0 < orderCost baseline 0 ∧ loss baseline 0 < loss concentrated 0) ∧
    (orderCost dispersed 0 < orderCost baseline 0 ∧ loss baseline 0 < loss dispersed 0) := by
  have hp : 0 < baseline 0 := by norm_num [baseline, table]
  have hc : 0 < concentrated 0 := by norm_num [concentrated, table]
  have hd : 0 < dispersed 0 := by norm_num [dispersed, table]
  rw [reversal hp hc, reversal hp hd]
  simp only [TokenRank.rank, leaders.1, leaders.2.1, leaders.2.2]
  simp +decide [baseline,concentrated,dispersed,table]
  norm_num

theorem mechanisms :
    missing concentrated 0 < missing baseline 0 ∧
    concentration baseline 0 < concentration concentrated 0 ∧
    missing baseline 0 < missing dispersed 0 ∧
    concentration dispersed 0 < concentration baseline 0 := by
  simp only [missing, concentration, outside, withinHead,
    leaders.1, leaders.2.1, leaders.2.2, neg_lt_neg_iff]
  simp +decide [RankSlack.head, baseline, concentrated, dispersed, table]
  norm_num
  refine ⟨?_,?_,?_,?_⟩ <;> apply Real.log_lt_log <;> norm_num

theorem same_metrics :
    orderCost concentrated 0 = orderCost dispersed 0 ∧
    loss concentrated 0 = loss dispersed 0 := by
  simp only [orderCost, TokenRank.rank, leaders.2.1, leaders.2.2]
  exact ⟨trivial,rfl⟩

theorem first_place {q p : V → ℝ} (hp : 0 < p y) (hq : 0 < q y)
    (law : Law p) (top : TokenRank.rank q y = 1) (hw : loss p y < loss q y) :
    orderCost p y - orderCost q y < missing q y - missing p y := by
  have h := (threshold hp hq).mp hw
  have zero : concentration q y = 0 := by
    obtain ⟨i,hi⟩ := card_eq_one.mp top
    have hy := (leading_facts q y).1
    rw [hi, mem_singleton] at hy
    rw [← hy] at hi
    simp [concentration, withinHead, hi, RankSlack.head, hq.ne']
  linarith [(terms_nonneg law hp).1]

def orderOnly := table (23/100) (35/100) (21/100) (21/100)
def lossOnly := table (22/100) (39/100) (35/100) (4/100)
def two (i : Bool) := if i then orderOnly else lossOnly

theorem separate_cases :
    Law orderOnly ∧ Law lossOnly ∧
    orderCost orderOnly 0 < orderCost baseline 0 ∧ loss orderOnly 0 = loss baseline 0 ∧
    orderCost lossOnly 0 = orderCost baseline 0 ∧ loss baseline 0 < loss lossOnly 0 := by
  have h : leading orderOnly 0 = {0,1} ∧ leading lossOnly 0 = {0,1,2} := by
    simp only [leading, four]
    simp +decide [orderOnly,lossOnly,table,filter_insert,filter_singleton]
    norm_num
  refine ⟨?_,?_,?_,rfl,?_,?_⟩
  · apply table_law <;> norm_num
  · apply table_law <;> norm_num
  · rw [order_iff]
    simp only [TokenRank.rank,h.1,leaders.1]
    simp +decide
  · simp only [orderCost,TokenRank.rank,h.2,leaders.1]
  · rw [loss,loss,neg_lt_neg_iff]
    apply Real.log_lt_log <;> norm_num [lossOnly,baseline,table]

theorem aggregate_without_reversal :
    delta (fun _ => 1/2) (fun _ => baseline) two (fun _ => 0) orderCost < 0 ∧
    0 < delta (fun _ => 1/2) (fun _ => baseline) two (fun _ => 0) loss ∧
    ∀ i, ¬ (orderCost (two i) 0 < orderCost baseline 0 ∧ loss baseline 0 < loss (two i) 0) := by
  obtain ⟨_,_,ho,hl,ho',hl'⟩ := separate_cases
  refine ⟨?_,?_,?_⟩
  · simp [delta,two,ho']
    linarith
  · simp [delta,two,hl]
    linarith
  · intro i
    cases i <;> simp [two,ho',hl]

theorem four_events (w : I → ℝ) (p q : I → V → ℝ) (y : I → V)
    (f : (V → ℝ) → V → ℝ) :
    let d := fun i => w i * (f (q i) (y i) - f (p i) (y i))
    let a := fun i => TokenRank.rank (p i) (y i)
    let b := fun i => TokenRank.rank (q i) (y i)
    let rises := fun i => loss (p i) (y i) < loss (q i) (y i)
    delta w p q y f = (∑ i, if b i < a i ∧ rises i then d i else 0) +
      (∑ i, if b i < a i ∧ ¬ rises i then d i else 0) +
      (∑ i, if a i = b i then d i else 0) + (∑ i, if a i < b i then d i else 0) := by
  intro d a b rises
  rw [← sum_add_distrib,← sum_add_distrib,← sum_add_distrib]
  apply sum_congr rfl
  intro i _
  change d i = _
  rcases lt_trichotomy (a i) (b i) with h|h|h
  · simp [h,h.ne,h.not_gt]
  · simp [h]
  · by_cases hr : rises i <;> simp [h,hr,h.ne',h.not_gt]

end
end Reversal
#print axioms Reversal.four_events
#print axioms Reversal.leading_facts
#print axioms Reversal.actual_split
#print axioms Reversal.terms_nonneg
#print axioms Reversal.order_iff
#print axioms Reversal.threshold
#print axioms Reversal.reversal
#print axioms Reversal.must_rise
#print axioms Reversal.panel
#print axioms Reversal.panel_reversal
#print axioms Reversal.four
#print axioms Reversal.table_law
#print axioms Reversal.valid
#print axioms Reversal.leaders
#print axioms Reversal.witnesses
#print axioms Reversal.mechanisms
#print axioms Reversal.same_metrics
#print axioms Reversal.first_place
#print axioms Reversal.separate_cases
#print axioms Reversal.aggregate_without_reversal
