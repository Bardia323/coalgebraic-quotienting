/-
  Coalgebraic Quotienting of Neural Networks
  Transport-Inspired Clustering and Galerkin Refitting on Two Activation Streams

  Author: Bardia Shahrestani
  Acknowledgment: AI coding tools (Gemini) were used to assist with Lean 4 formalization.
  Checked with Lean 4.14.0 and 4.30.0 (self-contained, zero external dependencies, zero `sorry`)

  Finite calibration identities, coupling bounds, exact ridge certificates,
  sequential error propagation and finite inverse-width allocation.
  The coefficients are abstract. No numerical solver or deployment is verified.
-/

namespace CoalgebraicQuotienting

/-- Scalar laws used below. Nontriviality and a total order are not required. -/
class OrderedCommRing (R : Type u) where
  zero : R
  one : R
  add : R → R → R
  neg : R → R
  mul : R → R → R
  le : R → R → Prop
  abs : R → R
  add_comm : ∀ a b, add a b = add b a
  add_assoc : ∀ a b c, add (add a b) c = add a (add b c)
  zero_add : ∀ a, add zero a = a
  add_neg_cancel : ∀ a, add a (neg a) = zero
  mul_comm : ∀ a b, mul a b = mul b a
  mul_assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c)
  one_mul : ∀ a, mul one a = a
  left_distrib : ∀ a b c, mul a (add b c) = add (mul a b) (mul a c)
  le_refl : ∀ a, le a a
  le_trans : ∀ {a b c}, le a b → le b c → le a c
  le_antisymm : ∀ {a b}, le a b → le b a → a = b
  add_le_add : ∀ {a b c d}, le a b → le c d → le (add a c) (add b d)
  mul_le_mul_of_nonneg_left : ∀ {a b c}, le zero c → le a b → le (mul c a) (mul c b)
  sq_nonneg : ∀ a, le zero (mul a a)
  mul_eq_zero : ∀ {a b}, mul a b = zero → a = zero ∨ b = zero
  abs_nonneg : ∀ a, le zero (abs a)
  abs_add_le : ∀ a b, le (abs (add a b)) (add (abs a) (abs b))
  abs_mul : ∀ a b, abs (mul a b) = mul (abs a) (abs b)
  abs_of_nonneg : ∀ {a}, le zero a → abs a = a
  abs_zero : abs zero = zero

section Algebra
variable {R : Type u} [OrderedCommRing R]

local notation "𝟎" => OrderedCommRing.zero (R := R)
local notation "𝟏" => OrderedCommRing.one (R := R)
local infixl:65 " ⊞ " => OrderedCommRing.add
local prefix:75 "⊖ " => OrderedCommRing.neg
local infixl:70 " ⊠ " => OrderedCommRing.mul
local infix:50 " ≼ " => OrderedCommRing.le
local notation "absR" => OrderedCommRing.abs

def sub (a b : R) : R := a ⊞ (⊖ b)
local infixl:65 " ⊟ " => sub

theorem add_zero (a : R) : a ⊞ 𝟎 = a := by
  rw [OrderedCommRing.add_comm, OrderedCommRing.zero_add]

theorem mul_one (a : R) : a ⊠ 𝟏 = a := by
  rw [OrderedCommRing.mul_comm, OrderedCommRing.one_mul]

theorem right_distrib (a b c : R) : (a ⊞ b) ⊠ c = (a ⊠ c) ⊞ (b ⊠ c) := by
  rw [OrderedCommRing.mul_comm, OrderedCommRing.left_distrib,
      OrderedCommRing.mul_comm c a, OrderedCommRing.mul_comm c b]

theorem mul_zero (a : R) : a ⊠ 𝟎 = 𝟎 := by
  have h1 : a ⊠ 𝟎 = (a ⊠ 𝟎) ⊞ (a ⊠ 𝟎) := by
    calc a ⊠ 𝟎 = a ⊠ (𝟎 ⊞ 𝟎) := by rw [OrderedCommRing.zero_add]
      _ = (a ⊠ 𝟎) ⊞ (a ⊠ 𝟎) := OrderedCommRing.left_distrib a 𝟎 𝟎
  calc a ⊠ 𝟎 = (a ⊠ 𝟎) ⊞ 𝟎 := (add_zero _).symm
    _ = (a ⊠ 𝟎) ⊞ ((a ⊠ 𝟎) ⊞ (⊖ (a ⊠ 𝟎))) := by rw [OrderedCommRing.add_neg_cancel]
    _ = ((a ⊠ 𝟎) ⊞ (a ⊠ 𝟎)) ⊞ (⊖ (a ⊠ 𝟎)) := (OrderedCommRing.add_assoc _ _ _).symm
    _ = (a ⊠ 𝟎) ⊞ (⊖ (a ⊠ 𝟎)) := by rw [← h1]
    _ = 𝟎 := OrderedCommRing.add_neg_cancel _

theorem zero_mul (a : R) : 𝟎 ⊠ a = 𝟎 := by
  rw [OrderedCommRing.mul_comm, mul_zero]

theorem neg_mul (a b : R) : (⊖ a) ⊠ b = ⊖ (a ⊠ b) := by
  have h : (a ⊠ b) ⊞ ((⊖ a) ⊠ b) = 𝟎 := by
    rw [← right_distrib, OrderedCommRing.add_neg_cancel, zero_mul]
  calc (⊖ a) ⊠ b = 𝟎 ⊞ ((⊖ a) ⊠ b) := (OrderedCommRing.zero_add _).symm
    _ = ((⊖ (a ⊠ b)) ⊞ (a ⊠ b)) ⊞ ((⊖ a) ⊠ b) := by
        rw [OrderedCommRing.add_comm (⊖ (a ⊠ b)), OrderedCommRing.add_neg_cancel]
    _ = (⊖ (a ⊠ b)) ⊞ ((a ⊠ b) ⊞ ((⊖ a) ⊠ b)) := OrderedCommRing.add_assoc _ _ _
    _ = (⊖ (a ⊠ b)) ⊞ 𝟎 := by rw [h]
    _ = ⊖ (a ⊠ b) := add_zero _

theorem mul_neg (a b : R) : a ⊠ (⊖ b) = ⊖ (a ⊠ b) := by
  rw [OrderedCommRing.mul_comm, neg_mul, OrderedCommRing.mul_comm]

theorem neg_add (a b : R) : ⊖ (a ⊞ b) = (⊖ a) ⊞ (⊖ b) := by
  have h : (a ⊞ b) ⊞ ((⊖ a) ⊞ (⊖ b)) = 𝟎 := by
    calc (a ⊞ b) ⊞ ((⊖ a) ⊞ (⊖ b))
        = (a ⊞ (⊖ a)) ⊞ (b ⊞ (⊖ b)) := by
          rw [OrderedCommRing.add_assoc, ← OrderedCommRing.add_assoc b (⊖ a) (⊖ b),
              OrderedCommRing.add_comm b (⊖ a), OrderedCommRing.add_assoc (⊖ a) b (⊖ b),
              ← OrderedCommRing.add_assoc]
      _ = 𝟎 ⊞ 𝟎 := by rw [OrderedCommRing.add_neg_cancel, OrderedCommRing.add_neg_cancel]
      _ = 𝟎 := OrderedCommRing.zero_add 𝟎
  calc ⊖ (a ⊞ b) = (⊖ (a ⊞ b)) ⊞ 𝟎 := (add_zero _).symm
    _ = (⊖ (a ⊞ b)) ⊞ ((a ⊞ b) ⊞ ((⊖ a) ⊞ (⊖ b))) := by rw [h]
    _ = ((⊖ (a ⊞ b)) ⊞ (a ⊞ b)) ⊞ ((⊖ a) ⊞ (⊖ b)) := (OrderedCommRing.add_assoc _ _ _).symm
    _ = 𝟎 ⊞ ((⊖ a) ⊞ (⊖ b)) := by
        rw [OrderedCommRing.add_comm (⊖ (a ⊞ b)), OrderedCommRing.add_neg_cancel]
    _ = (⊖ a) ⊞ (⊖ b) := OrderedCommRing.zero_add _

theorem add_left_cancel {a b c : R} (h : a ⊞ b = a ⊞ c) : b = c := by
  calc b = 𝟎 ⊞ b := (OrderedCommRing.zero_add b).symm
    _ = ((⊖ a) ⊞ a) ⊞ b := by rw [OrderedCommRing.add_comm (⊖ a) a, OrderedCommRing.add_neg_cancel]
    _ = (⊖ a) ⊞ (a ⊞ b) := OrderedCommRing.add_assoc _ _ _
    _ = (⊖ a) ⊞ (a ⊞ c) := by rw [h]
    _ = ((⊖ a) ⊞ a) ⊞ c := (OrderedCommRing.add_assoc _ _ _).symm
    _ = 𝟎 ⊞ c := by rw [OrderedCommRing.add_comm (⊖ a) a, OrderedCommRing.add_neg_cancel]
    _ = c := OrderedCommRing.zero_add c

theorem sub_eq_zero {a b : R} (h : a ⊟ b = 𝟎) : a = b := by
  dsimp only [sub] at h
  calc a = a ⊞ 𝟎 := (add_zero a).symm
    _ = a ⊞ ((⊖ b) ⊞ b) := by rw [OrderedCommRing.add_comm (⊖ b) b, OrderedCommRing.add_neg_cancel]
    _ = (a ⊞ (⊖ b)) ⊞ b := (OrderedCommRing.add_assoc _ _ _).symm
    _ = 𝟎 ⊞ b := by rw [h]
    _ = b := OrderedCommRing.zero_add b

theorem sq_eq_zero {a : R} (h : a ⊠ a = 𝟎) : a = 𝟎 := by
  rcases OrderedCommRing.mul_eq_zero h with h1 | h1 <;> exact h1

theorem mul_nonneg {a b : R} (ha : 𝟎 ≼ a) (hb : 𝟎 ≼ b) : 𝟎 ≼ a ⊠ b := by
  have h := OrderedCommRing.mul_le_mul_of_nonneg_left ha hb
  rw [mul_zero] at h
  exact h

theorem add_nonneg {a b : R} (ha : 𝟎 ≼ a) (hb : 𝟎 ≼ b) : 𝟎 ≼ a ⊞ b := by
  have h := OrderedCommRing.add_le_add ha hb
  rw [OrderedCommRing.zero_add] at h
  exact h

theorem le_add_of_nonneg_right {a b : R} (hb : 𝟎 ≼ b) : a ≼ a ⊞ b := by
  have h := OrderedCommRing.add_le_add (OrderedCommRing.le_refl a) hb
  rw [add_zero] at h
  exact h

theorem add_eq_zero_right_of_nonneg {a b : R} (ha : 𝟎 ≼ a) (hb : 𝟎 ≼ b) (hab : a ⊞ b = 𝟎) : b = 𝟎 := by
  have hle : b ≼ 𝟎 := by
    have h1 : 𝟎 ⊞ b ≼ a ⊞ b := OrderedCommRing.add_le_add ha (OrderedCommRing.le_refl b)
    rw [OrderedCommRing.zero_add, hab] at h1
    exact h1
  exact OrderedCommRing.le_antisymm hle hb

theorem add_eq_zero_left_of_nonneg {a b : R} (ha : 𝟎 ≼ a) (hb : 𝟎 ≼ b) (hab : a ⊞ b = 𝟎) : a = 𝟎 := by
  rw [OrderedCommRing.add_comm] at hab
  exact add_eq_zero_right_of_nonneg hb ha hab

/-! ### Finite Sums over `Fin n` -/

def finSum : (n : Nat) → (Fin n → R) → R
  | 0, _ => 𝟎
  | n + 1, f => finSum n (fun i => f i.castSucc) ⊞ f (Fin.last n)

theorem finSum_zero (n : Nat) : finSum n (fun _ => 𝟎 : Fin n → R) = 𝟎 := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [finSum]
    rw [ih, OrderedCommRing.zero_add]

theorem finSum_add (n : Nat) (f g : Fin n → R) :
    finSum n (fun i => f i ⊞ g i) = finSum n f ⊞ finSum n g := by
  induction n with
  | zero => simp only [finSum]; rw [OrderedCommRing.zero_add]
  | succ n ih =>
    simp only [finSum]
    rw [ih]
    calc (finSum n (fun i => f i.castSucc) ⊞ finSum n (fun i => g i.castSucc)) ⊞ (f (Fin.last n) ⊞ g (Fin.last n))
        = finSum n (fun i => f i.castSucc) ⊞ (finSum n (fun i => g i.castSucc) ⊞ (f (Fin.last n) ⊞ g (Fin.last n))) :=
            OrderedCommRing.add_assoc _ _ _
      _ = finSum n (fun i => f i.castSucc) ⊞ ((f (Fin.last n) ⊞ finSum n (fun i => g i.castSucc)) ⊞ g (Fin.last n)) := by
            rw [← OrderedCommRing.add_assoc (finSum n (fun i => g i.castSucc)),
                OrderedCommRing.add_comm (finSum n (fun i => g i.castSucc)) (f (Fin.last n))]
      _ = finSum n (fun i => f i.castSucc) ⊞ (f (Fin.last n) ⊞ (finSum n (fun i => g i.castSucc) ⊞ g (Fin.last n))) := by
            rw [OrderedCommRing.add_assoc (f (Fin.last n))]
      _ = (finSum n (fun i => f i.castSucc) ⊞ f (Fin.last n)) ⊞ (finSum n (fun i => g i.castSucc) ⊞ g (Fin.last n)) :=
            (OrderedCommRing.add_assoc _ _ _).symm

theorem finSum_neg (n : Nat) (f : Fin n → R) :
    finSum n (fun i => ⊖ (f i)) = ⊖ (finSum n f) := by
  induction n with
  | zero =>
    simp only [finSum]
    calc 𝟎 = 𝟎 ⊞ (⊖ 𝟎) := (OrderedCommRing.add_neg_cancel 𝟎).symm
      _ = ⊖ 𝟎 := OrderedCommRing.zero_add _
  | succ n ih =>
    simp only [finSum]
    rw [ih, ← neg_add]

theorem finSum_sub (n : Nat) (f g : Fin n → R) :
    finSum n (fun i => f i ⊟ g i) = finSum n f ⊟ finSum n g := by
  simp only [sub]
  rw [finSum_add, finSum_neg]

theorem finSum_mul_left (n : Nat) (c : R) (f : Fin n → R) :
    c ⊠ finSum n f = finSum n (fun i => c ⊠ f i) := by
  induction n with
  | zero => simp only [finSum]; exact mul_zero c
  | succ n ih =>
    simp only [finSum]
    rw [OrderedCommRing.left_distrib, ih]

theorem finSum_mul_right (n : Nat) (f : Fin n → R) (c : R) :
    finSum n f ⊠ c = finSum n (fun i => f i ⊠ c) := by
  rw [OrderedCommRing.mul_comm, finSum_mul_left]
  congr 1; funext i; exact OrderedCommRing.mul_comm c (f i)

theorem finSum_congr {n : Nat} {f g : Fin n → R} (h : ∀ i, f i = g i) :
    finSum n f = finSum n g := by
  have : f = g := funext h
  rw [this]

theorem finSum_swap (m n : Nat) (f : Fin m → Fin n → R) :
    finSum m (fun i => finSum n (fun j => f i j)) =
    finSum n (fun j => finSum m (fun i => f i j)) := by
  induction m with
  | zero =>
    simp only [finSum]
    exact (finSum_zero n).symm
  | succ m ih =>
    simp only [finSum]
    rw [ih, ← finSum_add]

theorem finSum_le_finSum {n : Nat} {f g : Fin n → R} (h : ∀ i, f i ≼ g i) :
    finSum n f ≼ finSum n g := by
  induction n with
  | zero => exact OrderedCommRing.le_refl 𝟎
  | succ n ih =>
    simp only [finSum]
    exact OrderedCommRing.add_le_add (ih (fun i => h i.castSucc)) (h (Fin.last n))

theorem finSum_nonneg {n : Nat} {f : Fin n → R} (h : ∀ i, 𝟎 ≼ f i) :
    𝟎 ≼ finSum n f := by
  rw [← finSum_zero n]
  exact finSum_le_finSum h

theorem finSum_eq_zero_of_nonneg {n : Nat} {f : Fin n → R}
    (hnonneg : ∀ i, 𝟎 ≼ f i) (hsum : finSum n f = 𝟎) : ∀ i, f i = 𝟎 := by
  induction n with
  | zero => intro i; exact Fin.elim0 i
  | succ n ih =>
    simp only [finSum] at hsum
    have hpre_nn : 𝟎 ≼ finSum n (fun i => f i.castSucc) :=
      finSum_nonneg (fun i => hnonneg i.castSucc)
    have hlast_nn : 𝟎 ≼ f (Fin.last n) := hnonneg (Fin.last n)
    have hpre_z := add_eq_zero_left_of_nonneg hpre_nn hlast_nn hsum
    have hlast_z := add_eq_zero_right_of_nonneg hpre_nn hlast_nn hsum
    intro i
    exact Fin.lastCases hlast_z (fun j => ih (fun k => hnonneg k.castSucc) hpre_z j) i

theorem abs_finSum_le (n : Nat) (f : Fin n → R) :
    absR (finSum n f) ≼ finSum n (fun i => absR (f i)) := by
  induction n with
  | zero =>
    simp only [finSum]
    rw [OrderedCommRing.abs_zero]
    exact OrderedCommRing.le_refl 𝟎
  | succ n ih =>
    simp only [finSum]
    exact OrderedCommRing.le_trans (OrderedCommRing.abs_add_le _ _)
      (OrderedCommRing.add_le_add (ih (fun i => f i.castSucc)) (OrderedCommRing.le_refl _))

/-! ===========================================================================
    THEOREM 1: WHITENED METRIC ISOMETRY (Section 4.1)
    (w_i - w_j)^T (X X^T) (w_i - w_j) = ∑_b ((w_i - w_j)^T x_b)^2
    =========================================================================== -/

def dot (d : Nat) (u v : Fin d → R) : R := finSum d (fun r => u r ⊠ v r)

theorem whitened_metric_isometry
    (d B : Nat) (w_i w_j : Fin d → R) (X : Fin B → Fin d → R) :
    let δ : Fin d → R := fun r => w_i r ⊟ w_j r
    let Sig : Fin d → Fin d → R := fun r s => finSum B (fun b => X b r ⊠ X b s)
    finSum d (fun r => δ r ⊠ finSum d (fun s => Sig r s ⊠ δ s)) =
    finSum B (fun b => dot d δ (X b) ⊠ dot d δ (X b)) := by
  intro δ Sig
  calc finSum d (fun r => δ r ⊠ finSum d (fun s => Sig r s ⊠ δ s))
      = finSum d (fun r => finSum d (fun s => δ r ⊠ (Sig r s ⊠ δ s))) := by
          apply finSum_congr; intro r; exact finSum_mul_left d (δ r) _
    _ = finSum d (fun r => finSum d (fun s => finSum B (fun b => (δ r ⊠ X b r) ⊠ (δ s ⊠ X b s)))) := by
          apply finSum_congr; intro r; apply finSum_congr; intro s
          dsimp only [Sig]
          rw [finSum_mul_right, finSum_mul_left]
          apply finSum_congr; intro b
          calc δ r ⊠ ((X b r ⊠ X b s) ⊠ δ s)
              = (δ r ⊠ X b r) ⊠ (X b s ⊠ δ s) := by
                  rw [OrderedCommRing.mul_assoc (X b r), ← OrderedCommRing.mul_assoc (δ r)]
            _ = (δ r ⊠ X b r) ⊠ (δ s ⊠ X b s) := by
                  rw [OrderedCommRing.mul_comm (X b s) (δ s)]
    _ = finSum d (fun r => finSum B (fun b => finSum d (fun s => (δ r ⊠ X b r) ⊠ (δ s ⊠ X b s)))) := by
          apply finSum_congr; intro r; exact finSum_swap d B _
    _ = finSum B (fun b => finSum d (fun r => finSum d (fun s => (δ r ⊠ X b r) ⊠ (δ s ⊠ X b s)))) :=
          finSum_swap d B _
    _ = finSum B (fun b => dot d δ (X b) ⊠ dot d δ (X b)) := by
          apply finSum_congr; intro b
          dsimp only [dot]
          rw [finSum_mul_right]
          apply finSum_congr; intro r
          exact (finSum_mul_left d (δ r ⊠ X b r) _).symm

/-! ===========================================================================
    THEOREM 2: FINITE SCALAR COUPLING BOUND
    (Scalar case: non-negative forward-backward masses m_i, m̄_k ≥ 0
     coupled by a joint transport plan T ∈ Π(μ, ν))
    =========================================================================== -/

theorem kantorovich_rubinstein_functional_bound
    (N K : Nat)
    (σ : R → R) (L_σ : R)
    (hLip : ∀ a b, absR (σ a ⊟ σ b) ≼ L_σ ⊠ absR (a ⊟ b))
    (m : Fin N → R) (m_bar : Fin K → R)
    (T : Fin K → Fin N → R)
    (hT_nonneg : ∀ k i, 𝟎 ≼ T k i)
    (hMargN : ∀ i, finSum K (fun k => T k i) = m i)
    (hMargK : ∀ k, finSum N (fun i => T k i) = m_bar k)
    (z : Fin N → R) (z_bar : Fin K → R) :
    absR (finSum N (fun i => m i ⊠ σ (z i)) ⊟ finSum K (fun k => m_bar k ⊠ σ (z_bar k))) ≼
    L_σ ⊠ finSum K (fun k => finSum N (fun i => T k i ⊠ absR (z i ⊟ z_bar k))) := by
  have hDiff :
      finSum N (fun i => m i ⊠ σ (z i)) ⊟ finSum K (fun k => m_bar k ⊠ σ (z_bar k)) =
      finSum K (fun k => finSum N (fun i => T k i ⊠ (σ (z i) ⊟ σ (z_bar k)))) := by
    have h1 : finSum N (fun i => m i ⊠ σ (z i)) =
              finSum K (fun k => finSum N (fun i => T k i ⊠ σ (z i))) := by
      calc finSum N (fun i => m i ⊠ σ (z i))
          = finSum N (fun i => finSum K (fun k => T k i) ⊠ σ (z i)) := by
              apply finSum_congr; intro i; rw [hMargN i]
        _ = finSum N (fun i => finSum K (fun k => T k i ⊠ σ (z i))) := by
              apply finSum_congr; intro i; exact finSum_mul_right K _ (σ (z i))
        _ = finSum K (fun k => finSum N (fun i => T k i ⊠ σ (z i))) := finSum_swap N K _
    have h2 : finSum K (fun k => m_bar k ⊠ σ (z_bar k)) =
              finSum K (fun k => finSum N (fun i => T k i ⊠ σ (z_bar k))) := by
      apply finSum_congr; intro k
      rw [← hMargK k, finSum_mul_right]
    rw [h1, h2, ← finSum_sub]
    apply finSum_congr; intro k
    rw [← finSum_sub]
    apply finSum_congr; intro i
    simp only [sub]
    rw [OrderedCommRing.left_distrib, mul_neg]
  rw [hDiff]
  have hTri :
      absR (finSum K (fun k => finSum N (fun i => T k i ⊠ (σ (z i) ⊟ σ (z_bar k))))) ≼
      finSum K (fun k => finSum N (fun i => absR (T k i ⊠ (σ (z i) ⊟ σ (z_bar k))))) := by
    apply OrderedCommRing.le_trans (abs_finSum_le K _)
    apply finSum_le_finSum; intro k
    exact abs_finSum_le N _
  apply OrderedCommRing.le_trans hTri
  rw [finSum_mul_left]
  apply finSum_le_finSum; intro k
  rw [finSum_mul_left]
  apply finSum_le_finSum; intro i
  rw [OrderedCommRing.abs_mul, OrderedCommRing.abs_of_nonneg (hT_nonneg k i)]
  have hstep := OrderedCommRing.mul_le_mul_of_nonneg_left (hT_nonneg k i) (hLip (z i) (z_bar k))
  rw [← OrderedCommRing.mul_assoc, OrderedCommRing.mul_comm (T k i) L_σ, OrderedCommRing.mul_assoc] at hstep
  exact hstep

/-! ===========================================================================
    THEOREM 3: GALERKIN PULLBACK GLOBAL OPTIMALITY & STRICT UNIQUENESS (Section 5)
    Exact Pythagorean identity:
      J(W_bar + Δ) = J(W_bar) + ‖Δ A_bar‖_F² + λ ‖Δ‖_F² ≥ J(W_bar)
    and for λ > 0, J(W_bar + Δ) = J(W_bar) → Δ = 0.
    =========================================================================== -/

def frobSq (m n : Nat) (M : Fin m → Fin n → R) : R :=
  finSum m (fun i => finSum n (fun j => M i j ⊠ M i j))

def frobInner (m n : Nat) (U V : Fin m → Fin n → R) : R :=
  finSum m (fun i => finSum n (fun j => U i j ⊠ V i j))

theorem frobSq_nonneg (m n : Nat) (M : Fin m → Fin n → R) : 𝟎 ≼ frobSq m n M := by
  apply finSum_nonneg; intro i
  apply finSum_nonneg; intro j
  exact OrderedCommRing.sq_nonneg (M i j)

theorem frobSq_eq_zero {m n : Nat} {M : Fin m → Fin n → R} (h : frobSq m n M = 𝟎) :
    ∀ i j, M i j = 𝟎 := by
  have hrow := finSum_eq_zero_of_nonneg
    (fun i => finSum_nonneg (fun j => OrderedCommRing.sq_nonneg (M i j))) h
  intro i j
  have hcol := finSum_eq_zero_of_nonneg (fun k => OrderedCommRing.sq_nonneg (M i k)) (hrow i) j
  exact sq_eq_zero hcol

theorem frobSq_add (m n : Nat) (U V : Fin m → Fin n → R) :
    frobSq m n (fun i j => U i j ⊞ V i j) =
    (frobSq m n U ⊞ frobSq m n V) ⊞ (frobInner m n U V ⊞ frobInner m n U V) := by
  dsimp only [frobSq, frobInner]
  have hTerm : ∀ i j,
      (U i j ⊞ V i j) ⊠ (U i j ⊞ V i j) =
      ((U i j ⊠ U i j) ⊞ (V i j ⊠ V i j)) ⊞ ((U i j ⊠ V i j) ⊞ (U i j ⊠ V i j)) := by
    intro i j
    rw [right_distrib, OrderedCommRing.left_distrib, OrderedCommRing.left_distrib,
        OrderedCommRing.mul_comm (V i j) (U i j)]
    calc ((U i j ⊠ U i j) ⊞ (U i j ⊠ V i j)) ⊞ ((U i j ⊠ V i j) ⊞ (V i j ⊠ V i j))
        = (U i j ⊠ U i j) ⊞ ((U i j ⊠ V i j) ⊞ ((U i j ⊠ V i j) ⊞ (V i j ⊠ V i j))) :=
            OrderedCommRing.add_assoc _ _ _
      _ = (U i j ⊠ U i j) ⊞ ((V i j ⊠ V i j) ⊞ ((U i j ⊠ V i j) ⊞ (U i j ⊠ V i j))) := by
            rw [← OrderedCommRing.add_assoc (U i j ⊠ V i j) (U i j ⊠ V i j) (V i j ⊠ V i j),
                OrderedCommRing.add_comm ((U i j ⊠ V i j) ⊞ (U i j ⊠ V i j)) (V i j ⊠ V i j)]
      _ = ((U i j ⊠ U i j) ⊞ (V i j ⊠ V i j)) ⊞ ((U i j ⊠ V i j) ⊞ (U i j ⊠ V i j)) :=
            (OrderedCommRing.add_assoc _ _ _).symm
  calc finSum m (fun i => finSum n (fun j => (U i j ⊞ V i j) ⊠ (U i j ⊞ V i j)))
      = finSum m (fun i => finSum n (fun j => ((U i j ⊠ U i j) ⊞ (V i j ⊠ V i j)) ⊞ ((U i j ⊠ V i j) ⊞ (U i j ⊠ V i j)))) := by
          apply finSum_congr; intro i; apply finSum_congr; intro j; exact hTerm i j
    _ = finSum m (fun i => (finSum n (fun j => U i j ⊠ U i j) ⊞ finSum n (fun j => V i j ⊠ V i j)) ⊞
                           (finSum n (fun j => U i j ⊠ V i j) ⊞ finSum n (fun j => U i j ⊠ V i j))) := by
          apply finSum_congr; intro i
          rw [finSum_add, finSum_add, finSum_add]
    _ = (finSum m (fun i => finSum n (fun j => U i j ⊠ U i j)) ⊞
         finSum m (fun i => finSum n (fun j => V i j ⊠ V i j))) ⊞
        (finSum m (fun i => finSum n (fun j => U i j ⊠ V i j)) ⊞
         finSum m (fun i => finSum n (fun j => U i j ⊠ V i j))) := by
          rw [finSum_add, finSum_add, finSum_add]

def matMul (m K B : Nat) (W : Fin m → Fin K → R) (A : Fin K → Fin B → R) : Fin m → Fin B → R :=
  fun i b => finSum K (fun k => W i k ⊠ A k b)

theorem matMul_add_left (m K B : Nat) (W Δ : Fin m → Fin K → R) (A : Fin K → Fin B → R) :
    matMul m K B (fun i k => W i k ⊞ Δ i k) A =
    fun i b => matMul m K B W A i b ⊞ matMul m K B Δ A i b := by
  funext i b
  dsimp only [matMul]
  rw [← finSum_add]
  apply finSum_congr; intro k
  exact right_distrib (W i k) (Δ i k) (A k b)

/-- Ridge-regularized Galerkin functional objective J(W) = ‖W A_bar - Y‖_F² + λ ‖W‖_F². -/
def galerkinObj (d_out K B : Nat) (A_bar : Fin K → Fin B → R) (Y : Fin d_out → Fin B → R)
    (lam : R) (W : Fin d_out → Fin K → R) : R :=
  frobSq d_out B (fun i b => matMul d_out K B W A_bar i b ⊟ Y i b) ⊞ (lam ⊠ frobSq d_out K W)

theorem galerkin_pullback_global_optimality
    (d_out K B : Nat)
    (A_bar : Fin K → Fin B → R) (Y : Fin d_out → Fin B → R)
    (lam : R) (hlam : 𝟎 ≼ lam)
    (W_bar Δ : Fin d_out → Fin K → R)
    (hNormal :
      frobInner d_out B (fun i b => matMul d_out K B W_bar A_bar i b ⊟ Y i b) (matMul d_out K B Δ A_bar) ⊞
      (lam ⊠ frobInner d_out K W_bar Δ) = 𝟎) :
    galerkinObj d_out K B A_bar Y lam (fun i k => W_bar i k ⊞ Δ i k) =
    galerkinObj d_out K B A_bar Y lam W_bar ⊞
    (frobSq d_out B (matMul d_out K B Δ A_bar) ⊞ (lam ⊠ frobSq d_out K Δ)) ∧
    galerkinObj d_out K B A_bar Y lam W_bar ≼
    galerkinObj d_out K B A_bar Y lam (fun i k => W_bar i k ⊞ Δ i k) := by
  let R0 : Fin d_out → Fin B → R := fun i b => matMul d_out K B W_bar A_bar i b ⊟ Y i b
  let D0 : Fin d_out → Fin B → R := matMul d_out K B Δ A_bar
  have hShift : (fun i b => matMul d_out K B (fun i k => W_bar i k ⊞ Δ i k) A_bar i b ⊟ Y i b) =
                (fun i b => R0 i b ⊞ D0 i b) := by
    funext i b
    rw [matMul_add_left]
    dsimp only [R0, D0, sub]
    calc (matMul d_out K B W_bar A_bar i b ⊞ matMul d_out K B Δ A_bar i b) ⊞ (⊖ Y i b)
        = matMul d_out K B W_bar A_bar i b ⊞ (matMul d_out K B Δ A_bar i b ⊞ (⊖ Y i b)) :=
            OrderedCommRing.add_assoc _ _ _
      _ = matMul d_out K B W_bar A_bar i b ⊞ ((⊖ Y i b) ⊞ matMul d_out K B Δ A_bar i b) := by
            rw [OrderedCommRing.add_comm (matMul d_out K B Δ A_bar i b)]
      _ = (matMul d_out K B W_bar A_bar i b ⊞ (⊖ Y i b)) ⊞ matMul d_out K B Δ A_bar i b :=
            (OrderedCommRing.add_assoc _ _ _).symm
  have hPyth :
      galerkinObj d_out K B A_bar Y lam (fun i k => W_bar i k ⊞ Δ i k) =
      galerkinObj d_out K B A_bar Y lam W_bar ⊞
      (frobSq d_out B D0 ⊞ (lam ⊠ frobSq d_out K Δ)) := by
    dsimp only [galerkinObj]
    rw [hShift, frobSq_add, frobSq_add]
    let a := frobSq d_out B R0
    let b := frobSq d_out B D0
    let c := frobInner d_out B R0 D0
    let p := frobSq d_out K W_bar
    let q := frobSq d_out K Δ
    let r := frobInner d_out K W_bar Δ
    have hCross : (c ⊞ c) ⊞ (lam ⊠ (r ⊞ r)) = 𝟎 := by
      rw [OrderedCommRing.left_distrib]
      calc (c ⊞ c) ⊞ ((lam ⊠ r) ⊞ (lam ⊠ r))
          = (c ⊞ (lam ⊠ r)) ⊞ (c ⊞ (lam ⊠ r)) := by
            rw [OrderedCommRing.add_assoc, ← OrderedCommRing.add_assoc c (lam ⊠ r) (lam ⊠ r),
                OrderedCommRing.add_comm c (lam ⊠ r), OrderedCommRing.add_assoc (lam ⊠ r) c (lam ⊠ r),
                ← OrderedCommRing.add_assoc, OrderedCommRing.add_comm c (lam ⊠ r)]
        _ = 𝟎 ⊞ 𝟎 := by rw [hNormal]
        _ = 𝟎 := OrderedCommRing.zero_add 𝟎
    rw [OrderedCommRing.left_distrib lam (p ⊞ q), OrderedCommRing.left_distrib lam p q]
    calc ((a ⊞ b) ⊞ (c ⊞ c)) ⊞ (((lam ⊠ p) ⊞ (lam ⊠ q)) ⊞ (lam ⊠ (r ⊞ r)))
        = ((a ⊞ b) ⊞ ((lam ⊠ p) ⊞ (lam ⊠ q))) ⊞ ((c ⊞ c) ⊞ (lam ⊠ (r ⊞ r))) := by
          rw [OrderedCommRing.add_assoc (a ⊞ b), ← OrderedCommRing.add_assoc (c ⊞ c),
              OrderedCommRing.add_comm (c ⊞ c) ((lam ⊠ p) ⊞ (lam ⊠ q)),
              OrderedCommRing.add_assoc ((lam ⊠ p) ⊞ (lam ⊠ q)), ← OrderedCommRing.add_assoc (a ⊞ b)]
      _ = ((a ⊞ b) ⊞ ((lam ⊠ p) ⊞ (lam ⊠ q))) ⊞ 𝟎 := by rw [hCross]
      _ = (a ⊞ b) ⊞ ((lam ⊠ p) ⊞ (lam ⊠ q)) := add_zero _
      _ = (a ⊞ (lam ⊠ p)) ⊞ (b ⊞ (lam ⊠ q)) := by
          rw [OrderedCommRing.add_assoc a b, ← OrderedCommRing.add_assoc b (lam ⊠ p),
              OrderedCommRing.add_comm b (lam ⊠ p), OrderedCommRing.add_assoc (lam ⊠ p) b,
              ← OrderedCommRing.add_assoc a]
  refine ⟨hPyth, ?_⟩
  rw [hPyth]
  exact le_add_of_nonneg_right (add_nonneg (frobSq_nonneg d_out B D0) (mul_nonneg hlam (frobSq_nonneg d_out K Δ)))

theorem galerkin_pullback_uniqueness
    (d_out K B : Nat)
    (A_bar : Fin K → Fin B → R) (Y : Fin d_out → Fin B → R)
    (lam : R) (hlam : 𝟎 ≼ lam) (hlam_ne : lam ≠ 𝟎)
    (W_bar Δ : Fin d_out → Fin K → R)
    (hNormal :
      frobInner d_out B (fun i b => matMul d_out K B W_bar A_bar i b ⊟ Y i b) (matMul d_out K B Δ A_bar) ⊞
      (lam ⊠ frobInner d_out K W_bar Δ) = 𝟎)
    (hEq : galerkinObj d_out K B A_bar Y lam (fun i k => W_bar i k ⊞ Δ i k) =
           galerkinObj d_out K B A_bar Y lam W_bar) :
    ∀ i k, Δ i k = 𝟎 := by
  have hPyth := (galerkin_pullback_global_optimality d_out K B A_bar Y lam hlam W_bar Δ hNormal).1
  rw [hEq] at hPyth
  have hZero : frobSq d_out B (matMul d_out K B Δ A_bar) ⊞ (lam ⊠ frobSq d_out K Δ) = 𝟎 := by
    apply add_left_cancel (a := galerkinObj d_out K B A_bar Y lam W_bar)
    rw [← hPyth, add_zero]
  have hLamQ : lam ⊠ frobSq d_out K Δ = 𝟎 :=
    add_eq_zero_right_of_nonneg (frobSq_nonneg d_out B _) (mul_nonneg hlam (frobSq_nonneg d_out K Δ)) hZero
  rcases OrderedCommRing.mul_eq_zero hLamQ with hL | hQ
  · exact False.elim (hlam_ne hL)
  · exact frobSq_eq_zero hQ

/-! ===========================================================================
    THEOREM 4: COMPOSITION OF FINITE ERROR BOUNDS (Section 6)
    =========================================================================== -/

/-- Recursive compositional drift upper bound over L layers. -/
def driftBound : (L : Nat) → (Fin L → R) → (Fin L → R) → R
  | 0, _, _ => 𝟎
  | n + 1, lip, eps =>
      lip (Fin.last n) ⊠ driftBound n (fun i => lip i.castSucc) (fun i => eps i.castSucc) ⊞ eps (Fin.last n)

/-- Sequential composition bound: if each layer ℓ satisfies
    d(y_ℓ, y_ℓ') ≤ L_ℓ · d(x_ℓ, x_ℓ') + ε_ℓ, then final error ≤ driftBound L lip eps. -/
theorem sequential_drift_bound
    (L : Nat) (lip eps err : Nat → R)
    (hLip : ∀ k, 𝟎 ≼ lip k)
    (hInit : err 0 ≼ 𝟎)
    (hStep : ∀ k, err (k + 1) ≼ (lip k ⊠ err k) ⊞ eps k) :
    err L ≼ driftBound L (fun i => lip i.val) (fun i => eps i.val) := by
  induction L with
  | zero => exact hInit
  | succ n ih =>
    simp only [driftBound]
    have hmul := OrderedCommRing.mul_le_mul_of_nonneg_left (hLip n) ih
    exact OrderedCommRing.le_trans (hStep n)
      (OrderedCommRing.add_le_add hmul (OrderedCommRing.le_refl (eps n)))

theorem sq_sub_expand (K K_star : R) :
    (K ⊟ K_star) ⊠ (K ⊟ K_star) =
    ((K ⊠ K) ⊞ (K_star ⊠ K_star)) ⊟ ((K ⊠ K_star) ⊞ (K ⊠ K_star)) := by
  simp only [sub]
  rw [right_distrib, OrderedCommRing.left_distrib, OrderedCommRing.left_distrib,
      mul_neg, neg_mul, neg_mul, OrderedCommRing.mul_comm K_star K]
  have hnn : ⊖ (⊖ (K_star ⊠ K_star)) = K_star ⊠ K_star := by
    have h1 : (⊖ (K_star ⊠ K_star)) ⊞ (K_star ⊠ K_star) = 𝟎 := by
      rw [OrderedCommRing.add_comm, OrderedCommRing.add_neg_cancel]
    calc ⊖ (⊖ (K_star ⊠ K_star))
        = (⊖ (⊖ (K_star ⊠ K_star))) ⊞ 𝟎 := (add_zero _).symm
      _ = (⊖ (⊖ (K_star ⊠ K_star))) ⊞ ((⊖ (K_star ⊠ K_star)) ⊞ (K_star ⊠ K_star)) := by rw [h1]
      _ = ((⊖ (⊖ (K_star ⊠ K_star))) ⊞ (⊖ (K_star ⊠ K_star))) ⊞ (K_star ⊠ K_star) :=
          (OrderedCommRing.add_assoc _ _ _).symm
      _ = 𝟎 ⊞ (K_star ⊠ K_star) := by
          rw [OrderedCommRing.add_comm (⊖ (⊖ (K_star ⊠ K_star))), OrderedCommRing.add_neg_cancel]
      _ = K_star ⊠ K_star := OrderedCommRing.zero_add _
  rw [mul_neg, hnn, neg_add]
  calc ((K ⊠ K) ⊞ (⊖ (K ⊠ K_star))) ⊞ ((⊖ (K ⊠ K_star)) ⊞ (K_star ⊠ K_star))
      = (K ⊠ K) ⊞ ((⊖ (K ⊠ K_star)) ⊞ ((⊖ (K ⊠ K_star)) ⊞ (K_star ⊠ K_star))) :=
          OrderedCommRing.add_assoc _ _ _
    _ = (K ⊠ K) ⊞ ((K_star ⊠ K_star) ⊞ ((⊖ (K ⊠ K_star)) ⊞ (⊖ (K ⊠ K_star)))) := by
          rw [← OrderedCommRing.add_assoc (⊖ (K ⊠ K_star)) (⊖ (K ⊠ K_star)),
              OrderedCommRing.add_comm ((⊖ (K ⊠ K_star)) ⊞ (⊖ (K ⊠ K_star))) (K_star ⊠ K_star)]
    _ = ((K ⊠ K) ⊞ (K_star ⊠ K_star)) ⊞ ((⊖ (K ⊠ K_star)) ⊞ (⊖ (K ⊠ K_star))) :=
          (OrderedCommRing.add_assoc _ _ _).symm

open OrderedCommRing

theorem add_sub_restore (a b : R) : a ⊞ (b ⊟ a) = b := by
  rw [sub, add_comm b, ← add_assoc, add_neg_cancel, zero_add]

theorem sub_add_restore (a b : R) : (a ⊟ b) ⊞ b = a := by
  rw [add_comm, add_sub_restore]

theorem sub_self_zero (a : R) : a ⊟ a = 𝟎 := add_neg_cancel a

section Regression
variable {d K B : Nat}

/-- Normal equations written entrywise on the actual student design A. -/
def Normal (A : Fin K → Fin B → R) (Y : Fin d → Fin B → R)
    (lam : R) (W : Fin d → Fin K → R) : Prop :=
  ∀ i k, finSum B (fun b => (matMul d K B W A i b ⊟ Y i b) ⊠ A k b) ⊞
    lam ⊠ W i k = 𝟎

/-- Convert the primal linear system W(AAᵀ + λI) = YAᵀ to residual form. -/
theorem primal_normal (A : Fin K → Fin B → R) (Y : Fin d → Fin B → R)
    (lam : R) (W : Fin d → Fin K → R)
    (solve : ∀ i k, finSum K (fun j => W i j ⊠ dot B (A j) (A k)) ⊞ lam ⊠ W i k =
      dot B (Y i) (A k)) : Normal A Y lam W := by
  intro i k
  have h : finSum B (fun b => matMul d K B W A i b ⊠ A k b) =
      finSum K (fun j => W i j ⊠ dot B (A j) (A k)) := by
    simp only [matMul, dot, finSum_mul_right, finSum_mul_left, mul_assoc]
    exact finSum_swap B K _
  simp only [sub, right_distrib, neg_mul, finSum_add, finSum_neg]
  rw [h, add_assoc, add_comm (⊖ _), ← add_assoc, solve i k]
  exact add_neg_cancel _

/-- The dual implementation solves C(AᵀA + λI) = Y, then returns CAᵀ. -/
def pull (C : Fin d → Fin B → R) (A : Fin K → Fin B → R) :=
  fun i k => dot B (C i) (A k)

theorem dual_normal (A : Fin K → Fin B → R) (Y C : Fin d → Fin B → R) (lam : R)
    (solve : ∀ i b, finSum B (fun t => C i t ⊠
      finSum K (fun k => A k t ⊠ A k b)) ⊞ lam ⊠ C i b = Y i b) :
    Normal A Y lam (pull C A) := by
  intro i k
  have res (b : Fin B) : matMul d K B (pull C A) A i b ⊟ Y i b = ⊖ (lam ⊠ C i b) := by
    have h : matMul d K B (pull C A) A i b ⊞ lam ⊠ C i b = Y i b := by
      rw [← solve i b]
      simp only [matMul, pull, dot, finSum_mul_right, finSum_mul_left, mul_assoc]
      rw [finSum_swap K B]
    rw [← h, sub, neg_add, ← add_assoc, add_neg_cancel, zero_add]
  simp only [res, neg_mul, mul_assoc, finSum_neg, pull, dot, finSum_mul_left]
  rw [add_comm, add_neg_cancel]

theorem Normal.direction {A : Fin K → Fin B → R} {Y : Fin d → Fin B → R}
    {lam : R} {W : Fin d → Fin K → R} (h : Normal A Y lam W) (D : Fin d → Fin K → R) :
    frobInner d B (fun i b => matMul d K B W A i b ⊟ Y i b) (matMul d K B D A) ⊞
    lam ⊠ frobInner d K W D = 𝟎 := by
  let E := fun i b => matMul d K B W A i b ⊟ Y i b
  have adj (i : Fin d) : finSum B (fun b => E i b ⊠ matMul d K B D A i b) =
      finSum K (fun k => finSum B (fun b => E i b ⊠ A k b) ⊠ D i k) := by
    simp only [matMul, finSum_mul_left, finSum_mul_right, mul_assoc]
    rw [finSum_swap B K]
    apply finSum_congr; intro k
    apply finSum_congr; intro b
    rw [mul_comm (D i k)]
  unfold frobInner
  rw [finSum_mul_left, ← finSum_add, ← finSum_zero d]
  apply finSum_congr; intro i
  rw [adj i, finSum_mul_left, ← finSum_add, ← finSum_zero K]
  apply finSum_congr; intro k
  rw [← mul_assoc lam, ← right_distrib, h i k, zero_mul]

/-- Comparison with any other readout V, including the teacher-stream local fit. -/
theorem refit_optimal {A : Fin K → Fin B → R} {Y : Fin d → Fin B → R}
    {lam : R} {W : Fin d → Fin K → R} (hl : 𝟎 ≼ lam) (h : Normal A Y lam W)
    (V : Fin d → Fin K → R) :
    galerkinObj d K B A Y lam W ≼ galerkinObj d K B A Y lam V ∧
    (lam ≠ 𝟎 → galerkinObj d K B A Y lam V = galerkinObj d K B A Y lam W → V = W) := by
  let D := fun i k => V i k ⊟ W i k
  have restore : (fun i k => W i k ⊞ D i k) = V := by
    funext i k; exact add_sub_restore _ _
  have bound := (galerkin_pullback_global_optimality d K B A Y lam hl W D (h.direction D)).2
  rw [restore] at bound
  refine ⟨bound, ?_⟩
  intro pos tie
  have uniq := galerkin_pullback_uniqueness d K B A Y lam hl pos W D (h.direction D)
  rw [restore] at uniq
  funext i k; exact sub_eq_zero (uniq tie i k)

/-- If the drifted features can represent the teacher, the residual is
    controlled by the ridge penalty of a witness, even for nonzero drift. -/
theorem refit_residual {A : Fin K → Fin B → R} {Y : Fin d → Fin B → R}
    {lam : R} {W : Fin d → Fin K → R} (hl : 𝟎 ≼ lam) (h : Normal A Y lam W)
    (V : Fin d → Fin K → R) (span : matMul d K B V A = Y) :
    frobSq d B (fun i b => matMul d K B W A i b ⊟ Y i b) ≼ lam ⊠ frobSq d K V := by
  have bound := (refit_optimal hl h V).1
  unfold galerkinObj at bound
  have zero : frobSq d B (fun i b => matMul d K B V A i b ⊟ Y i b) = 𝟎 := by
    simp only [span, frobSq, sub_self_zero, zero_mul, finSum_zero]
  rw [zero, zero_add] at bound
  exact le_trans (le_add_of_nonneg_right (mul_nonneg hl (frobSq_nonneg d K W))) bound

theorem exact_refit_iff (A : Fin K → Fin B → R) (Y : Fin d → Fin B → R)
    (W : Fin d → Fin K → R) (h : Normal A Y 𝟎 W) :
    matMul d K B W A = Y ↔ ∃ V, matMul d K B V A = Y := by
  refine ⟨fun eq => ⟨W, eq⟩, ?_⟩
  rintro ⟨V, span⟩
  have bound := refit_residual (le_refl 𝟎) h V span
  rw [zero_mul] at bound
  have z := frobSq_eq_zero (le_antisymm bound (frobSq_nonneg _ _ _))
  funext i b; exact sub_eq_zero (z i b)

end Regression

section Coupling
variable {N K d B : Nat}

def mixture (m : Fin N → R) (F : Fin N → Fin d → Fin B → R) :=
  fun i b => finSum N (fun j => m j ⊠ F j i b)

def envelope (T : Fin K → Fin N → R) (F : Fin N → Fin d → Fin B → R)
    (G : Fin K → Fin d → Fin B → R) :=
  fun i b => finSum K (fun k => finSum N (fun j =>
    T k j ⊠ absR (G k i b ⊟ F j i b)))

/-- Componentwise coupling of full output contributions. The resulting
    squared envelope bounds the total error over outputs AND calibration points. -/
theorem vector_coupling (m : Fin N → R) (n : Fin K → R) (T : Fin K → Fin N → R)
    (ht : ∀ k j, 𝟎 ≼ T k j) (hc : ∀ j, finSum K (fun k => T k j) = m j)
    (hr : ∀ k, finSum N (T k) = n k)
    (F : Fin N → Fin d → Fin B → R) (G : Fin K → Fin d → Fin B → R) :
    frobSq d B (fun i b => mixture n G i b ⊟ mixture m F i b) ≼
    frobSq d B (envelope T F G) := by
  apply finSum_le_finSum; intro i
  apply finSum_le_finSum; intro b
  let x := mixture n G i b ⊟ mixture m F i b
  let y := envelope T F G i b
  have h : absR x ≼ y := by
    have aux := kantorovich_rubinstein_functional_bound K N (fun a : R => a) 𝟏
      (fun a b => by rw [one_mul]; exact le_refl _) n m (fun j k => T k j)
      (fun j k => ht k j) hr hc (fun k => G k i b) (fun j => F j i b)
    rw [one_mul, finSum_swap N K] at aux
    exact aux
  have hx := abs_nonneg x
  have hy := le_trans hx h
  have hsq : x ⊠ x = absR x ⊠ absR x := by rw [← abs_mul, abs_of_nonneg (sq_nonneg x)]
  change x ⊠ x ≼ y ⊠ y
  rw [hsq]
  apply le_trans (mul_le_mul_of_nonneg_left hx h)
  rw [mul_comm (absR x)]
  exact mul_le_mul_of_nonneg_left hy h

/-- A transport certificate for a reference readout V transfers to the fitted
    readout W. The teacher and candidate may use different input streams. -/
theorem coupled_refit (m : Fin N → R) (n : Fin K → R) (T : Fin K → Fin N → R)
    (ht : ∀ k j, 𝟎 ≼ T k j) (hc : ∀ j, finSum K (fun k => T k j) = m j)
    (hr : ∀ k, finSum N (T k) = n k)
    (F : Fin N → Fin d → Fin B → R) (G : Fin K → Fin d → Fin B → R)
    (A : Fin K → Fin B → R) (W V : Fin d → Fin K → R)
    (candidate : matMul d K B V A = mixture n G)
    (lam : R) (hl : 𝟎 ≼ lam) (h : Normal A (mixture m F) lam W) :
    galerkinObj d K B A (mixture m F) lam W ≼
      frobSq d B (envelope T F G) ⊞ lam ⊠ frobSq d K V := by
  apply le_trans (refit_optimal hl h V).1
  unfold galerkinObj
  rw [candidate]
  exact add_le_add (vector_coupling m n T ht hc hr F G) (le_refl _)

end Coupling

/-- Derive the recurrence from separate stability and same-input approximation
    estimates. No metric beyond the triangle inequality is needed. -/
theorem stream_bound {X : Type} (dist : X → X → R)
    (triangle : ∀ x y z, dist x z ≼ dist x y ⊞ dist y z)
    (teacher student : Nat → X → X) (x z : Nat → X)
    (tx : ∀ k, x (k+1) = teacher k (x k)) (sz : ∀ k, z (k+1) = student k (z k))
    (init : dist (x 0) (z 0) ≼ 𝟎) (lip eps : Nat → R)
    (hl : ∀ k, 𝟎 ≼ lip k)
    (stable : ∀ k a b, dist (teacher k a) (teacher k b) ≼ lip k ⊠ dist a b)
    (localErr : ∀ k, dist (teacher k (z k)) (student k (z k)) ≼ eps k)
    (L : Nat) :
    dist (x L) (z L) ≼ driftBound L (fun i => lip i.val) (fun i => eps i.val) := by
  apply sequential_drift_bound L lip eps (fun k => dist (x k) (z k)) hl init
  intro k
  rw [tx k, sz k]
  exact le_trans (triangle _ (teacher k (z k)) _) (add_le_add (stable k _ _) (localErr k))

theorem le_cancel_left {a b c : R} (h : a ⊞ b ≼ a ⊞ c) : b ≼ c := by
  have h' := add_le_add (le_refl (⊖ a)) h
  rw [← add_assoc, ← add_assoc, add_comm (⊖ a), add_neg_cancel, zero_add, zero_add] at h'
  exact h'

/-- Single-coordinate gap for cost K + β S/K, with K*² = β S.
    Inverses are explicit to keep the formalization independent of a field library. -/
theorem width_gap (x y r t s p : R) (xr : x ⊠ r = 𝟏) (yt : y ⊠ t = 𝟏)
    (stat : p ⊠ s = y ⊠ y) :
    x ⊞ p ⊠ (s ⊠ r) = (y ⊞ p ⊠ (s ⊠ t)) ⊞ (x ⊟ y) ⊠ (x ⊟ y) ⊠ r := by
  rw [← mul_assoc p, ← mul_assoc p, stat, mul_assoc y y t, yt, mul_one]
  have h : (x ⊠ y) ⊠ r = y := by rw [mul_comm x y, mul_assoc, xr, mul_one]
  rw [sq_sub_expand, sub, right_distrib, neg_mul, right_distrib, right_distrib,
    h, mul_assoc x x r, xr, mul_one]
  exact (add_sub_restore _ _).symm

/-- Across all layers, a feasible rival cannot use less total width.
    Equal width under the same or smaller distortion forces equality at every layer. -/
theorem finite_width_optimality {L : Nat} (x y r t s : Fin L → R) (p : R)
    (hp : 𝟎 ≼ p) (hr : ∀ i, 𝟎 ≼ r i) (nz : ∀ i, r i ≠ 𝟎)
    (xr : ∀ i, x i ⊠ r i = 𝟏) (yt : ∀ i, y i ⊠ t i = 𝟏)
    (stat : ∀ i, p ⊠ s i = y i ⊠ y i)
    (budget : finSum L (fun i => s i ⊠ r i) ≼ finSum L (fun i => s i ⊠ t i)) :
    finSum L y ≼ finSum L x ∧ (finSum L y = finSum L x → y = x) := by
  let gap := fun i => (x i ⊟ y i) ⊠ (x i ⊟ y i) ⊠ r i
  have hg : ∀ i, 𝟎 ≼ gap i := fun i => mul_nonneg (sq_nonneg _) (hr i)
  have point : finSum L (fun i => x i ⊞ p ⊠ (s i ⊠ r i)) =
      finSum L (fun i => (y i ⊞ p ⊠ (s i ⊠ t i)) ⊞ gap i) :=
    finSum_congr (fun i => width_gap _ _ _ _ _ _ (xr i) (yt i) (stat i))
  rw [finSum_add, finSum_add, finSum_add, ← finSum_mul_left, ← finSum_mul_left] at point
  have lower : finSum L y ⊞ finSum L gap ≼ finSum L x := by
    apply le_cancel_left (a := p ⊠ finSum L (fun i => s i ⊠ t i))
    rw [← add_assoc, add_comm _ (finSum L y), ← point, add_comm _ (finSum L x)]
    exact add_le_add (le_refl _) (mul_le_mul_of_nonneg_left hp budget)
  refine ⟨le_trans (le_add_of_nonneg_right (finSum_nonneg hg)) lower, ?_⟩
  intro tie
  rw [← tie] at lower
  have z : finSum L gap ≼ 𝟎 := by
    apply le_cancel_left (a := finSum L y)
    rw [add_zero]; exact lower
  have each := finSum_eq_zero_of_nonneg hg (le_antisymm z (finSum_nonneg hg))
  funext i
  exact (sub_eq_zero (sq_eq_zero ((mul_eq_zero (each i)).resolve_right (nz i)))).symm

section Network
variable {d N K B : Nat}

theorem compose_readout (U : Fin d → Fin N → R) (P : Fin N → Fin K → R)
    (A : Fin K → Fin B → R) :
    matMul d K B (matMul d N K U P) A = matMul d N B U (matMul N K B P A) := by
  funext i b
  simp only [matMul, finSum_mul_left, finSum_mul_right, mul_assoc]
  exact finSum_swap K N _

theorem pick (n : Nat) (f : Fin n → R) (k : Fin n) :
      finSum n (fun j => f j ⊠ (if j = k then 𝟏 else 𝟎)) = f k := by
  induction n with
  | zero => exact Fin.elim0 k
  | succ n ih =>
    have ne (a : Fin n) : a.castSucc ≠ Fin.last n := fun eq =>
      Nat.ne_of_lt a.isLt (congrArg Fin.val eq)
    have rev (a : Fin n) : Fin.last n ≠ a.castSucc := Ne.symm (ne a)
    have inj (a b : Fin n) : a.castSucc = b.castSucc ↔ a = b :=
      ⟨fun eq => Fin.ext (congrArg (@Fin.val (n+1)) eq), fun eq => congrArg Fin.castSucc eq⟩
    refine Fin.lastCases ?_ (fun j => ?_) k
    · simp [finSum, ne, mul_zero, finSum_zero, mul_one, zero_add]
    · simp [finSum, rev, inj, mul_zero, add_zero]
      exact ih (fun a => f a.castSucc) j

/-- H is a supplied left inverse of the regularized Gram matrix. The
    explicit readout (YAᵀ)H therefore satisfies the primal system. -/
theorem closed_form_normal (A : Fin K → Fin B → R) (Y : Fin d → Fin B → R)
    (H : Fin K → Fin K → R) (lam : R)
    (inv : ∀ l k, finSum K (fun j => H l j ⊠ dot B (A j) (A k)) ⊞ lam ⊠ H l k =
      if l = k then 𝟏 else 𝟎) :
    Normal A Y lam (matMul d K K (pull Y A) H) := by
  apply primal_normal
  intro i k
  let G := fun j k => dot B (A j) (A k)
  let F := pull Y A
  change matMul d K K (matMul d K K F H) G i k ⊞ lam ⊠ matMul d K K F H i k = F i k
  rw [compose_readout]
  calc
    _ = finSum K (fun l => F i l ⊠ (matMul K K K H G l k ⊞ lam ⊠ H l k)) := by
      change finSum K (fun l => F i l ⊠ matMul K K K H G l k) ⊞
        lam ⊠ finSum K (fun l => F i l ⊠ H l k) = _
      rw [finSum_mul_left, ← finSum_add]
      apply finSum_congr; intro l
      rw [left_distrib, ← mul_assoc lam, mul_comm lam, mul_assoc]
    _ = F i k := by
      have h (l : Fin K) : matMul K K K H G l k ⊞ lam ⊠ H l k =
          if l = k then 𝟏 else 𝟎 := inv l k
      simp only [h]
      exact pick K (F i) k

/-- At a solution the residual Gram plus the penalty Gram equals
    (Y - WA)Yᵀ. This holds entrywise, before applying any output weighting. -/
theorem residual_gram (A : Fin K → Fin B → R) (Y : Fin d → Fin B → R)
    (W : Fin d → Fin K → R) (lam : R) (h : Normal A Y lam W)
    (i j : Fin d) :
    let E := fun a b => matMul d K B W A a b ⊟ Y a b
    dot B (E i) (E j) ⊞ lam ⊠ dot K (W i) (W j) =
      dot B (fun b => Y i b ⊟ matMul d K B W A i b) (Y j) := by
  intro E
  have prod : dot B (E i) (matMul d K B W A j) ⊞ lam ⊠ dot K (W i) (W j) = 𝟎 := by
    have adj : dot B (E i) (matMul d K B W A j) =
        finSum K (fun k => dot B (E i) (A k) ⊠ W j k) := by
      simp only [dot, matMul, finSum_mul_left, finSum_mul_right, mul_assoc]
      rw [finSum_swap B K]
      apply finSum_congr; intro k
      apply finSum_congr; intro b
      rw [mul_comm (W j k)]
    rw [adj]
    change _ ⊞ lam ⊠ finSum K (fun k => W i k ⊠ W j k) = 𝟎
    rw [finSum_mul_left, ← finSum_add, ← finSum_zero K]
    apply finSum_congr; intro k
    rw [← mul_assoc lam, ← right_distrib]
    have hk : dot B (E i) (A k) ⊞ lam ⊠ W i k = 𝟎 := h i k
    rw [hk, zero_mul]
  have split : dot B (E i) (E j) =
      dot B (E i) (matMul d K B W A j) ⊞ dot B (fun b => Y i b ⊟ matMul d K B W A i b) (Y j) := by
    unfold dot
    rw [← finSum_add]
    apply finSum_congr; intro b
    have swap (u v : R) : u ⊟ v = ⊖ (v ⊟ u) := by
      apply add_left_cancel (a := v ⊟ u)
      rw [add_neg_cancel, sub, sub, add_assoc, ← add_assoc (⊖ u), add_comm (⊖ u),
          add_neg_cancel, zero_add, add_neg_cancel]
    dsimp only
    rw [swap (Y i b)]
    change E i b ⊠ (matMul d K B W A j b ⊟ Y j b) = _ ⊞ (⊖ (E i b)) ⊠ Y j b
    rw [sub, left_distrib, mul_neg, neg_mul]
  rw [split, add_assoc, add_comm _ (lam ⊠ _), ← add_assoc, prod, zero_add]

/-- Any given left inverse of the student design provides an explicit
    exact readout for arbitrary teacher outputs when λ = 0. -/
theorem exact_with_inverse (A : Fin K → Fin B → R) (Z : Fin B → Fin K → R)
    (inv : ∀ b j, matMul B K B Z A j b = if j = b then 𝟏 else 𝟎)
    (Y : Fin d → Fin B → R) (W : Fin d → Fin K → R) (h : Normal A Y 𝟎 W) :
    matMul d K B W A = Y := by
  apply (exact_refit_iff A Y W h).2
  refine ⟨matMul d B K Y Z, ?_⟩
  rw [compose_readout]
  funext i b
  change finSum B (fun j => Y i j ⊠ matMul B K B Z A j b) = Y i b
  simp only [inv]
  exact pick B (Y i) b

/-- P can encode hard assignments or fractional redistribution. For each
    original neuron use its actual output weight and activation mismatch. -/
theorem assignment_refit (U : Fin d → Fin N → R) (P : Fin N → Fin K → R)
    (H : Fin N → Fin B → R) (A : Fin K → Fin B → R)
    (W : Fin d → Fin K → R) (lam : R) (hl : 𝟎 ≼ lam)
    (normal : Normal A (matMul d N B U H) lam W) :
    galerkinObj d K B A (matMul d N B U H) lam W ≼
      frobSq d B (fun i b => finSum N (fun j =>
        absR (U i j) ⊠ absR (matMul N K B P A j b ⊟ H j b))) ⊞
      lam ⊠ frobSq d K (matMul d N K U P) := by
  apply le_trans (refit_optimal hl normal (matMul d N K U P)).1
  unfold galerkinObj
  rw [compose_readout]
  apply add_le_add _ (le_refl _)
  apply finSum_le_finSum; intro i
  apply finSum_le_finSum; intro b
  let e := fun j => matMul N K B P A j b ⊟ H j b
  let x := matMul d N B U (matMul N K B P A) i b ⊟ matMul d N B U H i b
  let y := finSum N (fun j => absR (U i j) ⊠ absR (e j))
  have hx : x = finSum N (fun j => U i j ⊠ e j) := by
    unfold x e
    simp only [matMul, sub, left_distrib, mul_neg, finSum_add, finSum_neg]
  have bound : absR x ≼ y := by
    rw [hx]
    apply le_trans (abs_finSum_le _ _)
    apply finSum_le_finSum; intro j
    rw [abs_mul]; exact le_refl _
  change x ⊠ x ≼ y ⊠ y
  have sq : x ⊠ x = absR x ⊠ absR x := by rw [← abs_mul, abs_of_nonneg (sq_nonneg x)]
  rw [sq]
  apply le_trans (mul_le_mul_of_nonneg_left (abs_nonneg x) bound)
  rw [mul_comm (absR x)]
  exact mul_le_mul_of_nonneg_left (le_trans (abs_nonneg x) bound) bound

end Network

/-- With positive ridge, a nonzero target cannot be fitted exactly at a
    stationary point. This distinguishes shrinkage from exact recovery. -/
theorem ridge_exact_only_zero {d K B : Nat} (A : Fin K → Fin B → R)
    (Y : Fin d → Fin B → R) (W : Fin d → Fin K → R) (lam : R)
    (nz : lam ≠ 𝟎) (h : Normal A Y lam W) (fit : matMul d K B W A = Y) :
    ∀ i b, Y i b = 𝟎 := by
  have hz (i : Fin d) (k : Fin K) : W i k = 𝟎 := by
    have e := h i k
    simp only [fit, sub_self_zero, zero_mul, finSum_zero, zero_add] at e
    exact (mul_eq_zero e).resolve_left nz
  intro i b
  rw [← fit]
  simp only [matMul, hz, zero_mul, finSum_zero]
end Algebra
#print axioms whitened_metric_isometry
#print axioms kantorovich_rubinstein_functional_bound
#print axioms vector_coupling
#print axioms closed_form_normal
#print axioms residual_gram
#print axioms primal_normal
#print axioms dual_normal
#print axioms Normal.direction
#print axioms galerkin_pullback_global_optimality
#print axioms galerkin_pullback_uniqueness
#print axioms refit_optimal
#print axioms coupled_refit
#print axioms assignment_refit
#print axioms refit_residual
#print axioms exact_refit_iff
#print axioms exact_with_inverse
#print axioms ridge_exact_only_zero
#print axioms sequential_drift_bound
#print axioms stream_bound
#print axioms width_gap
#print axioms finite_width_optimality
end CoalgebraicQuotienting
