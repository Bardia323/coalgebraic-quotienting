/-
  Coalgebraic Quotienting of Neural Networks via Optimal Transport
  and Self-Healing Galerkin Pullbacks — Machine-Checked Lean 4 Formalization

  Author: Bardia Shahrestani
  Acknowledgment: AI coding tools (Gemini) were used to assist with Lean 4 formalization.
  Toolchain: Lean 4.14.0 (self-contained, zero external dependencies, zero `sorry`)

  Formalizes and machine-checks the core algebraic pillars of the paper:
    1. Whitened Metric Isometry (Section 4.1)
    2. FinStoch Kantorovich–Rubinstein Scalar Functional Distortion Bound (Proposition 4.1)
    3. Galerkin Pullback Global Optimality & Strict Uniqueness in Hilbert Space (Section 5)
    4. Lawvere-Enriched Lax Functor Compositional Drift & Decoupled Reset Corollary (Section 6)
    5. Algebraic Optimality & Equality Characterization of the γ = 1 Catenoid Stationary Point (Appendix A)
-/

namespace CoalgebraicQuotienting

/-- Minimal ordered integral domain interface (satisfied by ℝ and ℚ). -/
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
    THEOREM 2: KANTOROVICH–RUBINSTEIN / W₁ SCALAR FUNCTIONAL DISTORTION BOUND
    (Proposition 4.1 core step: non-negative forward-backward masses m_i, m̄_k ≥ 0
     coupled by a FinStoch transport plan T ∈ Π(μ, ν))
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
    THEOREM 4: LAWVERE-ENRICHED LAX FUNCTOR DRIFT BOUND & DECOUPLED RESET (Section 6)
    =========================================================================== -/

/-- Recursive compositional drift upper bound over L layers in ([0,∞], ≥, +, 0). -/
def driftBound : (L : Nat) → (Fin L → R) → (Fin L → R) → R
  | 0, _, _ => 𝟎
  | n + 1, lip, eps =>
      lip (Fin.last n) ⊠ driftBound n (fun i => lip i.castSucc) (fun i => eps i.castSucc) ⊞ eps (Fin.last n)

/-- Lawvere-metric sequential composition bound: if each layer ℓ satisfies
    d(y_ℓ, y_ℓ') ≤ L_ℓ · d(x_ℓ, x_ℓ') + ε_ℓ, then final error ≤ driftBound L lip eps. -/
theorem lax_functor_drift_bound
    (L : Nat) (lip eps err : Nat → R)
    (hLip : ∀ k, 𝟎 ≼ lip k)
    (hInit : err 0 ≼ 𝟎)
    (hStep : ∀ k, err (k + 1) ≼ (lip k ⊠ err k) ⊞ eps k) :
    err L ≼ driftBound L (fun i => lip i.val) (fun i => eps i.val) := by
  induction L with
  | zero => exact hInit
  | succ n ih =>
    simp only [driftBound, Fin.val_last, Fin.val_castSucc]
    have hmul := OrderedCommRing.mul_le_mul_of_nonneg_left (hLip n) ih
    exact OrderedCommRing.le_trans (hStep n)
      (OrderedCommRing.add_le_add hmul (OrderedCommRing.le_refl (eps n)))

/-- Algebraic corollary for decoupled teacher-student streaming: when layer ℓ's
    Galerkin pullback anchors directly to teacher output Y_ℓ (zero Lipschitz
    amplification of upstream drift) with local residual ≤ δ_ℓ, outgoing drift ≤ δ_ℓ. -/
theorem self_healing_drift_reset
    (upstream_drift local_residual δ_l : R)
    (hHeal : local_residual ≼ δ_l) :
    (𝟎 ⊠ upstream_drift) ⊞ local_residual ≼ δ_l := by
  rw [zero_mul, OrderedCommRing.zero_add]
  exact hHeal

/-! ===========================================================================
    THEOREM 5: ALGEBRAIC OPTIMALITY OF THE γ = 1 CATENOID STATIONARY POINT
    (Appendix A, Proposition A.1 special case γ = 1, cleared of K · K* > 0)
    =========================================================================== -/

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

theorem asymmetric_catenoid_variational_optimality (K K_star : R) :
    (K ⊠ K_star) ⊞ (K ⊠ K_star) ≼ (K ⊠ K) ⊞ (K_star ⊠ K_star) := by
  have hsq : 𝟎 ≼ (K ⊟ K_star) ⊠ (K ⊟ K_star) := OrderedCommRing.sq_nonneg (K ⊟ K_star)
  rw [sq_sub_expand] at hsq
  have hadd := OrderedCommRing.add_le_add hsq (OrderedCommRing.le_refl ((K ⊠ K_star) ⊞ (K ⊠ K_star)))
  rw [OrderedCommRing.zero_add] at hadd
  simp only [sub] at hadd
  rw [OrderedCommRing.add_assoc, OrderedCommRing.add_comm (⊖ ((K ⊠ K_star) ⊞ (K ⊠ K_star))),
      OrderedCommRing.add_neg_cancel, add_zero] at hadd
  exact hadd

theorem asymmetric_catenoid_equality_iff (K K_star : R) :
    ((K ⊠ K_star) ⊞ (K ⊠ K_star) = (K ⊠ K) ⊞ (K_star ⊠ K_star)) ↔ K = K_star := by
  constructor
  · intro h
    have h0 : (K ⊟ K_star) ⊠ (K ⊟ K_star) = 𝟎 := by
      rw [sq_sub_expand, ← h]
      exact OrderedCommRing.add_neg_cancel _
    exact sub_eq_zero (sq_eq_zero h0)
  · intro h
    subst h
    rfl

end Algebra

-- Print verified axiom dependencies (confirms zero `sorry` / `sorryAx`)
#print axioms whitened_metric_isometry
#print axioms kantorovich_rubinstein_functional_bound
#print axioms galerkin_pullback_global_optimality
#print axioms galerkin_pullback_uniqueness
#print axioms lax_functor_drift_bound
#print axioms self_healing_drift_reset
#print axioms asymmetric_catenoid_variational_optimality
#print axioms asymmetric_catenoid_equality_iff

end CoalgebraicQuotienting