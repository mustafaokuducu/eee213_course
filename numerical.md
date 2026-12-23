# Numerical problem — Two-diode circuit (problem #2)

## 1. Problem statement

**Circuit.** A DC source V_S drives resistor R1 into node 1. Diode D1 connects node 1 to ground. Resistor R2 connects node 1 to node 2, and diode D2 connects node 2 to ground.

```
 V_S ──R1──┬──R2──┬
           │      │
          D1     D2
           │      │
 GND ──────┴──────┘
        node 1  node 2
```

**Assumptions.** Both diodes are identical and follow the Shockley equation; the temperature is constant at 300 K; the diodes have no series resistance; the source and resistors are ideal; the circuit is in DC steady state.

| Item | Value | Unit | Source |
|---|---|---|---|
| Unknowns | V1, V2 (node voltages) | V | — |
| Source voltage V_S | 5 | V | stated assumption |
| Resistances R1, R2 | 1000 | Ω | stated assumption |
| Saturation current I_S | 1 × 10⁻¹⁴ | A | stated assumption (typical silicon junction) |
| Ideality factor n | 1 | — | stated assumption |
| Thermal voltage V_T = kT/q | 0.02585 | V | textbook value at 300 K |

**Question.** What are the node voltages V1 and V2, and the currents through R1 and R2?

## 2. Governing equations

Kirchhoff's current law at each node. Every term is a current in A (voltages in V, resistances in Ω, I_S in A):

- Node 1: f1(V1, V2) = (V_S − V1)/R1 − I_S·(exp(V1/(n·V_T)) − 1) − (V1 − V2)/R2 = 0
- Node 2: f2(V1, V2) = (V1 − V2)/R2 − I_S·(exp(V2/(n·V_T)) − 1) = 0

The residuals f1 and f2 are in A: they are the current that is not yet balanced at each node for trial values of V1 and V2.

**Jacobian (analytical)**, with g(V) = (I_S/(n·V_T))·exp(V/(n·V_T)) in A/V:

| | ∂/∂V1 | ∂/∂V2 |
|---|---|---|
| f1 | −1/R1 − 1/R2 − g(V1) | 1/R2 |
| f2 | 1/R2 | −1/R2 − g(V2) |

Derivation: a resistor term V/R has the derivative 1/R, and the diode term I_S·(exp(V/(n·V_T)) − 1) has the derivative g(V) by the chain rule. Differentiating f1 and f2 term by term gives the four entries.

Every entry has the unit A/V (siemens).

## 3. Method

- **Algorithm:** Newton's method for a system. At each step solve J·Δx = −f with `np.linalg.solve`, then x ← x + Δx, where x = (V1, V2).
- **Starting value:** x0 = (0.7, 0.6) V, a typical forward voltage of a silicon diode.
- **Convergence criterion:** stop when the largest residual (absolute value of f1, f2) < 10⁻¹⁰ A **and** ‖Δx‖ < 10⁻¹⁰ V; stop with a reported failure after 50 iterations.

Script: `code/numerical.py` — run with `python code/numerical.py` from the repository folder. Full output: [`code/numerical_output.txt`](code/numerical_output.txt).

## 4. Results

Newton iteration table, as printed by the script:

| k | V1 (V) | V2 (V) | max\|f\| (A) | ‖Δx‖ (V) |
|---|---|---|---|---|
| 0 | 0.7000000000 | 0.6000000000 | 1.56e-03 | – |
| 1 | 0.6930410882 | 0.5951758223 | 1.91e-04 | 8.47e-03 |
| 2 | 0.6919273989 | 0.5945414415 | 4.03e-06 | 1.28e-03 |
| 3 | 0.6919029384 | 0.5945300586 | 1.89e-09 | 2.70e-05 |
| 4 | 0.6919029269 | 0.5945300542 | 4.20e-16 | 1.23e-08 |
| 5 | 0.6919029269 | 0.5945300542 | 3.70e-18 | 2.66e-15 |

**Result:** V1 = 0.691903 V, V2 = 0.594530 V after 5 iterations. Current in R1 = 4.3081 mA, current in R2 = 0.0974 mA.

![Newton convergence](figures/newton_convergence.png)

*Figure 1. Largest absolute residual (A, log scale) against Newton iteration k for the two-diode circuit, starting from (0.7, 0.6) V. The residual falls from 1.56 × 10⁻³ A to 4.20 × 10⁻¹⁶ A in 4 iterations, and from iteration 2 the exponent roughly doubles each step: quadratic convergence.*

## 5. Verification

**Finite-difference check** at x0 = (0.7, 0.6) V with h = 10⁻⁶ V: the largest difference between the analytical Jacobian and the finite-difference Jacobian is **4.31 × 10⁻⁶ A/V**, of the order of h, so every Jacobian entry is confirmed (a wrong entry would give a difference of order 10⁻³ A/V or more).

**Independent check: bisection on a reduced equation.** KCL at node 2 gives V1 = V2 + R2·I_S·(exp(V2/(n·V_T)) − 1). Substituting into KCL at node 1 leaves one equation g(V2) = 0 in one unknown, solved by bisection on [0, 0.7] V. Bisection uses no Jacobian and no Newton step.

| Method | V1 (V) | V2 (V) |
|---|---|---|
| Newton | 0.691903 | 0.594530 |
| Bisection | 0.691903 | 0.594530 |
| Difference | 1.9 × 10⁻¹³ V | 4.0 × 10⁻¹⁴ V |

KCL at node 1 with the Newton result: I(R1) − I(D1) − I(D2) = 3.7 × 10⁻¹⁸ A.

## 6. Interpretation

**Physical meaning.** Diode D1 holds node 1 at 0.691903 V, the usual forward voltage of a silicon junction. Of the 4.3081 mA that flows through R1, 4.2107 mA goes through D1 and only 0.0974 mA reaches R2 and D2. D2 therefore sits 0.0974 V lower, at 0.594530 V: a diode's voltage changes by only n·V_T·ln 10 = 59.5 mV for every tenfold change in its current.

**Limitation.** The diode parameters I_S = 10⁻¹⁴ A and n = 1 are assumed, not taken from a datasheet. The voltages depend on them: a tenfold larger I_S would lower each diode voltage by n·V_T·ln 10 = 59.5 mV, and a real diode's series resistance and temperature change would shift them further.

[Back to home](index.md)
