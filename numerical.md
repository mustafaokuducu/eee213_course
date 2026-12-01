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

**Jacobian (derived by hand)**, with g(V) = (I_S/(n·V_T))·exp(V/(n·V_T)) in A/V:

| | ∂/∂V1 | ∂/∂V2 |
|---|---|---|
| f1 | −1/R1 − 1/R2 − g(V1) | 1/R2 |
| f2 | 1/R2 | −1/R2 − g(V2) |

Every entry has the unit A/V (siemens).

*Sections 3–6 (method, results, verification, interpretation) follow in Week 11.*

[Back to home](index.md)
