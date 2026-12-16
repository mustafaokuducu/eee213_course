"""EEE213 numerical problem #2 - two-diode circuit, solved with Newton's method.

Run from the repository folder:  python code/numerical.py
Prints: parameters, finite-difference Jacobian check, Newton iteration table,
        result, independent check (bisection on a reduced equation).
Writes: figures/newton_convergence.png
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------- parameters (see numerical.md, section 1) ----------
VS = 5.0        # source voltage (V)
R1 = 1000.0     # resistor R1 (ohm)
R2 = 1000.0     # resistor R2 (ohm)
IS = 1e-14      # diode saturation current (A)
n = 1.0         # ideality factor (-)
VT = 0.02585    # thermal voltage at 300 K (V)


def diode(v):
    """Shockley diode current (A) at voltage v (V)."""
    return IS * (np.exp(v / (n * VT)) - 1)


def diode_slope(v):
    """d(diode current)/dv (A/V), derived by hand."""
    return IS / (n * VT) * np.exp(v / (n * VT))


def F(x):
    """Residuals f1, f2 (A): KCL at node 1 and node 2. x = [V1, V2] in V."""
    v1, v2 = x
    f1 = (VS - v1) / R1 - diode(v1) - (v1 - v2) / R2
    f2 = (v1 - v2) / R2 - diode(v2)
    return np.array([f1, f2])


def J(x):
    """Jacobian (A/V), derived by hand."""
    v1, v2 = x
    return np.array([[-1 / R1 - 1 / R2 - diode_slope(v1), 1 / R2],
                     [1 / R2, -1 / R2 - diode_slope(v2)]])


print("Two-diode circuit: VS = 5 V, R1 = R2 = 1000 ohm, IS = 1e-14 A, n = 1, VT = 0.02585 V")

# ---------- check 1: finite-difference Jacobian, h = 1e-6 V ----------
x0 = np.array([0.7, 0.6])     # starting value (V)
h = 1e-6
J_fd = np.column_stack([(F(x0 + h * e) - F(x0)) / h for e in np.eye(2)])
print("\nFinite-difference check at x0 = (0.7, 0.6) V, h = 1e-6 V")
print("hand Jacobian (A/V):\n", J(x0))
print("finite-difference Jacobian (A/V):\n", J_fd)
print(f"max difference: {np.abs(J(x0) - J_fd).max():.2e} A/V")

# ---------- Newton's method ----------
tol, max_iter = 1e-10, 50
x = x0.copy()
history = [np.abs(F(x)).max()]
print("\nNewton iteration table")
print(" k |    V1 (V)     |    V2 (V)     | max|f| (A) | ||dx|| (V)")
print(f" 0 | {x[0]:.10f} | {x[1]:.10f} | {history[0]:.2e} |     -")
converged = False
for k in range(1, max_iter + 1):
    dx = np.linalg.solve(J(x), -F(x))     # solve J dx = -f
    x = x + dx
    res = np.abs(F(x)).max()
    step = np.linalg.norm(dx)
    history.append(res)
    print(f"{k:2d} | {x[0]:.10f} | {x[1]:.10f} | {res:.2e} | {step:.2e}")
    if res < tol and step < tol:
        converged = True
        break
if not converged:
    print(f"FAILED: no convergence in {max_iter} iterations")

V1, V2 = x
print(f"\nResult: V1 = {V1:.6f} V, V2 = {V2:.6f} V after {k} iterations")
print(f"current in R1 = {(VS - V1) / R1 * 1e3:.4f} mA, current in R2 = {(V1 - V2) / R2 * 1e3:.4f} mA")
print(f"current in D1 = {diode(V1) * 1e3:.4f} mA, current in D2 = {diode(V2) * 1e3:.4f} mA, "
      f"V1 - V2 = {V1 - V2:.4f} V")
print(f"diode voltage change for a tenfold change in current or I_S: n*VT*ln(10) = "
      f"{n * VT * np.log(10) * 1e3:.1f} mV")

# ---------- check 2 (independent): bisection on a reduced equation ----------
# From KCL at node 2: V1 = V2 + R2*diode(V2). Put this into KCL at node 1:
#   g(V2) = (VS - V1)/R1 - diode(V1) - diode(V2) = 0, one unknown, no Jacobian.
def g(v2):
    v1 = v2 + R2 * diode(v2)
    return (VS - v1) / R1 - diode(v1) - diode(v2)


lo, hi = 0.0, 0.7            # g(0) > 0 and g(0.7) < 0, so the root is inside
for _ in range(200):
    mid = (lo + hi) / 2
    if g(lo) * g(mid) <= 0:
        hi = mid
    else:
        lo = mid
    if hi - lo < 1e-13:
        break
V2_b = (lo + hi) / 2
V1_b = V2_b + R2 * diode(V2_b)
print("\nIndependent check: bisection on the reduced equation g(V2) = 0, bracket [0, 0.7] V")
print(f"bisection: V1 = {V1_b:.6f} V, V2 = {V2_b:.6f} V")
print(f"agreement with Newton: |dV1| = {abs(V1 - V1_b):.1e} V, |dV2| = {abs(V2 - V2_b):.1e} V")
print(f"KCL check: I(R1) - I(D1) - I(D2) = {(VS - V1) / R1 - diode(V1) - diode(V2):.1e} A")

# ---------- figure: residual against iteration ----------
fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
ax.semilogy(range(len(history)), history, marker="o", ms=8, lw=2, color="#257de0")
ax.axhline(tol, color="#888888", ls="--", lw=1)
ax.text(len(history) - 1, tol * 2.5, "tolerance 1e-10 A", ha="right", color="#555555")
ax.set_xlabel("Newton iteration k")
ax.set_ylabel("Largest residual max|f| (A)")
ax.set_xticks(range(len(history)))
ax.grid(axis="y", color="#eeeeee")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig("figures/newton_convergence.png")
print("\nfigure saved: figures/newton_convergence.png")
