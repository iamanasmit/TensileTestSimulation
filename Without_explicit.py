import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# -----------------------------
# PARAMETERS
# -----------------------------
N = 10
K = 250.0          # MPa
n = 0.24
dt = 0.1           # s
edot1 = 0.01       # 1/s
beta = 0.99
A_ref = 30.0       # mm^2
n_steps = 200
eps_init = 1e-6

# -----------------------------
# INITIAL AREAS
# -----------------------------
A0 = np.full(N, A_ref)
A0[0] = beta * A_ref   # weak element = element 1

# -----------------------------
# INITIAL STRAINS
# -----------------------------
eps = np.full(N, eps_init)

# -----------------------------
# ROOT SOLVER
# -----------------------------
def bisect_root(func, a, b, tol=1e-12, max_iter=200):
    fa = func(a)
    fb = func(b)
    if fa * fb > 0:
        return None
    for _ in range(max_iter):
        c = 0.5 * (a + b)
        fc = func(c)
        if abs(fc) < tol or abs(b - a) < tol:
            return c
        if fa * fc < 0:
            b, fb = c, fc
        else:
            a, fa = c, fc
    return 0.5 * (a + b)

def find_root_by_scan(func, xmin=1e-12, xmax=5.0, nscan=5000):
    xs = np.linspace(xmin, xmax, nscan)
    vals = [func(x) for x in xs]
    for i in range(len(xs) - 1):
        if vals[i] == 0:
            return xs[i]
        if vals[i] * vals[i+1] < 0:
            return bisect_root(func, xs[i], xs[i+1])
    return None

# histories
time_hist = []
eps_hist = []
edot_hist = []
sigma_hist = []
A_hist = []
P_hist = []

for step in range(n_steps):
    # -----------------------------
    # Step 1: update element 1 from BC
    # -----------------------------
    eps_new = np.zeros(N)
    eps_new[0] = eps[0] + edot1 * dt

    # -----------------------------
    # Step 2: enforce main governing eqn exactly
    # A_i^0 exp(-eps_i) eps_i^n = A_1^0 exp(-eps_1) eps_1^n
    # -----------------------------
    rhs = A0[0] * np.exp(-eps_new[0]) * (eps_new[0] ** n)

    for i in range(1, N):
        def f(x, Ai=A0[i], rhs_val=rhs):
            return Ai * np.exp(-x) * (x ** n) - rhs_val

        root = find_root_by_scan(f, xmin=1e-12, xmax=5.0, nscan=6000)

        if root is None:
            print(f"No root found for element {i+1} at step {step}.")
            eps_new[i] = eps[i]
        else:
            eps_new[i] = root

    # -----------------------------
    # Step 3: compute strain rates from increment
    # -----------------------------
    edot = (eps_new - eps) / dt

    # overwrite
    eps = eps_new.copy()

    # -----------------------------
    # Updated areas, stress, force
    # -----------------------------
    A = A0 * np.exp(-eps)
    sigma = K * (eps ** n)
    P_each = sigma * A
    P = P_each[0]   # all should be same, use element 1

    force_spread = np.max(P_each) - np.min(P_each)
    print(f"Step {step}: force spread = {force_spread:.6e}")

    # store
    time_hist.append((step + 1) * dt)
    eps_hist.append(eps.copy())
    edot_hist.append(edot.copy())
    sigma_hist.append(sigma.copy())
    A_hist.append(A.copy())
    P_hist.append(P)

    # stop near instability
    if np.any(eps >= 0.999 * n):
        print(f"Stopped at step {step} because strain approached n.")
        break

# convert to arrays
time_hist = np.array(time_hist)
eps_hist = np.array(eps_hist)
edot_hist = np.array(edot_hist)
sigma_hist = np.array(sigma_hist)
A_hist = np.array(A_hist)
P_hist = np.array(P_hist)

# -----------------------------
# TABLE
# -----------------------------
rows = []
for k, t in enumerate(time_hist):
    row = {
        "time_s": t,
        "force_N": P_hist[k],
        "force_spread_N": np.max(sigma_hist[k] * A_hist[k]) - np.min(sigma_hist[k] * A_hist[k]),
    }
    for i in range(N):
        row[f"eps_{i+1}"] = eps_hist[k, i]
        row[f"edot_{i+1}"] = edot_hist[k, i]
        row[f"sigma_{i+1}_MPa"] = sigma_hist[k, i]
        row[f"area_{i+1}_mm2"] = A_hist[k, i]
        row[f"force_{i+1}_N"] = sigma_hist[k, i] * A_hist[k, i]
    rows.append(row)

df = pd.DataFrame(rows)
df.to_csv("no_rate_explicit_table.csv", index=False)
print(df.head())

# -----------------------------
# PLOTS
# -----------------------------
colors = [plt.cm.tab10(i) for i in range(N)]
linestyles = ["-", "--", "-.", ":", "-", "--", "-.", ":", "-", "--"]
linewidths = [2.5 if i == 0 else 1.2 for i in range(N)]

plt.figure(figsize=(8, 5))
for i in range(N):
    plt.plot(time_hist, eps_hist[:, i], label=f"E{i+1}",
             color=colors[i], linestyle=linestyles[i], linewidth=linewidths[i])
plt.xlabel("Time (s)")
plt.ylabel("True strain")
plt.title("Without rate sensitivity: Strain vs Time")
plt.grid(True)
plt.legend(ncol=2, fontsize=8)
plt.savefig("no_rate_explicit_strain_vs_time.png", dpi=150, bbox_inches="tight")
plt.show()

plt.figure(figsize=(8, 5))
for i in range(N):
    plt.plot(time_hist, edot_hist[:, i], label=f"E{i+1}",
             color=colors[i], linestyle=linestyles[i], linewidth=linewidths[i])
plt.xlabel("Time (s)")
plt.ylabel("Strain rate (1/s)")
plt.title("Without rate sensitivity: Strain Rate vs Time")
plt.grid(True)
plt.legend(ncol=2, fontsize=8)
plt.savefig("no_rate_explicit_strainrate_vs_time.png", dpi=150, bbox_inches="tight")
plt.show()

plt.figure(figsize=(8, 5))
for i in range(N):
    plt.plot(time_hist, sigma_hist[:, i], label=f"E{i+1}",
             color=colors[i], linestyle=linestyles[i], linewidth=linewidths[i])
plt.xlabel("Time (s)")
plt.ylabel("Stress (MPa)")
plt.title("Without rate sensitivity: Stress vs Time")
plt.grid(True)
plt.legend(ncol=2, fontsize=8)
plt.savefig("no_rate_explicit_stress_vs_time.png", dpi=150, bbox_inches="tight")
plt.show()

plt.figure(figsize=(7, 5))
plt.plot(time_hist, P_hist, linewidth=2)
plt.xlabel("Time (s)")
plt.ylabel("Force (N)")
plt.title("Without rate sensitivity: Force vs Time")
plt.grid(True)
plt.savefig("no_rate_explicit_force_vs_time.png", dpi=150, bbox_inches="tight")
plt.show()

plt.figure(figsize=(8, 5))
for i in range(N):
    plt.plot(eps_hist[:, i], sigma_hist[:, i], label=f"E{i+1}",
             color=colors[i], linestyle=linestyles[i], linewidth=linewidths[i])
plt.xlabel("True strain")
plt.ylabel("True stress (MPa)")
plt.title("Without rate sensitivity: Stress-Strain")
plt.grid(True)
plt.legend(ncol=2, fontsize=8)
plt.savefig("no_rate_explicit_stress_strain.png", dpi=150, bbox_inches="tight")
plt.show()