import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# -----------------------------
# PARAMETERS
# -----------------------------
N = 10
K = 250.0          # MPa
n = 0.24
m = 0.08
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
# ROOT SOLVERS
# -----------------------------
def bisect_root(func, a, b, tol=1e-12, max_iter=300):
    fa = func(a)
    fb = func(b)

    if np.isnan(fa) or np.isnan(fb) or fa * fb > 0:
        return None

    for _ in range(max_iter):
        c = 0.5 * (a + b)
        fc = func(c)

        if np.isnan(fc):
            return None

        if abs(fc) < tol or abs(b - a) < tol:
            return c

        if fa * fc < 0:
            b, fb = c, fc
        else:
            a, fa = c, fc

    return 0.5 * (a + b)

def find_root_by_scan(func, xmin, xmax, nscan=8000):
    xs = np.linspace(xmin, xmax, nscan)
    vals = []

    for x in xs:
        try:
            vals.append(func(x))
        except Exception:
            vals.append(np.nan)

    for i in range(len(xs) - 1):
        f1 = vals[i]
        f2 = vals[i + 1]

        if np.isnan(f1) or np.isnan(f2):
            continue

        if f1 == 0:
            return xs[i]

        if f1 * f2 < 0:
            return bisect_root(func, xs[i], xs[i + 1])

    return None

# -----------------------------
# HISTORIES
# -----------------------------
time_hist = []
eps_hist = []
edot_hist = []
sigma_hist = []
A_hist = []
P_hist = []
force_spread_hist = []

# -----------------------------
# TIME LOOP
# -----------------------------
for step in range(n_steps):

    eps_new = np.zeros(N)

    # element 1 updated from BC
    eps_new[0] = eps[0] + edot1 * dt

    # RHS from governing force balance using element 1
    rhs = (
        A0[0]
        * np.exp(-eps_new[0])
        * (eps_new[0] ** n)
        * (edot1 ** m)
    )

    # solve implicitly for remaining elements
    for i in range(1, N):

        eps_old_i = eps[i]

        def f(x, Ai=A0[i], eps_old=eps_old_i, rhs_val=rhs):
            if x <= eps_old:
                return -rhs_val  # keeps rate positive
            edot_i = (x - eps_old) / dt
            return Ai * np.exp(-x) * (x ** n) * (edot_i ** m) - rhs_val

        # root must be > old strain because strain rate is positive
        xmin = eps_old_i + 1e-14
        xmax = max(5.0, eps_old_i + 5.0)

        root = find_root_by_scan(f, xmin=xmin, xmax=xmax, nscan=10000)

        if root is None:
            print(f"No root found for element {i+1} at step {step}. Keeping previous value.")
            eps_new[i] = eps[i]
        else:
            eps_new[i] = root

    # backward-difference strain rates
    edot = (eps_new - eps) / dt

    # update strain state
    eps = eps_new.copy()

    # updated fields
    A = A0 * np.exp(-eps)
    sigma = K * (eps ** n) * (np.maximum(edot, 1e-15) ** m)

    # force in each element
    P_each = sigma * A
    P = P_each[0]   # element 1 reference force

    force_spread = np.max(P_each) - np.min(P_each)
    print(f"Step {step}: force spread = {force_spread:.6e}")

    # store
    time_hist.append((step + 1) * dt)
    eps_hist.append(eps.copy())
    edot_hist.append(edot.copy())
    sigma_hist.append(sigma.copy())
    A_hist.append(A.copy())
    P_hist.append(P)
    force_spread_hist.append(force_spread)

    if np.any(eps >= 3.0):
        print(f"Stopped at step {step}: strain became very large.")
        break

# -----------------------------
# CONVERT TO ARRAYS
# -----------------------------
time_hist = np.array(time_hist)
eps_hist = np.array(eps_hist)
edot_hist = np.array(edot_hist)
sigma_hist = np.array(sigma_hist)
A_hist = np.array(A_hist)
P_hist = np.array(P_hist)
force_spread_hist = np.array(force_spread_hist)

# -----------------------------
# TABLE / CSV
# -----------------------------
rows = []
for k, t in enumerate(time_hist):
    P_each_k = sigma_hist[k] * A_hist[k]

    row = {
        "time_s": t,
        "force_ref_N": P_hist[k],
        "force_mean_N": np.mean(P_each_k),
        "force_max_N": np.max(P_each_k),
        "force_min_N": np.min(P_each_k),
        "force_spread_N": force_spread_hist[k],
    }

    for i in range(N):
        row[f"eps_{i+1}"] = eps_hist[k, i]
        row[f"edot_{i+1}"] = edot_hist[k, i]
        row[f"sigma_{i+1}_MPa"] = sigma_hist[k, i]
        row[f"area_{i+1}_mm2"] = A_hist[k, i]
        row[f"force_{i+1}_N"] = P_each_k[i]

    rows.append(row)

df = pd.DataFrame(rows)
df.to_csv("rate_implicit_force_balance.csv", index=False)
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
plt.title("With rate sensitivity - Implicit: Strain vs Time")
plt.grid(True)
plt.legend(ncol=2, fontsize=8)
plt.savefig("rate_implicit_strain_vs_time.png", dpi=150, bbox_inches="tight")
plt.show()

plt.figure(figsize=(8, 5))
for i in range(N):
    plt.plot(time_hist, edot_hist[:, i], label=f"E{i+1}",
             color=colors[i], linestyle=linestyles[i], linewidth=linewidths[i])
plt.xlabel("Time (s)")
plt.ylabel("Strain rate (1/s)")
plt.title("With rate sensitivity - Implicit: Strain Rate vs Time")
plt.grid(True)
plt.legend(ncol=2, fontsize=8)
plt.savefig("rate_implicit_strainrate_vs_time.png", dpi=150, bbox_inches="tight")
plt.show()

plt.figure(figsize=(8, 5))
for i in range(N):
    plt.plot(time_hist, sigma_hist[:, i], label=f"E{i+1}",
             color=colors[i], linestyle=linestyles[i], linewidth=linewidths[i])
plt.xlabel("Time (s)")
plt.ylabel("Stress (MPa)")
plt.title("With rate sensitivity - Implicit: Stress vs Time")
plt.grid(True)
plt.legend(ncol=2, fontsize=8)
plt.savefig("rate_implicit_stress_vs_time.png", dpi=150, bbox_inches="tight")
plt.show()

plt.figure(figsize=(7, 5))
plt.plot(time_hist, P_hist, linewidth=2)
plt.xlabel("Time (s)")
plt.ylabel("Force (N)")
plt.title("With rate sensitivity - Implicit: Force vs Time")
plt.grid(True)
plt.savefig("rate_implicit_force_vs_time.png", dpi=150, bbox_inches="tight")
plt.show()

plt.figure(figsize=(7, 5))
plt.plot(time_hist, force_spread_hist, linewidth=2)
plt.xlabel("Time (s)")
plt.ylabel("Force spread (N)")
plt.title("With rate sensitivity - Implicit: Force Spread vs Time")
plt.grid(True)
plt.savefig("rate_implicit_force_spread_vs_time.png", dpi=150, bbox_inches="tight")
plt.show()

plt.figure(figsize=(8, 5))
for i in range(N):
    plt.plot(eps_hist[:, i], sigma_hist[:, i], label=f"E{i+1}",
             color=colors[i], linestyle=linestyles[i], linewidth=linewidths[i])
plt.xlabel("True strain")
plt.ylabel("True stress (MPa)")
plt.title("With rate sensitivity - Implicit: Stress-Strain")
plt.grid(True)
plt.legend(ncol=2, fontsize=8)
plt.savefig("rate_implicit_stress_strain.png", dpi=150, bbox_inches="tight")
plt.show()