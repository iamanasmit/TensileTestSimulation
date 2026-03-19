import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# -----------------------------
# PARAMETERS
# -----------------------------
N = 10
K = 250.0
n = 0.24
dt = 0.1
edot1 = 0.01
beta = 0.99
A_ref = 30.0
n_steps = 200
eps_init = 1e-6

# -----------------------------
# INITIAL AREAS
# -----------------------------
A0 = np.full(N, A_ref)
A0[0] = beta * A_ref

eps = np.full(N, eps_init)

# -----------------------------
# ROOT SOLVERS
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

    # Boundary condition
    eps_new[0] = eps[0] + edot1 * dt

    # Reference force term
    rhs = A0[0] * np.exp(-eps_new[0]) * (eps_new[0] ** n)

    # Solve for all other elements
    for i in range(1, N):

        def f(x, Ai=A0[i], rhs_val=rhs):
            return Ai * np.exp(-x) * (x ** n) - rhs_val

        root = find_root_by_scan(f)

        if root is None:
            print(f"No root found for element {i+1}")
            eps_new[i] = eps[i]
        else:
            eps_new[i] = root

    # Compute strain rates
    edot = (eps_new - eps) / dt

    eps = eps_new.copy()

    # Updated quantities
    A = A0 * np.exp(-eps)
    sigma = K * (eps ** n)

    P_each = sigma * A
    P = P_each[0]

    force_spread = np.max(P_each) - np.min(P_each)

    print(f"Step {step}: force spread = {force_spread:.6e}")

    # Store
    time_hist.append((step+1)*dt)
    eps_hist.append(eps.copy())
    edot_hist.append(edot.copy())
    sigma_hist.append(sigma.copy())
    A_hist.append(A.copy())
    P_hist.append(P)
    force_spread_hist.append(force_spread)

    if np.any(eps >= 3):
        print("Stopping: strain too large")
        break

# Convert to arrays
time_hist = np.array(time_hist)
eps_hist = np.array(eps_hist)
edot_hist = np.array(edot_hist)
sigma_hist = np.array(sigma_hist)
A_hist = np.array(A_hist)
P_hist = np.array(P_hist)
force_spread_hist = np.array(force_spread_hist)

# -----------------------------
# CSV TABLE
# -----------------------------
rows = []

for k,t in enumerate(time_hist):

    P_each = sigma_hist[k] * A_hist[k]

    row = {
        "time_s":t,
        "force_ref_N":P_hist[k],
        "force_max":np.max(P_each),
        "force_min":np.min(P_each),
        "force_spread":force_spread_hist[k]
    }

    for i in range(N):
        row[f"eps_{i+1}"] = eps_hist[k,i]
        row[f"edot_{i+1}"] = edot_hist[k,i]
        row[f"sigma_{i+1}"] = sigma_hist[k,i]
        row[f"area_{i+1}"] = A_hist[k,i]
        row[f"force_{i+1}"] = P_each[i]

    rows.append(row)

df = pd.DataFrame(rows)
df.to_csv("no_rate_implicit_force_balance.csv",index=False)

print(df.head())

# -----------------------------
# PLOTS
# -----------------------------
plt.figure(figsize=(8,5))
for i in range(N):
    plt.plot(time_hist,eps_hist[:,i],label=f"E{i+1}")
plt.xlabel("Time")
plt.ylabel("Strain")
plt.title("Implicit: Strain vs Time")
plt.grid(True)
plt.legend()
plt.savefig("no_rate_implicit_strain_vs_time.png", dpi=150, bbox_inches="tight")
plt.show()

plt.figure(figsize=(8,5))
for i in range(N):
    plt.plot(time_hist,edot_hist[:,i],label=f"E{i+1}")
plt.xlabel("Time")
plt.ylabel("Strain Rate")
plt.title("Implicit: Strain Rate vs Time")
plt.grid(True)
plt.legend()
plt.savefig("no_rate_implicit_strainrate_vs_time.png", dpi=150, bbox_inches="tight")
plt.show()

plt.figure(figsize=(7,5))
plt.plot(time_hist,P_hist)
plt.xlabel("Time")
plt.ylabel("Force (N)")
plt.title("Implicit: Force vs Time")
plt.grid(True)
plt.savefig("no_rate_implicit_force_vs_time.png", dpi=150, bbox_inches="tight")
plt.show()

plt.figure(figsize=(8,5))
for i in range(N):
    plt.plot(eps_hist[:,i],sigma_hist[:,i],label=f"E{i+1}")
plt.xlabel("Strain")
plt.ylabel("Stress")
plt.title("Implicit Stress-Strain")
plt.grid(True)
plt.legend()
plt.savefig("no_rate_implicit_stress_strain.png", dpi=150, bbox_inches="tight")
plt.show()

plt.figure(figsize=(8, 5))
for i in range(N):
    plt.plot(time_hist, sigma_hist[:, i], label=f"E{i+1}")
plt.xlabel("Time (s)")
plt.ylabel("Stress (MPa)")
plt.title("Without rate sensitivity: Stress vs Time")
plt.grid(True)
plt.legend(ncol=2, fontsize=8)
plt.savefig("no_rate_implicit_stress_vs_time.png", dpi=150, bbox_inches="tight")
plt.show()