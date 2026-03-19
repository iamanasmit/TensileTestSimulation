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

# histories
time_hist = []
eps_hist = []
edot_hist = []
sigma_hist = []
A_hist = []
P_hist = []
force_spread_hist = []

for step in range(n_steps):
    # -----------------------------
    # Step 1: use governing force eqn
    # K*A_i0*exp(-eps_i)*eps_i^n*edot_i^m
    # = K*A_10*exp(-eps_1)*eps_1^n*edot_1^m
    # -----------------------------
    edot = np.zeros(N)
    edot[0] = edot1   # boundary condition

    for i in range(1, N):
        inside = (A0[0] / A0[i]) \
                 * np.exp(-(eps[0] - eps[i])) \
                 * (eps[0] / eps[i])**n

        edot[i] = edot1 * (inside ** (1.0 / m))

    # -----------------------------
    # Step 2: explicit strain update
    # -----------------------------
    eps_new = eps + edot * dt

    # -----------------------------
    # Step 3: compute updated quantities
    # -----------------------------
    A = A0 * np.exp(-eps_new)
    sigma = K * (eps_new ** n) * (np.maximum(edot, 1e-15) ** m)
    P_each = sigma * A
    P = P_each[0]   # reference force from element 1

    force_spread = np.max(P_each) - np.min(P_each)

    print(f"Step {step}: force spread = {force_spread:.6e}")

    # store
    time_hist.append((step + 1) * dt)
    eps_hist.append(eps_new.copy())
    edot_hist.append(edot.copy())
    sigma_hist.append(sigma.copy())
    A_hist.append(A.copy())
    P_hist.append(P)
    force_spread_hist.append(force_spread)

    # overwrite for next step
    eps = eps_new.copy()

    # stop if strains become too large
    if np.any(eps >= 3.0):
        print(f"Stopped at step {step}: strain became very large.")
        break

# convert to arrays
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
df.to_csv("rate_explicit_table.csv", index=False)
print(df.head())

# -----------------------------
# PLOTS
# -----------------------------
colors = [plt.cm.tab10(i) for i in range(N)]
linestyles = ["-", "--", "-.", ":", "-", "--", "-.", ":", "-", "--"]
linewidths = [2.5 if i == 0 else 1.2 for i in range(N)]

plt.figure(figsize=(8,5))
for i in range(N):
    plt.plot(time_hist, eps_hist[:, i], label=f"E{i+1}",
             color=colors[i], linestyle=linestyles[i], linewidth=linewidths[i])
plt.xlabel("Time (s)")
plt.ylabel("True strain")
plt.title("With rate sensitivity - Explicit: Strain vs Time")
plt.grid(True)
plt.legend(ncol=2, fontsize=8)
plt.savefig("rate_explicit_strain_vs_time.png", dpi=150, bbox_inches="tight")
plt.show()

plt.figure(figsize=(8,5))
for i in range(N):
    plt.plot(time_hist, edot_hist[:, i], label=f"E{i+1}",
             color=colors[i], linestyle=linestyles[i], linewidth=linewidths[i])
plt.xlabel("Time (s)")
plt.ylabel("Strain rate (1/s)")
plt.title("With rate sensitivity - Explicit: Strain Rate vs Time")
plt.grid(True)
plt.legend(ncol=2, fontsize=8)
plt.savefig("rate_explicit_strainrate_vs_time.png", dpi=150, bbox_inches="tight")
plt.show()

plt.figure(figsize=(8,5))
for i in range(N):
    plt.plot(time_hist, sigma_hist[:, i], label=f"E{i+1}",
             color=colors[i], linestyle=linestyles[i], linewidth=linewidths[i])
plt.xlabel("Time (s)")
plt.ylabel("Stress (MPa)")
plt.title("With rate sensitivity - Explicit: Stress vs Time")
plt.grid(True)
plt.legend(ncol=2, fontsize=8)
plt.savefig("rate_explicit_stress_vs_time.png", dpi=150, bbox_inches="tight")
plt.show()

plt.figure(figsize=(7,5))
plt.plot(time_hist, P_hist, linewidth=2)
plt.xlabel("Time (s)")
plt.ylabel("Force (N)")
plt.title("With rate sensitivity - Explicit: Force vs Time")
plt.grid(True)
plt.savefig("rate_explicit_force_vs_time.png", dpi=150, bbox_inches="tight")
plt.show()

plt.figure(figsize=(7,5))
plt.plot(time_hist, force_spread_hist, linewidth=2)
plt.xlabel("Time (s)")
plt.ylabel("Force spread (N)")
plt.title("With rate sensitivity - Explicit: Force Spread vs Time")
plt.grid(True)
plt.savefig("rate_explicit_force_spread_vs_time.png", dpi=150, bbox_inches="tight")
plt.show()

plt.figure(figsize=(8,5))
for i in range(N):
    plt.plot(eps_hist[:, i], sigma_hist[:, i], label=f"E{i+1}",
             color=colors[i], linestyle=linestyles[i], linewidth=linewidths[i])
plt.xlabel("True strain")
plt.ylabel("True stress (MPa)")
plt.title("With rate sensitivity - Explicit: Stress-Strain")
plt.grid(True)
plt.legend(ncol=2, fontsize=8)
plt.savefig("rate_explicit_stress_strain.png", dpi=150, bbox_inches="tight")
plt.show()