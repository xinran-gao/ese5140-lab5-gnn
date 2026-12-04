"""Lab 5 - Question 2.2: optimal centralized controller, eq. (17)."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from consensus import ConsensusSystem

sys_ = ConsensusSystem(N=100, seed=1)


# ---- Part 1: the coach, eq. (17) -------------------------------------------
def centralized_controller(V, Rn, n):
    """u*_in = -1/(Ts(1+lam)) * (v_in - mean_j r_jn)"""
    target = Rn.mean(axis=0)                 # needs EVERY agent's r_jn: centralized
    return -(V - target) / (sys_.Ts * (1 + sys_.lam))


# ---- Part 2: one trajectory, plot 10 agents --------------------------------
r, R, Vs, c = sys_.simulate(T=10, controller=centralized_controller)
t = np.arange(R.shape[0]) * sys_.Ts
target = R.mean(axis=1)                      # (steps, 2): average reference over time

fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=True)
for d, name in enumerate(["x", "y"]):
    ax = axes[d]
    for i in range(10):                      # 10 representative agents
        ax.plot(t, Vs[:, i, d], lw=1, alpha=0.7)
    ax.plot(t, target[:, d], "k--", lw=2.5, label="average reference (1/N) Σ r_jn")
    ax.set_title(f"velocity, {name} component")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("m/s")
    ax.legend(loc="best")
fig.suptitle(f"Q2.2 centralized controller  (cost of this run = {c:.4f})")
fig.tight_layout()
fig.savefig("q2_2_trajectories.png", dpi=120)

# ---- Part 3: cost averaged over 100 simulations ----------------------------
costs = [sys_.simulate(10, centralized_controller)[3] for _ in range(100)]
print(f"centralized: average cost over 100 runs = {np.mean(costs):.4f} "
      f"(std {np.std(costs):.4f})")
