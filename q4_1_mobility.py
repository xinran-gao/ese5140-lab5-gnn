"""Lab 5 - Question 4.1: run the GNN trained in Q3.1 on moving agents."""
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mobile import MobileConsensusSystem
from gnn import DelayedGNN, GNNController

T = 10
model = DelayedGNN(features=(4, 64, 2), taps=(4, 1))
model.load_state_dict(torch.load("gnn_q3_1.pt"))
model.eval()


def expert(V, Rn, n, Sn=None):
    return -(V - Rn.mean(axis=0)) / (0.1 * (1 + 1.0))


class FrozenNetwork:
    """Same controller, but it keeps using the network of time 0 (as in Q3.1)."""
    def __init__(self, ctrl):
        self.ctrl = ctrl

    def __call__(self, V, Rn, n, Sn):
        if n == 0:
            self.S0 = Sn
        return self.ctrl(V, Rn, n, self.S0)


def average_cost(make_ctrl, seed, runs=100):
    sys_ = MobileConsensusSystem(N=100, seed=seed)    # same seed -> same scenarios
    return np.mean([sys_.simulate_mobile(T, make_ctrl())[-1] for _ in range(runs)])


c_opt = average_cost(lambda: expert, seed=20)
c_fix = average_cost(lambda: FrozenNetwork(GNNController(model)), seed=20)
c_mob = average_cost(lambda: GNNController(model), seed=20)
print(f"average cost over 100 runs:")
print(f"  centralized                          {c_opt:.4f}")
print(f"  GNN (Q3.1), network frozen at t = 0   {c_fix:.4f}")
print(f"  GNN (Q3.1), network S_n every step    {c_mob:.4f}")

# ---- one run: trajectories + how much the network changed -------------------
sys_ = MobileConsensusSystem(N=100, seed=21)
r, R, Vs, Ps, Ss, c = sys_.simulate_mobile(T, GNNController(model))
E = (Ss > 0)
changed = [(E[n] != E[n - 1]).sum() // 2 for n in range(1, len(E))]
total = E[0].sum() // 2
print(f"edges at t=0: {total};  edges changed per step: mean {np.mean(changed):.2f};  "
      f"edges different between t=0 and t=end: {(E[0] != E[-1]).sum() // 2}")

t = np.arange(R.shape[0]) * sys_.Ts
target = R.mean(axis=1)
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=True)
for d, name in enumerate(["x", "y"]):
    ax = axes[d]
    for i in range(10):
        ax.plot(t, Vs[:, i, d], lw=1, alpha=0.8)
    ax.plot(t, target[:, d], "k--", lw=2.5, label="average reference (1/N) Σ r_jn")
    ax.set_title(f"velocity, {name} component")
    ax.set_xlabel("time (s)"); ax.set_ylabel("m/s"); ax.legend(loc="best")
fig.suptitle(f"Q4.1 GNN of Q3.1 with mobile agents  (cost of this run = {c:.3f})")
fig.tight_layout()
fig.savefig("q4_1_trajectories.png", dpi=120)

# network at start and end
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
for ax, n, title in [(axes[0], 0, "t = 0 s"), (axes[1], -1, f"t = {t[-1]:.1f} s")]:
    P, A = Ps[n], E[n]
    for i, j in zip(*np.nonzero(np.triu(A))):
        ax.plot(P[[i, j], 0], P[[i, j], 1], color="0.7", lw=1)
    ax.scatter(P[:, 0], P[:, 1], s=15)
    ax.set_title(f"positions and network, {title}"); ax.set_aspect("equal")
fig.tight_layout()
fig.savefig("q4_1_network_start_end.png", dpi=110)
