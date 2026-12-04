"""Redraw the Q3.1 figure from the saved GNN (no retraining)."""
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from consensus import ConsensusSystem
from networks import AgentNetwork
from gnn import DelayedGNN, GNNController, normalized_adjacency

model = DelayedGNN(features=(4, 64, 2), taps=(4, 1))
model.load_state_dict(torch.load("gnn_q3_1.pt"))
model.eval()

sys_ = ConsensusSystem(N=100, seed=30)
S = normalized_adjacency(AgentNetwork(200, 100, n=100, d=2, seed=31).adjacency)
r, R, Vs, c = sys_.simulate(10, GNNController(model, S))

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
fig.suptitle(f"Q3.1 GNN controller  (cost of this run = {c:.2f})")
fig.tight_layout()
fig.savefig("q3_1_trajectories.png", dpi=120)
print("cost of plotted run:", round(c, 2))
