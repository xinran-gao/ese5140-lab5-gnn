"""Lab 5 - Question 3.1: learn a decentralized controller with a GNN (imitation).

Training uses DAgger: after a first round on the coach's own trajectories, we let
the GNN drive, ask the coach what it would have done in the states the GNN
actually visits, add those examples, and retrain.
"""
import time
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from consensus import ConsensusSystem
from networks import AgentNetwork
from gnn import DelayedGNN, GNNController, normalized_adjacency

torch.manual_seed(0)
sys_ = ConsensusSystem(N=100, seed=10)
net_rng = np.random.default_rng(11)
T = 10


def new_network():
    net = AgentNetwork(200, 100, n=100, d=2, seed=net_rng.integers(1e9))
    return normalized_adjacency(net.adjacency)


def expert(V, Rn, n):                                   # the coach, eq. (17)
    return -(V - Rn.mean(axis=0)) / (sys_.Ts * (1 + sys_.lam))


# ---- Part 1: data -----------------------------------------------------------
def make_dataset(num_traj, driver=None):
    """Roll out trajectories and label every visited state with the coach's action.

    driver=None  -> the coach drives (plain imitation)
    driver=model -> the GNN drives, the coach only labels (DAgger)
    """
    X, U, S = [], [], []
    for _ in range(num_traj):
        Sn = new_network()
        ctrl = expert if driver is None else GNNController(driver, Sn)
        r, R, Vs, _ = sys_.simulate(T, ctrl)
        target = R.mean(axis=1, keepdims=True)               # (T, 1, 2)
        Ustar = -(Vs - target) / (sys_.Ts * (1 + sys_.lam))  # coach's action, (T, N, 2)
        X.append(np.concatenate([R, Vs], axis=2))            # GNN input [r_in, v_in], (T, N, 4)
        U.append(Ustar)
        S.append(Sn)
    f = lambda a: torch.tensor(np.stack(a), dtype=torch.float32)
    return f(X), f(U), f(S)


def average_cost(make_ctrl, runs=100):
    return np.mean([sys_.simulate(T, make_ctrl())[3] for _ in range(runs)])


# ---- Part 2: the model ------------------------------------------------------
model = DelayedGNN(features=(4, 64, 2), taps=(4, 1))
print("parameters:", sum(p.numel() for p in model.parameters()))

# ---- Part 3: training -------------------------------------------------------
opt = torch.optim.Adam(model.parameters(), lr=3e-3)
loss_fn = torch.nn.MSELoss()


def train(X, U, S, epochs, batch=20):
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(X.shape[0])
        for b in range(0, len(perm), batch):
            idx = perm[b:b + batch]
            loss = loss_fn(model(X[idx], S[idx]), U[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    return loss.item()


t0 = time.time()
X, U, S = make_dataset(400)                                   # round 0: coach drives
loss = train(X, U, S, epochs=60)
cost = average_cost(lambda: GNNController(model, new_network()), runs=50)
print(f"round 0 (coach's data only)   loss {loss:.3f}   closed-loop cost {cost:.3f}"
      f"   [{time.time()-t0:.0f}s]")

for rnd in range(1, 5):                                       # DAgger rounds
    Xn, Un, Sn = make_dataset(100, driver=model)              # GNN drives, coach labels
    X, U, S = torch.cat([X, Xn]), torch.cat([U, Un]), torch.cat([S, Sn])
    loss = train(X, U, S, epochs=20)
    cost = average_cost(lambda: GNNController(model, new_network()), runs=50)
    print(f"round {rnd} ({X.shape[0]} trajectories)   loss {loss:.3f}   "
          f"closed-loop cost {cost:.3f}   [{time.time()-t0:.0f}s]")
torch.save(model.state_dict(), "gnn_q3_1.pt")

# ---- Part 4: test: the GNN drives, 100 new simulations ----------------------
c_gnn = average_cost(lambda: GNNController(model, new_network()))
c_opt = average_cost(lambda: expert)
print(f"average cost over 100 runs:  centralized {c_opt:.4f}   GNN {c_gnn:.4f}")

r, R, Vs, c = sys_.simulate(T, GNNController(model, new_network()))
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
fig.suptitle(f"Q3.1 GNN controller  (cost of this run = {c:.3f})")
fig.tight_layout()
fig.savefig("q3_1_trajectories.png", dpi=120)
