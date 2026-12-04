"""Lab 5 - Question 4.3: retrain the GNN on time-varying (mobile) networks.

Same architecture and training recipe as Q3.1 (imitation + DAgger); the only
change is that every training trajectory comes with its own sequence S_0..S_{T-1}.
"""
import time
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mobile import MobileConsensusSystem
from gnn import DelayedGNN, GNNController

import sys
SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0    # training seed (0 = main run)
torch.manual_seed(SEED)
dev = "cuda" if torch.cuda.is_available() else "cpu"
sys_ = MobileConsensusSystem(N=100, seed=40 + 100 * SEED)
T = 10


def expert(V, Rn, n, Sn=None):                          # the coach, eq. (17)
    return -(V - Rn.mean(axis=0)) / (sys_.Ts * (1 + sys_.lam))


# ---- Part 1: data ------------------------------------------------------------
# S_n = A_n / lambda_max(A_n).  Storing T float matrices per trajectory is
# 100 x 100 x 100 x 4 bytes = 4 MB each; instead keep the 0/1 adjacency as
# uint8 (1 MB) plus one number per step, 1/lambda_max, and rebuild S on the GPU.
def make_dataset(num_traj, driver=None):
    X, U, A, scale = [], [], [], []
    for _ in range(num_traj):
        ctrl = expert if driver is None else GNNController(driver)
        r, R, Vs, Ps, Ss, _ = sys_.simulate_mobile(T, ctrl)
        target = R.mean(axis=1, keepdims=True)
        X.append(np.concatenate([R, Vs], axis=2))                    # (T, N, 4)
        U.append(-(Vs - target) / (sys_.Ts * (1 + sys_.lam)))        # (T, N, 2)
        A.append((Ss > 0).astype(np.uint8))                          # (T, N, N)
        scale.append(Ss.reshape(len(Ss), -1).max(axis=1))            # (T,) = 1/lambda_max
    f = lambda a, dt: torch.tensor(np.stack(a), dtype=dt)
    return f(X, torch.float32), f(U, torch.float32), f(A, torch.uint8), f(scale, torch.float32)


def to_S(A, scale):
    return A.to(dev).float() * scale.to(dev)[:, :, None, None]       # (B, T, N, N)


def average_cost(make_ctrl, seed, runs=100):
    s = MobileConsensusSystem(N=100, seed=seed)                      # same scenarios each call
    return np.mean([s.simulate_mobile(T, make_ctrl())[-1] for _ in range(runs)])


# ---- Part 2: model -------------------------------------------------------------
model = DelayedGNN(features=(4, 64, 2), taps=(4, 1))
opt = torch.optim.Adam(model.parameters(), lr=3e-3)
loss_fn = torch.nn.MSELoss()


# ---- Part 3: training -----------------------------------------------------------
def train(X, U, A, scale, epochs, batch=20):
    model.to(dev).train()
    for _ in range(epochs):
        perm = torch.randperm(X.shape[0])
        for b in range(0, len(perm), batch):
            idx = perm[b:b + batch]
            out = model(X[idx].to(dev), to_S(A[idx], scale[idx]))   # S_n differs per step
            loss = loss_fn(out, U[idx].to(dev))
            opt.zero_grad(); loss.backward(); opt.step()
    model.to("cpu").eval()                                           # rollouts run on CPU


t0 = time.time()
X, U, A, scale = make_dataset(400)
print(f"data: X {tuple(X.shape)}, A {tuple(A.shape)} uint8 = {A.numel()/1e6:.0f} MB  "
      f"[{time.time()-t0:.0f}s]")
train(X, U, A, scale, epochs=60)
cost = average_cost(lambda: GNNController(model), seed=41, runs=50)
print(f"round 0 (coach's data only)   closed-loop cost {cost:.1f}   [{time.time()-t0:.0f}s]")

for rnd in range(1, 5):                                              # DAgger rounds
    Xn, Un, An, sn = make_dataset(100, driver=model)
    X, U, A, scale = (torch.cat([X, Xn]), torch.cat([U, Un]),
                      torch.cat([A, An]), torch.cat([scale, sn]))
    train(X, U, A, scale, epochs=20)
    cost = average_cost(lambda: GNNController(model), seed=41, runs=50)
    print(f"round {rnd} ({X.shape[0]} trajectories)   closed-loop cost {cost:.1f}   "
          f"[{time.time()-t0:.0f}s]")
torch.save(model.state_dict(), "gnn_q4_3.pt" if SEED == 0 else f"gnn_q4_3_seed{SEED}.pt")

# ---- Part 4: test on the same 100 scenarios as Q4.1 (seed 20) -------------------
old = DelayedGNN(features=(4, 64, 2), taps=(4, 1))
old.load_state_dict(torch.load("gnn_q3_1.pt")); old.eval()
c_opt = average_cost(lambda: expert, seed=20)
c_old = average_cost(lambda: GNNController(old), seed=20)
c_new = average_cost(lambda: GNNController(model), seed=20)
print("average cost over 100 runs (mobile agents, same scenarios as Q4.1):")
print(f"  centralized                          {c_opt:.2f}")
print(f"  GNN trained on fixed networks (Q3.1) {c_old:.2f}")
print(f"  GNN trained on mobile networks (Q4.3) {c_new:.2f}")

if SEED != 0:
    sys.exit()                                                       # extra seeds: numbers only
s = MobileConsensusSystem(N=100, seed=21)                            # same run as Q4.1 figure
r, R, Vs, Ps, Ss, c = s.simulate_mobile(T, GNNController(model))
t = np.arange(R.shape[0]) * s.Ts
target = R.mean(axis=1)
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=True)
for d, name in enumerate(["x", "y"]):
    ax = axes[d]
    for i in range(10):
        ax.plot(t, Vs[:, i, d], lw=1, alpha=0.8)
    ax.plot(t, target[:, d], "k--", lw=2.5, label="average reference (1/N) Σ r_jn")
    ax.set_title(f"velocity, {name} component")
    ax.set_xlabel("time (s)"); ax.set_ylabel("m/s"); ax.legend(loc="best")
fig.suptitle(f"Q4.3 GNN retrained with mobility  (cost of this run = {c:.2f})")
fig.tight_layout()
fig.savefig("q4_3_trajectories.png", dpi=120)
