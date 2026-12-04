"""Lab 5 - Question 5.2: GNN with inputs V, R, Q that mimics the optimal
centralized controller with collision/spread avoidance, eq. (30).

Same recipe as Q4.3 (imitation + DAgger on time-varying networks); the GNN now
has 6 input features per agent: r_in, v_in and q_in / 10 (the scaling only keeps
the inputs O(1) for training; it can be absorbed into the filter taps).
"""
import sys
import time
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from collision import CollisionSystem, optimal, min_distance
from gnn import DelayedGNN, GNNController

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
torch.manual_seed(SEED)
dev = "cuda" if torch.cuda.is_available() else "cpu"
sys_ = CollisionSystem(N=100, seed=50 + 100 * SEED)
T, Q_SCALE = 10, 0.1


class CollisionGNNController(GNNController):
    """Like GNNController, but the input at each agent is [r_in, v_in, q_in/10]."""

    def __call__(self, V, Rn, n, S, P, Q):
        if n == 0:
            self.window, self.S_window = [], []
        X = np.concatenate([Rn, V, Q_SCALE * Q], axis=1)               # (N, 6)
        m = self.model.memory
        self.window = (self.window + [X])[-m:]
        self.S_window = (self.S_window + [S])[-m:]
        Xw = torch.as_tensor(np.stack(self.window), dtype=torch.float32)[None]
        Sw = torch.as_tensor(np.stack(self.S_window), dtype=torch.float32)[None]
        with torch.no_grad():
            return self.model(Xw, Sw)[0, -1].numpy().astype(float)


# ---- data: every trajectory comes with the optimal action at each visited state ----
def make_dataset(num_traj, driver=None):
    X, U, A, scale = [], [], [], []
    for _ in range(num_traj):
        ctrl = optimal(sys_) if driver is None else CollisionGNNController(driver)
        o = sys_.simulate_collision(T, ctrl)
        X.append(np.concatenate([o["R"], o["V"], Q_SCALE * o["Q"]], axis=2))  # (T, N, 6)
        U.append(o["Ustar"])                                                 # labels
        A.append((o["S"] > 0).astype(np.uint8))
        scale.append(o["S"].reshape(len(o["S"]), -1).max(axis=1))            # 1/lambda_max
    f = lambda a, dt: torch.tensor(np.stack(a), dtype=dt)
    return f(X, torch.float32), f(U, torch.float32), f(A, torch.uint8), f(scale, torch.float32)


def to_S(A, scale):
    return A.to(dev).float() * scale.to(dev)[:, :, None, None]


def evaluate(make_ctrl, seed, runs=100):
    s = CollisionSystem(N=100, seed=seed)                    # same scenarios every call
    outs = [s.simulate_collision(T, make_ctrl(s)) for _ in range(runs)]
    return {k: np.mean([o[k] for o in outs]) for k in ("cost", "cost_vel", "cost_pot")} | {
        "dmin": np.mean([min(min_distance(p) for p in o["P"]) for o in outs])}


model = DelayedGNN(features=(6, 64, 2), taps=(4, 1))
opt = torch.optim.Adam(model.parameters(), lr=3e-3)
loss_fn = torch.nn.MSELoss()


def train(X, U, A, scale, epochs, batch=20):
    model.to(dev).train()
    for _ in range(epochs):
        perm = torch.randperm(X.shape[0])
        for b in range(0, len(perm), batch):
            idx = perm[b:b + batch]
            out = model(X[idx].to(dev), to_S(A[idx], scale[idx]))
            loss = loss_fn(out, U[idx].to(dev))
            opt.zero_grad(); loss.backward(); opt.step()
    model.to("cpu").eval()


gnn = lambda s: CollisionGNNController(model)
t0 = time.time()
X, U, A, scale = make_dataset(400)
print(f"data: X {tuple(X.shape)}  [{time.time()-t0:.0f}s]", flush=True)
train(X, U, A, scale, epochs=60)
print(f"round 0 (coach's data only)   closed-loop cost {evaluate(gnn, 51, 50)['cost']:.1f}"
      f"   [{time.time()-t0:.0f}s]", flush=True)
for rnd in range(1, 5):                                              # DAgger
    Xn, Un, An, sn = make_dataset(100, driver=model)
    X, U, A, scale = (torch.cat([X, Xn]), torch.cat([U, Un]),
                      torch.cat([A, An]), torch.cat([scale, sn]))
    train(X, U, A, scale, epochs=20)
    print(f"round {rnd} ({X.shape[0]} trajectories)   closed-loop cost "
          f"{evaluate(gnn, 51, 50)['cost']:.1f}   [{time.time()-t0:.0f}s]", flush=True)
torch.save(model.state_dict(), "gnn_q5_2.pt" if SEED == 0 else f"gnn_q5_2_seed{SEED}.pt")

# ---- test on 100 fixed scenarios (seed 20) -----------------------------------------
old = DelayedGNN(features=(4, 64, 2), taps=(4, 1))
old.load_state_dict(torch.load("gnn_q4_3.pt")); old.eval()
consensus_only = lambda s: (lambda V, Rn, n, S, P, Q:
                            -(V - Rn.mean(axis=0)) / (s.Ts * (1 + s.lam)))
rows = [("optimal centralized, eq. (30)", lambda s: optimal(s)),
        ("centralized, no potential term, eq. (17)", consensus_only),
        ("Q4.3 GNN (inputs R, V only)", lambda s: (lambda V, Rn, n, S, P, Q:
                                                   GNNController(old)(V, Rn, n, S))),
        ("Q5.2 GNN (inputs R, V, Q)", gnn)]
if SEED == 0:
    print("average over 100 runs:   total = velocity part + potential part   min distance")
    for name, mk in rows:
        if "Q4.3" in name:                       # needs a persistent window per run
            c = GNNController(old)
            mk = lambda s, c=c: (lambda V, Rn, n, S, P, Q: c(V, Rn, n, S))
        e = evaluate(mk, 20)
        print(f"  {name:42s} {e['cost']:7.1f} = {e['cost_vel']:6.1f} + {e['cost_pot']:6.1f}"
              f"   {e['dmin']:.2f} m", flush=True)
else:
    e = evaluate(gnn, 20)
    print(f"  Q5.2 GNN {e['cost']:.1f} = {e['cost_vel']:.1f} + {e['cost_pot']:.1f}")
    sys.exit()

# ---- figures ---------------------------------------------------------------------
s = CollisionSystem(N=100, seed=21)
o = s.simulate_collision(T, CollisionGNNController(model))
t = np.arange(T * 10) * s.Ts
target = o["R"].mean(axis=1)
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=True)
for d, name in enumerate(["x", "y"]):
    for i in range(10):
        axes[d].plot(t, o["V"][:, i, d], lw=1, alpha=0.8)
    axes[d].plot(t, target[:, d], "k--", lw=2.5, label="average reference (1/N) Σ r_jn")
    axes[d].set_title(f"velocity, {name} component")
    axes[d].set_xlabel("time (s)"); axes[d].set_ylabel("m/s"); axes[d].legend(loc="best")
fig.suptitle(f"Q5.2 GNN with collision avoidance  (cost of this run = {o['cost']:.1f} "
             f"= {o['cost_vel']:.1f} velocity + {o['cost_pot']:.1f} potential)")
fig.tight_layout(); fig.savefig("q5_2_trajectories.png", dpi=120)

# positions relative to the swarm's mean motion, so that the spacing is visible
fig, ax = plt.subplots(figsize=(10, 5.5))
Prel = o["P"] - o["P"].mean(axis=1, keepdims=True) + o["P"][0].mean(axis=0)
for i in range(s.N):
    ax.plot(Prel[:, i, 0], Prel[:, i, 1], color="0.6", lw=0.8)
ax.scatter(Prel[0, :, 0], Prel[0, :, 1], s=12, c="tab:blue", label="t = 0")
ax.scatter(Prel[-1, :, 0], Prel[-1, :, 1], s=12, c="tab:red", label="t = 10 s")
ax.set_aspect("equal"); ax.legend()
ax.set_title(f"Q5.2 positions in the swarm's frame  (closest pair: "
             f"{min_distance(o['P'][0]):.2f} m at t = 0, {min_distance(o['P'][-1]):.2f} m at t = 10 s)")
fig.tight_layout(); fig.savefig("q5_2_positions.png", dpi=120)
print("figures saved; plotted run cost", round(o["cost"], 2))
