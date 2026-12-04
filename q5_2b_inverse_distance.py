"""Lab 5 - Q5.2 follow-up: add inverse-distance relative features.

q_i alone is a linear sum of p_i - p_j and cannot represent the 1/r^3 repulsion.
The force in (30) is  2 sum_j (p_i - p_j) (1/r^2 - d0^2/r^4), so we give the GNN

    w2_i = sum_{j in N_i} (p_i - p_j) / r_ij^2
    w4_i = sum_{j in N_i} d0^2 (p_i - p_j) / r_ij^4     (clipped to +-10)

Both are built from differences only, so they keep permutation equivariance.
Inputs per agent: r_i, v_i, q_i/10, w2_i, w4_i  (10 features).  Same training as Q5.2.
"""
import time
import numpy as np
import torch

from collision import CollisionSystem, optimal
from gnn import DelayedGNN, GNNController

torch.manual_seed(0)
dev = "cuda" if torch.cuda.is_available() else "cpu"
sys_ = CollisionSystem(N=100, seed=50)
T, D0 = 10, 2.0


def features(R, V, P, S):
    """(N, 10) input of every agent at one time step."""
    A = (S > 0).astype(float)
    Dif = P[:, None, :] - P[None, :, :]
    r2 = np.sum(Dif ** 2, axis=2)
    np.fill_diagonal(r2, np.inf)
    Q = np.sum(A[:, :, None] * Dif, axis=1)
    W2 = np.sum((A / r2)[:, :, None] * Dif, axis=1)
    W4 = np.clip(np.sum((A * D0 ** 2 / r2 ** 2)[:, :, None] * Dif, axis=1), -10, 10)
    return np.concatenate([R, V, 0.1 * Q, W2, W4], axis=1)


class Controller(GNNController):
    def __call__(self, V, Rn, n, S, P, Q):
        if n == 0:
            self.window, self.S_window = [], []
        m = self.model.memory
        self.window = (self.window + [features(Rn, V, P, S)])[-m:]
        self.S_window = (self.S_window + [S])[-m:]
        Xw = torch.as_tensor(np.stack(self.window), dtype=torch.float32)[None]
        Sw = torch.as_tensor(np.stack(self.S_window), dtype=torch.float32)[None]
        with torch.no_grad():
            return self.model(Xw, Sw)[0, -1].numpy().astype(float)


def make_dataset(num_traj, driver=None):
    X, U, A, scale = [], [], [], []
    for _ in range(num_traj):
        o = sys_.simulate_collision(T, optimal(sys_) if driver is None else Controller(driver))
        X.append(np.stack([features(o["R"][n], o["V"][n], o["P"][n], o["S"][n])
                           for n in range(len(o["V"]))]))
        U.append(o["Ustar"])
        A.append((o["S"] > 0).astype(np.uint8))
        scale.append(o["S"].reshape(len(o["S"]), -1).max(axis=1))
    f = lambda a, dt: torch.tensor(np.stack(a), dtype=dt)
    return f(X, torch.float32), f(U, torch.float32), f(A, torch.uint8), f(scale, torch.float32)


def pairs(P, th):
    D = np.linalg.norm(P[:, None] - P[None], axis=2)
    np.fill_diagonal(D, np.inf)
    return (D < th).sum() / 2


def evaluate(make_ctrl, seed, runs=100):
    s = CollisionSystem(N=100, seed=seed)
    outs = [s.simulate_collision(T, make_ctrl()) for _ in range(runs)]
    m = lambda f: np.mean([f(o) for o in outs])
    return dict(cost=m(lambda o: o["cost"]), vel=m(lambda o: o["cost_vel"]),
                pot=m(lambda o: o["cost_pot"]),
                close=m(lambda o: pairs(o["P"][-1], 1.0)), near=m(lambda o: pairs(o["P"][-1], 10.0)))


model = DelayedGNN(features=(10, 64, 2), taps=(4, 1))
opt = torch.optim.Adam(model.parameters(), lr=3e-3)
loss_fn = torch.nn.MSELoss()


def train(X, U, A, scale, epochs, batch=20):
    model.to(dev).train()
    for _ in range(epochs):
        perm = torch.randperm(X.shape[0])
        for b in range(0, len(perm), batch):
            idx = perm[b:b + batch]
            S = A[idx].to(dev).float() * scale[idx].to(dev)[:, :, None, None]
            loss = loss_fn(model(X[idx].to(dev), S), U[idx].to(dev))
            opt.zero_grad(); loss.backward(); opt.step()
    model.to("cpu").eval()


t0 = time.time()
X, U, A, scale = make_dataset(400)
train(X, U, A, scale, epochs=60)
print(f"round 0   closed-loop cost {evaluate(lambda: Controller(model), 51, 50)['cost']:.1f}"
      f"   [{time.time()-t0:.0f}s]", flush=True)
for rnd in range(1, 5):
    Xn, Un, An, sn = make_dataset(100, driver=model)
    X, U, A, scale = (torch.cat([X, Xn]), torch.cat([U, Un]),
                      torch.cat([A, An]), torch.cat([scale, sn]))
    train(X, U, A, scale, epochs=20)
    print(f"round {rnd}   closed-loop cost {evaluate(lambda: Controller(model), 51, 50)['cost']:.1f}"
          f"   [{time.time()-t0:.0f}s]", flush=True)
torch.save(model.state_dict(), "gnn_q5_2b.pt")

e = evaluate(lambda: Controller(model), 20)
print("same 100 scenarios as Q5.2 (seed 20):")
print(f"  GNN with R, V, Q, w2, w4   cost {e['cost']:.1f} = {e['vel']:.1f} + {e['pot']:.1f}"
      f"   pairs<1m at end {e['close']:.2f}   pairs<gamma at end {e['near']:.1f}")
