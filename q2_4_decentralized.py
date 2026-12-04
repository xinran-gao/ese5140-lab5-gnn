"""Lab 5 - Question 2.4: decentralized consensus controller, eqs. (18)-(19)."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from consensus import ConsensusSystem
from networks import AgentNetwork


class DecentralizedController:
    """u†_in = -1/(Ts(1+lam)) * ( v_in - (1/K) sum_{k=1..K} rbar^k_in )

    rbar^k_in = average of r_{j(n-k)} over the k-hop neighbours j of i   (18)
    """

    def __init__(self, A, K, Ts, lam):
        self.K, self.Ts, self.lam = K, Ts, lam
        # k-hop neighbours, eq. (5): j can reach i by a walk of exactly k hops
        # <=> (A^k)[i, j] > 0.  Row-normalise -> "average over that set".
        self.W = []
        Ak = np.eye(A.shape[0])
        for k in range(1, K + 1):
            Ak = Ak @ A
            M = (Ak > 0).astype(float)                      # set N^k_i (0/1)
            self.W.append(M / M.sum(axis=1, keepdims=True))  # 1/#(N^k_i)
        self.history = []                                    # past R_n

    def __call__(self, V, Rn, n):
        if n == 0:
            self.history = []                                # new trajectory
        self.history.append(Rn)

        target = np.zeros_like(V)
        for k in range(1, self.K + 1):
            R_old = self.history[max(n - k, 0)]              # r_{j(n-k)}: k steps old
            target += self.W[k - 1] @ R_old                  # rbar^k_in for every i
        target /= self.K
        return -(V - target) / (self.Ts * (1 + self.lam))


def centralized(sys_):
    return lambda V, Rn, n: -(V - Rn.mean(axis=0)) / (sys_.Ts * (1 + sys_.lam))


if __name__ == "__main__":
    sys_ = ConsensusSystem(N=100, seed=2)
    rng = np.random.default_rng(3)

    def average_cost(make_controller, runs=100):
        costs = []
        for _ in range(runs):
            net = AgentNetwork(200, 100, n=100, d=2, seed=rng.integers(1e9))
            costs.append(sys_.simulate(10, make_controller(net.adjacency))[3])
        return np.mean(costs), np.std(costs)

    print("centralized          : %.4f (std %.4f)" % average_cost(lambda A: centralized(sys_)))
    results = {}
    for K in [1, 2, 3, 5, 10]:
        m, s = average_cost(lambda A: DecentralizedController(A, K, sys_.Ts, sys_.lam))
        results[K] = m
        print(f"decentralized K = {K:2d} : {m:.4f} (std {s:.4f})")

    # ---- plot: 10 agents, one network, K = 3 ----
    K_plot = 3
    net = AgentNetwork(200, 100, n=100, d=2, seed=7)
    ctrl = DecentralizedController(net.adjacency, K_plot, sys_.Ts, sys_.lam)
    r, R, Vs, c = sys_.simulate(10, ctrl)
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
    fig.suptitle(f"Q2.4 decentralized controller, K = {K_plot}  (cost of this run = {c:.3f})")
    fig.tight_layout()
    fig.savefig("q2_4_trajectories.png", dpi=120)
