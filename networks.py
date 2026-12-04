"""Lab 5 - Question 2.3: communication network (d-nearest-neighbour graph)."""
import numpy as np


class AgentNetwork:
    def __init__(self, wx=200.0, wy=100.0, n=100, d=2, seed=None):
        self.wx, self.wy, self.n, self.d = wx, wy, n, d
        self.rng = np.random.default_rng(seed)
        # Step 1: drop n agents uniformly at random in the wx-by-wy area
        self.positions = self.rng.uniform([0, 0], [wx, wy], size=(n, 2))
        self.adjacency = self.compute_adjacency()

    def compute_adjacency(self, positions=None):
        """Unweighted, symmetric adjacency matrix (n x n).

        i ~ j  iff  j is among the d closest agents to i
                OR  i is among the d closest agents to j
        """
        P = self.positions if positions is None else positions
        n = P.shape[0]

        # Step 2: distance between every pair of agents, shape (n, n)
        diff = P[:, None, :] - P[None, :, :]
        dist = np.linalg.norm(diff, axis=2)
        np.fill_diagonal(dist, np.inf)          # an agent is not its own neighbour

        # Step 3: for each agent i, mark its d closest agents
        A = np.zeros((n, n))
        nearest = np.argsort(dist, axis=1)[:, :self.d]   # (n, d) indices
        for i in range(n):
            A[i, nearest[i]] = 1

        # Step 4: the "OR" in the rule -> make it symmetric
        A = np.maximum(A, A.T)
        return A


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    net = AgentNetwork(wx=200, wy=100, n=100, d=2, seed=0)
    A = net.adjacency
    deg = A.sum(axis=1)
    print("density  n/(wx*wy) =", net.n / (net.wx * net.wy), "agents/m^2")
    print("symmetric:", np.allclose(A, A.T), "  self-loops:", int(np.trace(A)))
    print(f"degree: min {deg.min():.0f}  mean {deg.mean():.2f}  max {deg.max():.0f}")

    # connected components (how many separate groups?)
    seen, comps = set(), 0
    for s in range(net.n):
        if s in seen:
            continue
        comps += 1
        stack = [s]
        while stack:
            u = stack.pop()
            if u in seen:
                continue
            seen.add(u)
            stack.extend(np.flatnonzero(A[u]).tolist())
    print("connected components:", comps)

    fig, ax = plt.subplots(figsize=(10, 5))
    P = net.positions
    for i, j in zip(*np.nonzero(np.triu(A))):
        ax.plot(P[[i, j], 0], P[[i, j], 1], color="0.7", lw=1, zorder=1)
    ax.scatter(P[:, 0], P[:, 1], c=deg, cmap="viridis", s=30, zorder=2)
    ax.set_xlim(0, net.wx); ax.set_ylim(0, net.wy); ax.set_aspect("equal")
    ax.set_title(f"Q2.3 network: n={net.n}, d={net.d}, {comps} connected component(s)")
    fig.tight_layout()
    fig.savefig("q2_3_network.png", dpi=120)
