"""Lab 5 - Question 4.1: consensus system with agent mobility, eq. (26)."""
import numpy as np

from consensus import ConsensusSystem
from networks import AgentNetwork
from gnn import normalized_adjacency


class MobileConsensusSystem(ConsensusSystem, AgentNetwork):
    """Inherits the dynamics/cost from ConsensusSystem (Q2.1) and the
    d-nearest-neighbour graph from AgentNetwork (Q2.3)."""

    def __init__(self, N=100, wx=200.0, wy=100.0, d=2, seed=None, **kwargs):
        ConsensusSystem.__init__(self, N=N, seed=seed, **kwargs)
        self.wx, self.wy, self.n, self.d = wx, wy, N, d

    def initial_positions(self):
        return self.rng.uniform([0, 0], [self.wx, self.wy], size=(self.N, 2))

    def step_position(self, P, V, U):
        """p_i(n+1) = p_in + Ts v_in + (Ts^2 / 2) u_in          (26)"""
        return P + self.Ts * V + 0.5 * self.Ts ** 2 * U

    def network(self, P):
        """Shift operator S_n of the network formed by the current positions."""
        return normalized_adjacency(self.compute_adjacency(P))

    def simulate_mobile(self, T, controller):
        """controller(V, R_n, n, S_n) -> U.  The network is rebuilt every step.

        Returns r, R, Vs (T,N,2), Ps (T,N,2), Ss (T,N,N), mean cost."""
        r, R, V = self.generate_references(T)
        P = self.initial_positions()
        steps = R.shape[0]
        Vs, Ps = np.zeros_like(R), np.zeros_like(R)
        Ss = np.zeros((steps, self.N, self.N))
        costs = []
        for n in range(steps):
            Vs[n], Ps[n] = V, P
            Ss[n] = self.network(P)                      # S_n: who can talk now
            U = controller(V, R[n], n, Ss[n])
            costs.append(self.cost(V, R[n], U))
            V, P = self.step(V, U), self.step_position(P, V, U)   # both use old V
        return r, R, Vs, Ps, Ss, float(np.sum(costs))      # summed over time (official)
