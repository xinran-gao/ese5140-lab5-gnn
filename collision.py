"""Lab 5 - Section 5: collision and spread avoidance, eqs. (28)-(31).

Note: eq. (28) in the lab handout has the sign of the log term flipped
(1/s - log s is monotonically decreasing, so it has no minimum at d0).
We use the corrected potential, whose minimum is at ||p_i - p_j|| = d0:

    U = d0^2/r^2 + log(r^2/d0^2)          if r <= gamma
        d0^2/gamma^2 + log(gamma^2/d0^2)  otherwise
"""
import numpy as np

from mobile import MobileConsensusSystem


class CollisionSystem(MobileConsensusSystem):
    def __init__(self, N=100, gamma=10.0, d0=2.0, mu=1.0, a_max=3.0, seed=None, **kwargs):
        super().__init__(N=N, seed=seed, **kwargs)
        self.gamma, self.d0, self.mu = gamma, d0, mu
        self.a_max = a_max    # actuator limit per component, as in the official notebook

    # ---- helpers ----------------------------------------------------------------
    @staticmethod
    def differences(P):
        """D[i, j] = p_i - p_j  (N, N, 2)  and  r2[i, j] = ||p_i - p_j||^2."""
        D = P[:, None, :] - P[None, :, :]
        return D, np.sum(D ** 2, axis=2)

    # ---- eq. (28) ---------------------------------------------------------------
    def potential(self, P):
        """Matrix of pair potentials U(p_i, p_j); the diagonal (i = j) is excluded (0)."""
        _, r2 = self.differences(P)
        s = np.minimum(r2, self.gamma ** 2) / self.d0 ** 2    # r > gamma -> value at gamma
        np.fill_diagonal(s, 1.0)                              # avoid 1/0 on the diagonal
        U = 1.0 / s + np.log(s)
        np.fill_diagonal(U, 0.0)
        return U

    def potential_gradient(self, P):
        """sum_j grad_{p_i} U(p_i, p_j)  for every i  (N, 2).

        grad_{p_i} U = 2 (p_i - p_j) (1/r^2 - d0^2/r^4)  for r <= gamma, else 0."""
        D, r2 = self.differences(P)
        np.fill_diagonal(r2, np.inf)                          # no self-interaction
        inside = r2 <= self.gamma ** 2
        w = np.where(inside, 2 * (1 / r2 - self.d0 ** 2 / r2 ** 2), 0.0)
        return np.sum(w[:, :, None] * D, axis=1)

    # ---- eq. (29) ---------------------------------------------------------------
    def loss(self, V, R, U, P):
        """Returns (total, velocity+energy part (16), potential part)."""
        c = self.cost(V, R, U)
        pot = self.mu / (2 * self.N ** 2) * np.sum(self.potential(P))
        return c + pot, c, pot

    # ---- eq. (30) ---------------------------------------------------------------
    def optimal_control(self, V, Rn, P):
        consensus = -(V - Rn.mean(axis=0)) / (self.Ts * (1 + self.lam))
        return consensus - self.mu / (2 * self.Ts) * self.potential_gradient(P)

    # ---- eq. (31) ---------------------------------------------------------------
    @staticmethod
    def relative_mass(P, A):
        """q_i = sum_{j in N_i} (p_i - p_j) = deg_i p_i - (A P)_i   (N, 2)."""
        return A.sum(axis=1, keepdims=True) * P - A @ P

    # ---- simulation ---------------------------------------------------------------
    def simulate_collision(self, T, controller):
        """controller(V, R_n, n, S_n, P_n, Q_n) -> U.

        Returns a dict with trajectories, the optimal action U* at every visited
        state (labels for imitation / DAgger) and the costs summed over time."""
        r, R, V = self.generate_references(T)
        P = self.initial_positions()
        steps = R.shape[0]
        out = {k: np.zeros_like(R) for k in ("V", "P", "Q", "Ustar")}
        out["S"] = np.zeros((steps, self.N, self.N))
        out["R"], out["r"] = R, r
        tot, vel, pot = 0.0, 0.0, 0.0
        for n in range(steps):
            A = self.compute_adjacency(P)
            S = A / np.max(np.abs(np.linalg.eigvalsh(A)))
            Q = self.relative_mass(P, A)
            out["V"][n], out["P"][n], out["Q"][n], out["S"][n] = V, P, Q, S
            # actuator limit: without it, agents that start 0.1 m apart get
            # accelerations ~1e4 from the 1/r^3 force and the simulation explodes
            out["Ustar"][n] = np.clip(self.optimal_control(V, R[n], P), -self.a_max, self.a_max)
            U = np.clip(controller(V, R[n], n, S, P, Q), -self.a_max, self.a_max)
            t, c, p = self.loss(V, R[n], U, P)
            tot, vel, pot = tot + t, vel + c, pot + p
            V, P = self.step(V, U), self.step_position(P, V, U)   # both use old V
        out["P_final"] = P
        out["cost"], out["cost_vel"], out["cost_pot"] = tot, vel, pot
        return out


def optimal(sys_):
    return lambda V, Rn, n, S, P, Q: sys_.optimal_control(V, Rn, P)


def min_distance(P):
    D = np.linalg.norm(P[:, None] - P[None], axis=2)
    np.fill_diagonal(D, np.inf)
    return D.min()


if __name__ == "__main__":
    s = CollisionSystem(N=100, seed=0)
    # sanity: the potential has its minimum at d0 and is continuous at gamma
    P2 = lambda r: np.array([[0.0, 0.0], [r, 0.0]])
    for r in (0.5, 1, 2, 4, 9.999, 10, 20):
        print(f"r = {r:6.3f}  U = {s.potential(P2(r))[0, 1]:.4f}  "
              f"force on agent 0 (x) = {-s.potential_gradient(P2(r))[0, 0]:+.4f}")
    # check the analytic gradient against finite differences
    P = s.initial_positions()[:20] / 10
    g, eps = s.potential_gradient(P), 1e-6
    Pe = P.copy(); Pe[3, 1] += eps
    fd = (s.potential(Pe).sum() - s.potential(P).sum()) / eps / 2   # each pair appears twice
    print("gradient check:", g[3, 1].round(6), fd.round(6))

    out = [s.simulate_collision(10, optimal(s)) for _ in range(20)]
    print("optimal controller, 20 runs: cost %.1f  (velocity %.1f + potential %.1f)" % (
        np.mean([o["cost"] for o in out]), np.mean([o["cost_vel"] for o in out]),
        np.mean([o["cost_pot"] for o in out])))
    a = np.concatenate([np.linalg.norm(o["Ustar"], axis=2).ravel() for o in out])
    print("|u*| percentiles 50/90/99/99.9/max:", np.percentile(a, [50, 90, 99, 99.9, 100]).round(1))
    print("min distance start -> end: %.2f -> %.2f" % (
        np.mean([min_distance(o["P"][0]) for o in out]),
        np.mean([min_distance(o["P_final"]) for o in out])))
    print("|q| percentiles 50/90/99:", np.percentile(
        np.concatenate([np.linalg.norm(o["Q"], axis=2).ravel() for o in out]), [50, 90, 99]).round(1))
