"""Lab 5 - Question 2.1: system simulation, eqs. (12)-(16)."""
import numpy as np


def gaussian_with_norm(expected_norm, size, rng):
    """2D Gaussian whose expected norm is `expected_norm` (footnote 1 of the lab).

    In 2D with i.i.d. N(0, s^2) components, E||X|| = s * sqrt(pi/2),
    so to get E||X|| = e we pick s = e * sqrt(2/pi).
    """
    sigma = expected_norm * np.sqrt(2 / np.pi)
    return rng.normal(0.0, sigma, size=size)


class ConsensusSystem:
    def __init__(self, N=100, Ts=0.1, lam=1.0,
                 r0_norm=1.0,      # E||r_0||      initial reference velocity
                 dr_norm=1.0,      # E||Δr_n||     reference acceleration
                 bias_norm=4.0,    # E||Δr_i||     per-agent observation bias
                 dv_norm=1.0,      # E||Δv_i||     initial velocity-estimate bias
                 seed=None):
        self.N, self.Ts, self.lam = N, Ts, lam
        self.r0_norm, self.dr_norm = r0_norm, dr_norm
        self.bias_norm, self.dv_norm = bias_norm, dv_norm
        self.rng = np.random.default_rng(seed)

    # ---- eqs. (12) and (13) -------------------------------------------------
    def generate_references(self, T):
        """Simulate T/Ts steps.

        Returns
          r  : (steps, 2)     true reference velocity r_n          (12)
          R  : (steps, N, 2)  what each agent observes r_in = r_n + Δr_i  (13)
          V0 : (N, 2)         initial velocity estimates v_i0 = r_0 + Δv_i
        """
        steps = int(round(T / self.Ts))
        r = np.zeros((steps, 2))
        r[0] = gaussian_with_norm(self.r0_norm, 2, self.rng)
        for n in range(steps - 1):
            dr = gaussian_with_norm(self.dr_norm, 2, self.rng)   # white, new every step
            r[n + 1] = r[n] + self.Ts * dr

        bias = gaussian_with_norm(self.bias_norm, (self.N, 2), self.rng)  # fixed in time
        R = r[:, None, :] + bias[None, :, :]

        V0 = r[0] + gaussian_with_norm(self.dv_norm, (self.N, 2), self.rng)
        return r, R, V0

    # ---- eq. (14) -----------------------------------------------------------
    def step(self, V, U):
        """v_i(n+1) = v_in + Ts * u_in, for all agents at once."""
        return V + self.Ts * U

    # ---- eq. (16) -----------------------------------------------------------
    def cost(self, V, R, U):
        """c(V_n, R_n, U_n) at one time instant. V, R, U are (N, 2)."""
        target = R.mean(axis=0)                       # (1/N) sum_j r_jn
        track = np.sum((V - target) ** 2) / (2 * self.N)
        energy = self.lam * np.sum((self.Ts * U) ** 2) / (2 * self.N)
        return track + energy

    # ---- helper: run any controller over a whole trajectory -----------------
    def simulate(self, T, controller):
        """controller(V, R_n, n) -> U (N,2). Returns V trajectory and the cost
        summed over time steps (same convention as the official lab notebook)."""
        r, R, V = self.generate_references(T)
        steps = R.shape[0]
        Vs, costs = np.zeros_like(R), []
        for n in range(steps):
            Vs[n] = V
            U = controller(V, R[n], n)
            costs.append(self.cost(V, R[n], U))
            V = self.step(V, U)
        return r, R, Vs, float(np.sum(costs))


if __name__ == "__main__":
    sys_ = ConsensusSystem(N=100, seed=0)
    r, R, V0 = sys_.generate_references(T=10)
    print("r shape", r.shape, " R shape", R.shape, " V0 shape", V0.shape)

    # sanity check footnote 1: empirical E||X|| should be close to the target
    x = gaussian_with_norm(4.0, (200000, 2), sys_.rng)
    print("E||bias|| target 4.0 -> empirical", np.linalg.norm(x, axis=1).mean().round(3))

    # test: do nothing (U = 0); cost averaged over the 100 time instants
    zero = lambda V, Rn, n: np.zeros_like(V)
    costs = [sys_.simulate(10, zero)[3] for _ in range(100)]
    print("U = 0  ->  average cost over 100 runs:", np.mean(costs).round(3))
