"""Lab 5 - Section 3: delayed graph filter and GNN, eqs. (22)-(25)."""
import numpy as np
import torch
import torch.nn as nn


def normalized_adjacency(A):
    """S = A / lambda_max(A): same sparsity as A, spectrum inside [-1, 1]."""
    lam_max = np.max(np.abs(np.linalg.eigvalsh(A)))
    return A / lam_max


def shift_in_time(Y):
    """Y[:, n] -> Y[:, n-1]  (one time step of delay, zeros before n = 0).
    Y has shape (batch, time, N, F)."""
    zeros = torch.zeros_like(Y[:, :1])
    return torch.cat([zeros, Y[:, :-1]], dim=1)


class DelayedGraphFilter(nn.Module):
    """Z_n = sum_{k=0..K} Y_nk H_k,  with  Y_n0 = X_n,  Y_nk = S_n Y_(n-1)(k-1)."""

    def __init__(self, F_in, F_out, K):
        super().__init__()
        self.K = K
        self.H = nn.Parameter(torch.randn(K + 1, F_in, F_out) / np.sqrt(F_in * (K + 1)))
        self.bias = nn.Parameter(torch.zeros(F_out))

    def forward(self, X, S):
        # X: (B, T, N, F_in)    S: (B, N, N) fixed network, or (B, T, N, N) time-varying
        if S.dim() == 3:
            S = S[:, None]                       # same S at every time step
        Y = X                                    # Y_n0 = X_n
        Z = Y @ self.H[0]
        for k in range(1, self.K + 1):
            Y = S @ shift_in_time(Y)             # Y_nk = S_n Y_(n-1)(k-1)   (23)
            Z = Z + Y @ self.H[k]                # sum_k Y_nk H_k            (24)
        return Z + self.bias


class DelayedGNN(nn.Module):
    """Stack of delayed graph filters with a pointwise nonlinearity in between."""

    def __init__(self, features=(4, 64, 2), taps=(4, 1)):
        super().__init__()
        self.layers = nn.ModuleList(
            DelayedGraphFilter(features[l], features[l + 1], taps[l])
            for l in range(len(taps)))
        self.sigma = nn.Tanh()
        # an output at time n depends on inputs from n - sum(taps) ... n
        self.memory = sum(taps) + 1

    def forward(self, X, S):
        Z = X
        for l, layer in enumerate(self.layers):
            Z = layer(Z, S)
            if l < len(self.layers) - 1:         # no nonlinearity on the output layer
                Z = self.sigma(Z)
        return Z


class GNNController:
    """Use a trained GNN as a controller in ConsensusSystem.simulate.

    Each agent only needs its last `memory` inputs and its neighbours' messages;
    here we simulate all agents at once by running the GNN on a short window.
    """

    def __init__(self, model, S=None):
        self.model = model
        self.S_fixed = S                 # fixed network (Q3.1); None -> S_n given each step
        self.window, self.S_window = [], []

    def __call__(self, V, Rn, n, Sn=None):
        if n == 0:
            self.window, self.S_window = [], []
        Sn = self.S_fixed if Sn is None else Sn
        X = np.concatenate([Rn, V], axis=1)                       # (N, 4): [r_in, v_in]
        m = self.model.memory
        self.window = (self.window + [X])[-m:]
        self.S_window = (self.S_window + [Sn])[-m:]               # S_n of each step, eq. (27)
        Xw = torch.as_tensor(np.stack(self.window), dtype=torch.float32)[None]
        Sw = torch.as_tensor(np.stack(self.S_window), dtype=torch.float32)[None]
        with torch.no_grad():
            U = self.model(Xw, Sw)[0, -1]                         # output at time n
        return U.numpy().astype(float)
