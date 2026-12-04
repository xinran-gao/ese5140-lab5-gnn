# ESE 5140 Lab 5 — Distributed Learning with Graph Neural Networks

Flocking / velocity consensus of 100 agents with a d = 2 nearest-neighbour
communication network, solved with centralized, decentralized and learned
(delayed GNN) controllers. Costs are summed over the 100 time steps and
averaged over 100 simulations (same convention as the official notebook).

| File | Question |
|---|---|
| `consensus.py` | Q2.1 system simulator, eqs. (12)–(16) |
| `q2_2_centralized.py` | Q2.2 optimal centralized controller |
| `networks.py` | Q2.3 d-nearest-neighbour communication network |
| `q2_4_decentralized.py` | Q2.4 decentralized heuristic with K-hop delayed information |
| `gnn.py` | Delayed graph filters and GNN, eqs. (22)–(25), (27) |
| `q3_1_gnn.py`, `q3_1_plot.py` | Q3.1 GNN trained by imitation learning + DAgger |
| `mobile.py`, `q4_1_mobility.py` | Q4.1 agent mobility and time-varying networks |
| `q4_3_mobile_gnn.py` | Q4.3 GNN retrained on time-varying networks |
| `collision.py` | Section 5 potential, loss and optimal controller, eqs. (28)–(31) |
| `q5_2_collision_gnn.py` | Q5.2 GNN with inputs V, R, Q |
| `q5_2b_inverse_distance.py` | Q5.2 follow-up with inverse-distance relative features |
| `diag_q5.py` | Close-pair diagnostics for Section 5 |

## Results

| Controller | Average cost |
|---|---|
| No control | 106.2 |
| Optimal centralized (Q2.2) | 2.24 |
| Decentralized heuristic, K = 1 / 3 / 10 (Q2.4) | 404.3 / 165.8 / 93.0 |
| GNN, fixed network (Q3.1) | 56.1 |
| Q3.1 GNN with mobile agents (Q4.1) | 54.8 |
| GNN retrained with mobility (Q4.3, 3 seeds) | 59.4 / 55.9 / 75.9 |

Section 5 (cost (29) = velocity part + potential part):

| Controller | Cost | Velocity | Potential | Pairs < 1 m at end |
|---|---|---|---|---|
| Optimal centralized (30) | 168.5 | 8.4 | 160.1 | 0.00 |
| GNN with V, R, Q | 220.8 | 59.2 | 161.6 | 1.60 |
| GNN with V, R, Q, w⁽²⁾, w⁽⁴⁾ | 219.9 | 59.7 | 160.3 | 0.00 |

## Notes

- Eq. (28) in the handout has the sign of the log term flipped (the printed
  potential is monotonically decreasing); the corrected potential
  `d0²/r² + log(r²/d0²)` with its minimum at `r = d0` is used here.
- In Section 5 accelerations are clipped to ±3 m/s² per component, as in the
  official notebook; otherwise the 1/r³ repulsion makes the simulation diverge.
- With d = 2 the communication network splits into about 10 connected
  components, which bounds what any decentralized controller can achieve.

Requires `numpy`, `torch`, `matplotlib`. Run each script from this folder.
