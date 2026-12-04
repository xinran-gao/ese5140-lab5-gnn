import sys; sys.argv=['x','9']
import numpy as np, torch
from collision import CollisionSystem, optimal
from gnn import DelayedGNN, GNNController
import importlib.util
# reuse controller class without running the training script
src=open('q5_2_collision_gnn.py',encoding='utf-8').read().split('# ---- data')[0]
exec(src)
m5=DelayedGNN(features=(6,64,2),taps=(4,1)); m5.load_state_dict(torch.load('gnn_q5_2.pt')); m5.eval()
m4=DelayedGNN(features=(4,64,2),taps=(4,1)); m4.load_state_dict(torch.load('gnn_q4_3.pt')); m4.eval()
def pairs(P,th):
    D=np.linalg.norm(P[:,None]-P[None],axis=2); np.fill_diagonal(D,np.inf); return (D<th).sum()/2
def run(name,mk):
    s=CollisionSystem(N=100,seed=20); r=[]
    for _ in range(100):
        o=s.simulate_collision(10,mk(s)); P=o['P']
        r.append([pairs(P[0],1),pairs(P[-1],1),pairs(P[0],10),pairs(P[-1],10),
                  np.mean([pairs(p,0.5) for p in P])])
    r=np.mean(r,0)
    print(f'{name:26s} pairs<1m {r[0]:.2f}->{r[1]:.2f}   pairs<gamma {r[2]:.1f}->{r[3]:.1f}   pairs<0.5m (time avg) {r[4]:.3f}')
cons=lambda s:(lambda V,Rn,n,S,P,Q:-(V-Rn.mean(0))/(s.Ts*(1+s.lam)))
run('optimal (30)',lambda s:optimal(s))
run('no potential (17)',cons)
run('Q4.3 GNN (R,V)',lambda s:(lambda c:(lambda V,Rn,n,S,P,Q:c(V,Rn,n,S)))(GNNController(m4)))
run('Q5.2 GNN (R,V,Q)',lambda s:CollisionGNNController(m5))
