#!/usr/bin/env python
"""Ps- contact densities of the K=128 final state. Symmetrized state Y = (1 + P23)
(electron singlet), particles (e+, e-, e-); internal coords x1 = r2-r1, x2 = r3-r1 so
P23 swaps x1<->x2. Same machinery as ps2_contacts.py (group of order 2); GATE: python
S_sym == harness S elementwise up to one global factor.
Targets [Frolov2009]: E gate -0.2620050702330; <delta+-> ~ 2.07332e-2 PER PAIR (derived:
Gamma_2g 2.08048530525e9 / 100.3456053781e9, his Eq. 4 with n = 2)."""
import json

import numpy as np

st = json.load(open("data/psm_state_K128.json"))
K = st["K"]; c = np.array(st["c"])
S_h = np.array(st["S"]).reshape(K, K)
print(f"K={K}  E={st['E']:.10f}")

As = []
for m in range(K):
    L = np.zeros((2, 2)); q = 0
    for a in range(2):
        for b in range(a, 2):
            L[b, a] = st["vechL"][m][q]; q += 1
    As.append(L @ L.T)
As = np.stack(As)

group = [np.eye(2), np.array([[0., 1], [1, 0]])]        # {e, P23}
D = {"pm_12": np.array([1., 0]), "pm_13": np.array([0., 1]), "mm": np.array([-1., 1])}
PM_ORBIT = ["pm_12", "pm_13"]

sself = np.zeros(K)
for m in range(K):
    for T in group:
        M = As[m] + T.T @ As[m] @ T
        sself[m] += np.pi**3 / np.linalg.det(M)**1.5    # harness: symmetrized fn unit norm

S = np.zeros((K, K))
C = {k: np.zeros((K, K)) for k in D}
for m in range(K):
    Am = As[m]
    for n in range(K):
        nn = np.sqrt(sself[m]*sself[n])
        for T in group:
            M = Am + T.T @ As[n] @ T
            Z = np.pi**3 / np.linalg.det(M)**1.5
            S[m, n] += Z/nn
            Minv = np.linalg.inv(M)
            for k, d in D.items():
                C[k][m, n] += Z*(np.pi*float(d @ Minv @ d))**(-1.5)/nn

mask = np.abs(S) > 1e-12
ratio = S_h[mask]/S[mask]
g0 = np.median(ratio)
dev = np.max(np.abs(ratio/g0 - 1.0))
print(f"GATE S: global factor {g0:.6f}  max relative deviation {dev:.3e}")
assert dev < 1e-8, "S gate FAILED"

norm = float(c @ S @ c)
res = {k: float(c @ C[k] @ c)/norm for k in D}
pm = np.mean([res[k] for k in PM_ORBIT])
TGT = 2.08048530525e9/100.3456053781e9
print(f"<delta+->  per pair = {pm:.6e}   (Frolov-derived {TGT:.6e}; dev {(pm/TGT-1)*100:+.2f} %)")
print(f"<delta-->  (e-e-)   = {res['mm']:.6e}")
g2 = 100.3456053781e9*pm
print(f"Gamma_2g = {g2:.6e} s^-1   (Frolov 2.08048530525e9; dev {(g2/2.08048530525e9-1)*100:+.2f} %)")
json.dump({"E": st["E"], "delta_pm_per_pair": pm, "delta_mm": res["mm"],
           "Gamma_2g": g2, "S_gate_dev": float(dev)},
          open("data/psm_contacts.json", "w"))
print("wrote psm_contacts.json")
