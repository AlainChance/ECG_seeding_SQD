#!/usr/bin/env python3
"""Contact densities of the INFINITE-nuclear-mass 4He-mue twin (K=141 re-solve).
No Earwood reference exists at infinite mass — these values ARE the reference for the
clamped-nucleus orbital box (identical Hamiltonian). Same marginal-density formula and
self-normalization as mu_contacts.py; finite-mass values printed alongside for context."""
import json
import numpy as np

st = json.load(open("data/mu_state_inf_K141.json"))
K = st["K"]; c = np.array(st["c"])
print(f"K={K}  E={st['E']:.10f}  seed={st['seed']}")
As = []
for m in range(K):
    L = np.zeros((2, 2)); q = 0
    for a in range(2):
        for b in range(a, 2):
            L[b, a] = st["vechL"][m][q]; q += 1
    As.append(L @ L.T)
As = np.stack(As)
sself = np.array([np.pi**3/np.linalg.det(2*A)**1.5 for A in As])

D = {"muN": np.array([1.0, 0.0]), "eN": np.array([0.0, 1.0]), "emu": np.array([1.0, -1.0])}
S = np.zeros((K, K)); C = {k: np.zeros((K, K)) for k in D}
for m in range(K):
    for n in range(K):
        M = As[m] + As[n]
        Minv = np.linalg.inv(M)
        Z = np.pi**3/np.linalg.det(M)**1.5
        nn = np.sqrt(sself[m]*sself[n])
        S[m, n] = Z/nn
        for k, d in D.items():
            C[k][m, n] = Z*(np.pi*float(d @ Minv @ d))**(-1.5)/nn
norm = float(c @ S @ c)
print("c'Sc =", norm)
FIN = {"muN": 2.0390e7, "eN": 0.31570, "emu": 0.314116}  # our finite-mass values, context only
print(f"{'op':>5} | {'inf-mass (BOX REF)':>18} | {'finite-mass (ours)':>18}")
out = {}
for k in ("muN", "eN", "emu"):
    v = float(c @ C[k] @ c)/norm
    out[k] = v
    print(f"{k:>5} | {v:>18.6f} | {FIN[k]:>18.6f}")
json.dump({"E": st["E"], "contacts": out},
          open("data/inf_twin_reference.json", "w"))
print("wrote inf_twin_reference.json")
