#!/usr/bin/env python3
"""Contact densities of the 4He-mue K=70 state vs Earwood Table 5.6 (Z=2 row):
delta_muN = 20700142, delta_emu = 0.313758, delta_eN = 0.320631 (his error model: ~7/5/6 sig figs).
Marginal-density formula (per-axis 2x2 M): <delta^3(d.x)> = Z * (pi d'M^-1 d)^(-3/2),
Z = pi^3/det(M)^{3/2}. Identity operator; per-function self-normalization; norm = c'Sc."""
import json
import numpy as np

st = json.load(open("data/mu_state_K70.json"))
K = st["K"]; c = np.array(st["c"])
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
out = {}
REF = {"muN": 20700142.0, "eN": 0.320631, "emu": 0.313758}
print(f"{'op':>5} | {'ours':>16} | {'Earwood':>14} | {'rel dev':>9}")
for k in ("muN", "eN", "emu"):
    v = float(c @ C[k] @ c)/norm
    out[k] = v
    print(f"{k:>5} | {v:>16.6f} | {REF[k]:>14.6f} | {abs(v-REF[k])/REF[k]:>9.2e}")
json.dump({"E": st["E"], "contacts": out},
          open("data/mu_contacts.json", "w"))
print("wrote mu_contacts.json")
