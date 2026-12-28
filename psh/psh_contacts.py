#!/usr/bin/env python
"""PsH contact densities of the K=200 state, in closed form. Symmetrized state Y = (1 + P12) (electron singlet);
coordinates x1, x2 = electrons, x3 = positron, all from the fixed nucleus. Each basis function has unit norm including Y;
GATE: c'Sc = 1. Channels: eN = delta(x1) + delta(x2), pN = delta(x3), eP = delta(x1-x3) + delta(x2-x3), ee = delta(x1-x2).
Literature values: J. Mitroy, Phys. Rev. A 73, 054502 (2006), arXiv:physics/0603109, Table I, N = 1800:
<delta(e- - e-)> = 4.37639e-3, <delta(H+ - e+)> = 1.62828e-3, two-photon annihilation rate 2.47178e9 s^-1. The rate here is
pi alpha^4 (c/a0) <eP> = 5.046970e10 <eP> s^-1 (lowest order, as in that paper: half of its 1.009394e11 s^-1). Writes data/psh_contacts.json. Run from the psh/ folder."""
import json
import numpy as np

st = json.load(open("data/psh_state_K200.json"))
K = st["K"]; c = np.array(st["c"])
L = np.zeros((K, 3, 3)); q = 0
for a in range(3):
    for b in range(a, 3):
        L[:, b, a] = np.array(st["vechL"])[:, q]; q += 1
A = L @ L.transpose(0, 2, 1)
P = np.array([[0., 1, 0], [1, 0, 0], [0, 0, 1]])
D = {"eN": [[1, 0, 0], [0, 1, 0]], "pN": [[0, 0, 1]], "eP": [[1, 0, -1], [0, 1, -1]], "ee": [[1, -1, 0]]}
S = np.zeros((K, K)); C = {k: np.zeros((K, K)) for k in D}
for B in (A, P @ A @ P):
    M = A[:, None] + B[None]
    Z = np.pi**4.5/np.linalg.det(M)**1.5; Mi = np.linalg.inv(M)
    S += Z
    for k, ds in D.items():
        for d in np.array(ds, float):
            C[k] += Z*(np.pi*np.einsum("i,...ij,j->...", d, Mi, d))**-1.5
nn = np.sqrt(np.outer(np.diag(S), np.diag(S)))
norm = float(c @ (S/nn) @ c)
print(f"K={K}  E={st['E']:.10f}   c'Sc = {norm:.10f}")
assert abs(norm - 1.0) < 1e-8, "coefficient normalization gate FAILED"
res = {k: float(c @ (v/nn) @ c)/norm for k, v in C.items()}
LIT = {"ee": 4.37639e-3, "pN": 1.62828e-3}
for k, v in res.items():
    print(f"<{k}> = {v:.8f}" + (f"   (Mitroy {LIT[k]:.8f}; dev {100*(v/LIT[k]-1):+.2f} %)" if k in LIT else ""))
rate = 5.046970e10*res["eP"]
print(f"two-photon annihilation rate {rate:.5e} s^-1   (Mitroy 2.47178e+09; dev {100*(rate/2.47178e9-1):+.2f} %)")
json.dump({"E": st["E"], "K": K, "contacts": res, "rate_2gamma_per_s": rate}, open("data/psh_contacts.json", "w"), indent=1)
print("wrote psh_contacts.json")
