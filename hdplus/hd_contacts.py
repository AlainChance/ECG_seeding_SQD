#!/usr/bin/env python
"""HD+ contact densities of the K=141 state, in closed form: eD = delta(x2) (electron-deuteron), eP = delta(x1-x2)
(electron-proton); x1 = proton, x2 = electron, from the deuteron. GATE: c'Sc = 1.
Optional comparison with the public 500-function basis of S. Bubin (ATOM-MOL-nonBO, MIT licence, same masses):
  https://github.com/sbubin/ATOM-MOL-nonBO/blob/9dd5584a3bd1a71accba93454532bb7293de7a66/example_input/inout_1_500.txt
  python hd_contacts.py inout_1_500.txt
its linear coefficients are solved here and its energy is checked against the CURRENT_ENERGY of the file.
Without the file, the comparison values stored in data/hd_contacts.json are kept. Writes data/hd_contacts.json. Run from the hdplus/ folder."""
import json
import os
import sys
import numpy as np
from scipy.linalg import eigh

MD, MP = 3670.4829652, 1836.15267261
D = {"eD": np.array([0., 1.]), "eP": np.array([1., -1.])}
LAM = np.array([[(1/MD + 1/MP)/2, 1/(2*MD)], [1/(2*MD), (1/MD + 1)/2]])
POT = [(np.array([1., 0.]), 1.0), (np.array([0., 1.]), -1.0), (np.array([1., -1.]), -1.0)]

def matrices(rows):
    r = np.array(rows, float)
    L = np.zeros((len(r), 2, 2)); L[:, 0, 0] = r[:, 0]; L[:, 1, 0] = r[:, 1]; L[:, 1, 1] = r[:, 2]
    B = np.stack([np.stack([r[:, 3], r[:, 4]], 1), np.stack([r[:, 4], r[:, 5]], 1)], 1)
    A = L @ L.transpose(0, 2, 1) + 1j*B
    M = A.conj()[:, None] + A[None]
    S = np.pi**3*np.exp(-1.5*np.log(np.linalg.det(M))); Mi = np.linalg.inv(M)
    n = np.sqrt(np.outer(np.diag(S).real, np.diag(S).real)); S = S/n
    q = lambda d: np.einsum("i,...ij,j->...", d, Mi, d)
    H = 6*np.einsum("ab,kbc,klcd,lda->kl", LAM, A.conj(), Mi, A)
    for d, z in POT:
        H = H + z*2/np.sqrt(np.pi)*q(d)**-0.5
    return H*S, S, {k: S*(np.pi*q(d))**-1.5 for k, d in D.items()}

def contacts(c, S, C):
    return {k: float((c.conj() @ v @ c).real/(c.conj() @ S @ c).real) for k, v in C.items()}

st = json.load(open("data/hd_state_K141.json"))
c = np.array(st["c_re"]) + 1j*np.array(st["c_im"])
H, S, C = matrices(st["NonlinParam"])
norm = (c.conj() @ S @ c).real; E = (c.conj() @ H @ c).real/norm
print(f"K={st['K']}  E={E:.10f} (state {st['E']:.10f})   c'Sc = {norm:.10f}")
assert abs(norm - 1) < 1e-8 and abs(E - st["E"]) < 1e-9, "state gate FAILED"
out = {"E": st["E"], "K": st["K"], "contacts": contacts(c, S, C)}
old = "data/hd_contacts.json"
if len(sys.argv) == 1 and os.path.isfile(old) and "comparison" in (prev := json.load(open(old))):
    out["comparison"] = prev["comparison"]          # contacts of the 500-function basis, computed earlier with the file given
if len(sys.argv) > 1:
    rows = [l.replace("D", "E").split() for l in open(sys.argv[1])]
    E0 = [float(f[1]) for f in rows if f[:1] == ["CURRENT_ENERGY".replace("D", "E")]][0]
    H, S, C = matrices([f[1:] for f in rows if len(f) == 7 and f[0].isdigit()])
    w, v = eigh((H + H.conj().T)/2, (S + S.conj().T)/2)
    print(f"comparison basis: K={len(S)}  E={w[0]:.10f} (file {E0:.10f})")
    assert abs(w[0] - E0) < 1e-8, "comparison energy gate FAILED"
    out["comparison"] = {"source": "ATOM-MOL-nonBO, example_input/inout_1_500.txt", "K": len(S), "E": float(w[0]), "contacts": contacts(v[:, 0], S, C)}
for k, v in out["contacts"].items():
    r = out.get("comparison", {}).get("contacts", {}).get(k)
    print(f"<{k}> = {v:.7f}" + (f"   (500-function basis {r:.7f}; dev {100*(v/r-1):+.2f} %)" if r else ""))
json.dump(out, open("data/hd_contacts.json", "w"), indent=1)
print("wrote hd_contacts.json")
