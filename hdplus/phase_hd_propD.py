#!/usr/bin/env python
"""HD+ property(D): THE sweep on the correlation-dominated box (the last open main-text
measurement). For each selector (ecg = |<cfg|Psi_ECG>| ranking, oracle = |FCI amplitude|
ranking) and subspace dimension D: diagonalize H in the top-D span, record E(D) and the
proton-density moment <r_p^2>(D), compared against the box FCI (energy) and the exact ECG
closed form (density). Fork question: does the density separate selectors that E(D) does
not, now that the box is correlation-dominated (W = 0.83)?
Reference: FROZEN (Alain 2026-09-02) — E = -0.597872408706, <r_p^2>_ECG = 4.26912."""
import numpy as np
from scipy.linalg import eigh

HD_DATA = "data"
d = np.load(HD_DATA + "/phase_hd_box_results.npz")
H = d["H"]; p_cfg = d["p_cfg"]; fci = d["fci"]
E_FCI = float(d["E_FCI"]); r2_ecg = float(d["r2_ecg"]); r2_fci = float(d["r2_fci"])
ne, npb = int(d["ne"]), int(d["npb"])
r2_p = d["r2_p"]
dim = ne*npb
print(f"box {ne} x {npb} = {dim}; E_FCI {E_FCI:.7f}; <r_p^2>: FCI {r2_fci:.4f} | ECG exact {r2_ecg:.4f}")

def props(vec):
    Tv = vec.reshape(ne, npb)
    dm_p = np.einsum("ik,il->kl", Tv.conj(), Tv).real
    return float(np.einsum("kl,kl->", dm_p, r2_p))

orders = {"ecg": np.argsort(-np.abs(p_cfg)), "oracle": np.argsort(-np.abs(fci))}
print(f"\n--- property(D): dE mHa vs box FCI; r2% = dev of <r_p^2> vs ECG exact ---")
print(f"{'D':>4} {'sel':>7} | {'dE':>8} | {'r2%':>8} | {'r2%vsFCI':>8}")
rows = []
for D in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512):
    if D >= dim: break
    for name, o in orders.items():
        idx = o[:D]
        w_, u_ = eigh(H[np.ix_(idx, idx)])
        vec = np.zeros(dim); vec[idx] = u_[:, 0]
        r2 = props(vec)
        rows.append((D, name, 1000*(w_[0]-E_FCI), 100*(r2/r2_ecg-1), 100*(r2/r2_fci-1)))
        print(f"{D:>4} {name:>7} | {1000*(w_[0]-E_FCI):>8.3f} | {100*(r2/r2_ecg-1):>8.2f} | {100*(r2/r2_fci-1):>8.2f}")

np.savez(HD_DATA + "/phase_hd_propD_results.npz",
         rows=np.array([(D, 0 if n == "ecg" else 1, a, b, c) for D, n, a, b, c in rows]),
         E_FCI=E_FCI, r2_ecg=r2_ecg, r2_fci=r2_fci)
print("saved phase_hd_propD_results.npz")
