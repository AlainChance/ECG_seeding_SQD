#!/usr/bin/env python
"""PsH hardware results from the archived sample sets (manuscript section 3.1.4): no IBM account, no QPU time.
Reads data/phase_psh2_qpu_results.npz (the valid configurations and counts of the finished job named in data/psh2_qpu_job.json,
4,096 shots per circuit), data/psh2_qpu_targets.npz (the distribution that the circuit of that job loads) and
data/phase_psh1c_results.npz (exact ECG projection), and rebuilds the box Hamiltonian.
Prints the hardware table and writes data/phase_psh2_qpu_archived.json. Run from the psh/ folder."""
import io
import json
import numpy as np
from scipy.linalg import eigh

SHOTS = 4096
src = io.open("phase_psh2_sqd_aer.py").read()
src = src.split('print("\\n=== SQD on Aer', 1)[0]
src = src.replace("from qiskit_aer import AerSimulator", "AerSimulator = None").replace("sim = AerSimulator()", "sim = None")
exec(src)          # H, ne, npb
d = np.load("data/phase_psh1c_results.npz")
p_cfg = d["p_cfg"]; E_FCI = float(d["wH0"]); rank = np.argsort(-np.abs(p_cfg))
z = np.load("data/phase_psh2_qpu_results.npz")
flat = lambda a: (a[:, 0]*ne + a[:, 1])*npb + a[:, 2]
dE = lambda idx: 1000*(float(eigh(H[np.ix_(idx, idx)], eigvals_only=True, subset_by_index=[0, 0])[0]) - E_FCI)
out = {}
for key, label in (("pair", "pair-correlated (ECG)"), ("uni", "uniform control")):
    a = z[key]; idx = flat(a); n = int(a[:, 3].sum())
    out[key] = dict(valid_shots=n, valid_percent=100*n/SHOTS, distinct=len(a), dE_mHa=dE(idx), ecg_weight=float(np.sum(p_cfg[idx]**2)))
    print(f"{label}: valid {n} of {SHOTS} ({100*n/SHOTS:.1f} %), distinct {len(a)}, dE {out[key]['dE_mHa']:.2f} mHa, ECG weight {out[key]['ecg_weight']:.4f}")
a = z["pair"]; idx = flat(a); top = idx[np.argsort(-a[:, 3], kind="stable")][:20]
out["top20_in_ecg_top100"] = int(np.isin(top, rank[:100]).sum())
print(f"{out['top20_in_ecg_top100']} of the 20 most-sampled configurations are in the ECG top-100")
for D in (128, 256):
    u = np.union1d(rank[:D], idx)
    out[f"top{D}_augmented"] = dict(configs=len(u), dE_mHa=dE(u), alone_mHa=dE(rank[:D]), ecg_topN_mHa=dE(rank[:len(u)]))
    print(f"ECG top-{D} alone {dE(rank[:D]):.2f} mHa; with the hardware sample ({len(u)} configurations) {dE(u):.2f} mHa; ECG top-{len(u)} {dE(rank[:len(u)]):.3f} mHa")
t = np.load("data/psh2_qpu_targets.npz")
P3 = (np.abs(p_cfg)**2).reshape(ne, ne, npb); P3 = P3/P3.sum()
now = P3.sum(axis=2)[:, :, None]*P3.sum(axis=(0, 1)); job = t["Pij"][:, :, None]*t["m3"]
out["circuit_fidelity"] = float(np.sum(np.sqrt(now*job))**2)
print(f"distribution loaded by the archived circuit vs the pair-correlated distribution of the ECG state: fidelity {out['circuit_fidelity']:.5f}")
json.dump(out, open("data/phase_psh2_qpu_archived.json", "w"), indent=1)
print("saved phase_psh2_qpu_archived.json")
