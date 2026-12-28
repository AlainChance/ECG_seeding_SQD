#!/usr/bin/env python
"""HD+ hardware results from the archived sample sets (manuscript section 3.1.5): no IBM account, no QPU time.
Reads data/phase_hd_qpu_results.npz (the valid configurations and counts of the finished job named in data/hd_qpu_job.json,
4,096 shots per circuit), data/hd_qpu_targets.npz (the joint distribution from which the circuits of that job were built) and
data/phase_hd_box_results.npz (box Hamiltonian and exact ECG projection).
Prints the hardware table and writes data/phase_hd_qpu_archived.json. Run from the hdplus/ folder."""
import json
import numpy as np
from scipy.linalg import eigh

SHOTS = 4096
d = np.load("data/phase_hd_box_results.npz")
H = d["H"]; p2 = np.abs(d["p_cfg"])**2; E_FCI = float(d["E_FCI"]); npb = int(d["npb"]); rank = np.argsort(-p2)
z = np.load("data/phase_hd_qpu_results.npz")
dE = lambda idx: 1000*(float(eigh(H[np.ix_(idx, idx)], eigvals_only=True, subset_by_index=[0, 0])[0]) - E_FCI)
out = {}
for key, label in (("pub0", "ECG joint"), ("pub1", "ECG product-marginals"), ("pub2", "uniform control")):
    a = z[key]; idx = a[:, 0]*npb + a[:, 1]; n = int(a[:, 2].sum())
    r = out[key] = dict(circuit=label, valid_shots=n, valid_percent=100*n/SHOTS, distinct=len(a), dE_mHa=dE(idx),
                        ecg_weight=float(p2[idx].sum()), ecg_topN_mHa=dE(rank[:len(a)]))
    print(f"{label}: valid {n} of {SHOTS} ({r['valid_percent']:.1f} %), distinct {len(a)}, dE {r['dE_mHa']:.3f} mHa, "
          f"ECG weight {r['ecg_weight']:.4f}; ECG top-{len(a)} {r['ecg_topN_mHa']:.4f} mHa")
    if key == "pub2": continue
    for D in (64, 128):
        u = np.union1d(rank[:D], idx)
        r[f"top{D}_augmented"] = dict(configs=len(u), dE_mHa=dE(u), ecg_topN_mHa=dE(rank[:len(u)]))
        print(f"   with ECG top-{D} ({len(u)} configurations): {dE(u):.4f} mHa; ECG top-{len(u)}: {dE(rank[:len(u)]):.4f} mHa")
job = np.load("data/hd_qpu_targets.npz")["P2"]; now = d["P2"]/d["P2"].sum()
prod = lambda P: P.sum(axis=1)[:, None]*P.sum(axis=0)
out["circuit_fidelity"] = dict(joint=float(np.sum(np.sqrt(now*job))**2), marginals=float(np.sum(np.sqrt(prod(now)*prod(job)))**2))
print("distributions loaded by the archived circuits vs those of the ECG state: fidelity joint %.6f, product-marginals %.6f"
      % (out["circuit_fidelity"]["joint"], out["circuit_fidelity"]["marginals"]))
json.dump(out, open("data/phase_hd_qpu_archived.json", "w"), indent=1)
print("saved phase_hd_qpu_archived.json")
