#!/usr/bin/env python
"""Post-process the HD+ QPU job (retrieval consumes no QPU time): decode both pubs, filter
valid (i,j) configs, subspace-diagonalize in the box H, compare to Aer/E(D); report QPU
seconds; save phase_hd_qpu_results.npz."""
import json
import numpy as np
from scipy.linalg import eigh
from qiskit_ibm_runtime import QiskitRuntimeService

HD_DATA = "data"
d = np.load(HD_DATA + "/phase_hd_box_results.npz")
H = d["H"]; p_cfg = d["p_cfg"]; E_FCI = float(d["E_FCI"])
ne, npb = int(d["ne"]), int(d["npb"])
NQ = int(np.ceil(np.log2(max(ne, npb))))

rec = json.load(open(HD_DATA + "/hd_qpu_job.json"))
service = QiskitRuntimeService()
job = service.job(rec["job_id"])
res = job.result()
try:
    print("QPU usage (s):", job.usage())
except Exception as ex:
    print("usage n/a:", ex)

def decode(counts):
    valid = {}; tot = 0
    for bits, ct in counts.items():
        b = bits.replace(" ", "")
        j = int(b[:NQ], 2); i = int(b[NQ:], 2)
        tot += ct
        if i < ne and j < npb:
            valid[(i, j)] = valid.get((i, j), 0) + ct
    return valid, tot

def solve(cfgs):
    idx = np.array([i*npb + j for (i, j) in cfgs])
    return float(eigh(H[np.ix_(idx, idx)])[0][0]), idx

labels = rec.get("pubs", ["ECG joint", "uniform control"])
hw = {}
for pi, label in enumerate(labels):
    counts = res[pi].data.meas.get_counts()
    valid, tot = decode(counts)
    hw[label] = valid
    e, idx = solve(list(valid.keys()))
    wcap = float(np.sum(np.abs(p_cfg[idx])**2))
    print(f"{label}: shots {tot}, valid {sum(valid.values())} ({100*sum(valid.values())/tot:.1f}%), "
          f"distinct {len(valid)}, E = {e:.6f} (dE {1000*(e-E_FCI):7.2f} mHa), ECG-weight {wcap:.4f}")

rank = np.argsort(-np.abs(p_cfg))
for label in labels[:-1]:                      # augmentation from each ECG proposer
    samp = set(i*npb + j for (i, j) in hw[label])
    for D in (64, 128):
        ref = set(rank[:D].tolist())
        union = np.array(sorted(ref | samp))
        e = float(eigh(H[np.ix_(union, union)])[0][0])
        print(f"ref top-{D} + {label} ({len(union)} cfgs): dE {1000*(e-E_FCI):6.2f} mHa")
np.savez(HD_DATA + "/phase_hd_qpu_results.npz",
         **{f"pub{pi}": np.array([[i, j, c] for (i, j), c in hw[l].items()])
            for pi, l in enumerate(labels)},
         labels=np.array(labels))
print("saved phase_hd_qpu_results.npz")
