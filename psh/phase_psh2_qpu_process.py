#!/usr/bin/env python
"""Post-process the PsH-2 QPU job: decode hardware counts, filter valid configs,
subspace-diagonalize, compare against the Aer curves. Also report QPU seconds consumed."""
import io
import json
import numpy as np
from scipy.linalg import eigh
from qiskit_ibm_runtime import QiskitRuntimeService

src = io.open("phase_psh2_sqd_aer.py").read()
src = src.split('print("\\n=== SQD on Aer', 1)[0]
src = src.replace("from qiskit_aer import AerSimulator", "AerSimulator = None") \
         .replace("sim = AerSimulator()", "sim = None")
exec(src)          # H, ne, npb, dim, E_FCI via npz below
d = np.load("data/phase_psh1c_results.npz")
p_cfg = d["p_cfg"]; E_FCI = float(d["wH0"])

rec = json.load(open("data/psh2_qpu_job.json"))
service = QiskitRuntimeService()
job = service.job(rec["job_id"])
res = job.result()
try:
    print("QPU usage (s):", job.usage())
except Exception as ex:
    print("usage n/a:", ex)
try:
    print("remaining after job:", service.usage().get("usage_remaining_seconds"))
except Exception:
    pass

def decode(counts):
    valid = {}
    tot = 0
    for bits, ct in counts.items():
        b = bits.replace(" ", "")
        tot += ct
        k = int(b[:NQ], 2); j = int(b[NQ:2*NQ], 2); i = int(b[2*NQ:], 2)
        if i < ne and j < ne and k < npb:
            valid[(i, j, k)] = valid.get((i, j, k), 0) + ct
    return valid, tot

def solve(cfgs):
    idx = np.array([(i*ne + j)*npb + k for (i, j, k) in cfgs])
    return float(eigh(H[np.ix_(idx, idx)])[0][0]), idx

labels = ["pair-correlated (ECG)", "uniform control"]
hw_cfgs = {}
for pi, label in enumerate(labels):
    counts = res[pi].data.meas.get_counts()
    valid, tot = decode(counts)
    hw_cfgs[label] = valid
    nvalid = sum(valid.values())
    e, idx = solve(list(valid.keys()))
    # ECG-weight capture of the valid sample set
    wcap = float(np.sum(np.abs(p_cfg[idx])**2))
    print(f"{label}: shots {tot}, valid {nvalid} ({100*nvalid/tot:.1f}%), "
          f"distinct {len(valid)}, E = {e:.6f} (dE {1000*(e-E_FCI):7.2f} mHa), "
          f"ECG-weight captured {wcap:.4f}")

# top-weighted head of the hardware pair sample vs ECG ranking
pair = hw_cfgs[labels[0]]
top_hw = sorted(pair.items(), key=lambda x: -x[1])[:20]
rank = np.argsort(-np.abs(p_cfg))
top_ecg = set(rank[:100].tolist())
hits = sum(1 for (c_, ct) in top_hw if ((c_[0]*ne + c_[1])*npb + c_[2]) in top_ecg)
print(f"hardware pair-proposer: {hits}/20 of its most-sampled configs are in the ECG top-100")

# reference augmentation with hardware samples
for D in (128, 256):
    ref = set(rank[:D].tolist())
    samp = set((i*ne + j)*npb + k for (i, j, k) in pair)
    union = np.array(sorted(ref | samp))
    e = float(eigh(H[np.ix_(union, union)])[0][0])
    print(f"ref top-{D} ∪ hardware-sampled ({len(union)} cfgs): dE {1000*(e-E_FCI):6.2f} mHa")
np.savez("data/phase_psh2_qpu_results.npz",
         pair=np.array([[i, j, k, c] for (i, j, k), c in pair.items()]),
         uni=np.array([[i, j, k, c] for (i, j, k), c in hw_cfgs[labels[1]].items()]))
print("saved phase_psh2_qpu_results.npz")
