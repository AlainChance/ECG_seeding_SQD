#!/usr/bin/env python
"""HD+ QPU submission (requires Alain's explicit per-job go with a seconds estimate):
ONE Sampler job, 2 pubs (ECG joint proposer + uniform control), 2 x NQ qubits, 4096 shots
each. Loads the box from phase_hd_box_results.npz (built from the REAL post-deep state).
Set HD_QPU_DRYRUN=1 to transpile + report depths/quota WITHOUT submitting (the estimate
step); only HD_QPU_DRYRUN=0 submits. Job record -> hd_qpu_job.json."""
import json
import os
import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import StatePreparation
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2

HD_DATA = "data"
DRY = os.environ.get("HD_QPU_DRYRUN", "1") != "0"
d = np.load(HD_DATA + "/phase_hd_box_results.npz")
P2 = d["P2"]; ne, npb = int(d["ne"]), int(d["npb"])
NQ = int(np.ceil(np.log2(max(ne, npb))))
print(f"box {ne} x {npb}; 2 x {NQ} = {2*NQ} qubits; state {d['state']}")

service = QiskitRuntimeService()
try:
    print("usage:", json.dumps(service.usage(), indent=1, default=str)[:500])
except Exception as ex:
    print("usage query unavailable:", ex)
backend = service.least_busy(operational=True, simulator=False, min_num_qubits=2*NQ)
print("backend:", backend.name)

def joint_circ(Pij):
    amp = np.zeros(2**(2*NQ))
    for i in range(ne):
        for j in range(npb):
            amp[i + (2**NQ)*j] = np.sqrt(max(Pij[i, j], 0.0))
    amp /= np.linalg.norm(amp)
    qc = QuantumCircuit(2*NQ)
    qc.append(StatePreparation(amp), range(2*NQ))
    qc.measure_all()
    return qc

def reg_prep(probs):
    amp = np.zeros(2**NQ); amp[:len(probs)] = np.sqrt(np.maximum(probs, 0.0))
    amp /= np.linalg.norm(amp)
    return StatePreparation(amp)

qc_joint = joint_circ(P2/P2.sum())
# product-marginals proposer: two INDEPENDENT register preparations — shallow enough to
# retain ECG structure on hardware (the joint prep is noise-dominated at its depth)
m_e = P2.sum(axis=1); m_p = P2.sum(axis=0)
qc_prod = QuantumCircuit(2*NQ)
qc_prod.append(reg_prep(m_e/m_e.sum()), range(0, NQ))
qc_prod.append(reg_prep(m_p/m_p.sum()), range(NQ, 2*NQ))
qc_prod.measure_all()
qc_uni = QuantumCircuit(2*NQ)
qc_uni.append(reg_prep(np.ones(ne)/ne), range(0, NQ))
qc_uni.append(reg_prep(np.ones(npb)/npb), range(NQ, 2*NQ))
qc_uni.measure_all()

pm = generate_preset_pass_manager(backend=backend, optimization_level=3)
t_joint = pm.run(qc_joint)
t_prod = pm.run(qc_prod)
t_uni = pm.run(qc_uni)
n2q = sum(t_joint.count_ops().get(g, 0) for g in ("cz", "ecr", "cx"))
print(f"transpiled: joint depth {t_joint.depth()} ({n2q} two-qubit), "
      f"product depth {t_prod.depth()}, uniform depth {t_uni.depth()}")
print("plan: 3 pubs x 4096 shots (estimate ~8-12 s QPU; PsH 2-pub precedent ~5 s)")
if DRY:
    print("DRY RUN — nothing submitted. Set HD_QPU_DRYRUN=0 after the per-job go.")
else:
    sampler = SamplerV2(mode=backend)
    job = sampler.run([t_joint, t_prod, t_uni], shots=4096)
    print("SUBMITTED job id:", job.job_id())
    json.dump({"job_id": job.job_id(), "backend": backend.name,
               "ne": ne, "npb": npb, "NQ": NQ,
               "pubs": ["ECG joint", "ECG product-marginals", "uniform control"]},
              open(HD_DATA + "/hd_qpu_job.json", "w"))
    print("job record saved: hd_qpu_job.json; status:", job.status())
