#!/usr/bin/env python
"""PsH hardware submission (consumes QPU time of the account that runs it): ONE Sampler job, 2 pubs
(pair-correlated ECG proposer + uniform control), 15 qubits, 4096 shots each.
Prints remaining-quota info BEFORE submitting; saves job id for polling."""
import io
import json
import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import StatePreparation
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2

# rebuild box quantities (marginals only — no H needed for submission)
src = io.open("phase_psh2_sqd_aer.py").read()
src = src.split('print("\\n=== SQD on Aer', 1)[0]
src = src.replace("from qiskit_aer import AerSimulator", "AerSimulator = None") \
         .replace("sim = AerSimulator()", "sim = None")
exec(src)

service = QiskitRuntimeService()
try:
    print("usage:", json.dumps(service.usage(), indent=1, default=str)[:600])
except Exception as ex:
    print("usage query unavailable:", ex)
backend = service.least_busy(operational=True, simulator=False, min_num_qubits=15)
print("backend:", backend.name)

Pij = P3.sum(axis=2); Pij /= Pij.sum()
m3 = P3.sum(axis=(0, 1))
def build_pair_sampler(Pij_, m3_):
    amp = np.zeros(2**(2*NQ))
    for i in range(ne):
        for j in range(ne):
            amp[i + (2**NQ)*j] = np.sqrt(max(Pij_[i, j], 0.0))
    amp /= np.linalg.norm(amp)
    qc = QuantumCircuit(3*NQ)
    qc.append(StatePreparation(amp), range(0, 2*NQ))
    qc.append(register_prep(m3_), range(2*NQ, 3*NQ))
    qc.measure_all()
    return qc
qc_pair = build_pair_sampler(Pij, m3)
qc_uni = QuantumCircuit(3*NQ)
qc_uni.append(register_prep(np.ones(ne)/ne), range(0, NQ))
qc_uni.append(register_prep(np.ones(ne)/ne), range(NQ, 2*NQ))
qc_uni.append(register_prep(np.ones(npb)/npb), range(2*NQ, 3*NQ))
qc_uni.measure_all()

pm = generate_preset_pass_manager(backend=backend, optimization_level=3)
t_pair = pm.run(qc_pair)
t_uni = pm.run(qc_uni)
print(f"transpiled depths: pair {t_pair.depth()} (2q {t_pair.count_ops().get('cz', 0) + t_pair.count_ops().get('ecr', 0)}), "
      f"uniform {t_uni.depth()}")

sampler = SamplerV2(mode=backend)
job = sampler.run([t_pair, t_uni], shots=4096)
print("SUBMITTED job id:", job.job_id())
with open("data/psh2_qpu_job.json", "w") as f:
    json.dump({"job_id": job.job_id(), "backend": backend.name,
               "ne": int(ne), "npb": int(npb), "NQ": int(NQ)}, f)
print("job record saved: psh2_qpu_job.json; status:", job.status())
