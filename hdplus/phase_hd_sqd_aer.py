#!/usr/bin/env python
"""HD+ SQD on the Aer simulator (architecture per SQD_Alain / phase_psh2_sqd_aer):
loads phase_hd_box_results.npz (H, |p_cfg|^2 -> P2, dims), builds two-register samplers
(electron x proton, NQ qubits each), runs the sample -> diagonalize -> recover loop for
three proposers: ECG product-marginals, uniform, ECG joint (i,j) — with only two registers
the 'pair-correlated' proposer IS the full ECG joint distribution.
Thread budget: AER_THREADS env (default 4) — 'a few threads' while ECG campaigns own the cores."""
import os
import numpy as np
from scipy.linalg import eigh
from qiskit import QuantumCircuit
from qiskit.circuit.library import StatePreparation
from qiskit_aer import AerSimulator

HD_DATA = "data"
d = np.load(HD_DATA + "/phase_hd_box_results.npz")
H = d["H"]; P2 = d["P2"]; E_FCI = float(d["E_FCI"])
ne, npb = int(d["ne"]), int(d["npb"])
dim = ne*npb
NQ = int(np.ceil(np.log2(max(ne, npb))))
THREADS = int(os.environ.get("AER_THREADS", "4"))
sim = AerSimulator(max_parallel_threads=THREADS)
print(f"box {ne} x {npb} = {dim}; registers 2 x {NQ} qubits; Aer threads {THREADS}; "
      f"E_FCI {E_FCI:.6f} (state: {d['state']})")

def register_prep(probs, nq=NQ):
    amp = np.zeros(2**nq); amp[:len(probs)] = np.sqrt(np.maximum(probs, 0.0))
    amp /= np.linalg.norm(amp)
    return StatePreparation(amp)

def build_sampler(m_e, m_p):
    qc = QuantumCircuit(2*NQ)
    qc.append(register_prep(m_e), range(0, NQ))
    qc.append(register_prep(m_p), range(NQ, 2*NQ))
    qc.measure_all()
    return qc

def build_joint_sampler(Pij):
    amp = np.zeros(2**(2*NQ))
    for i in range(ne):
        for j in range(npb):
            amp[i + (2**NQ)*j] = np.sqrt(max(Pij[i, j], 0.0))
    amp /= np.linalg.norm(amp)
    qc = QuantumCircuit(2*NQ)
    qc.append(StatePreparation(amp), range(0, 2*NQ))
    qc.measure_all()
    return qc

def sample_configs(qc, shots, seed):
    tqc = qc.decompose(reps=3)
    res = sim.run(tqc, shots=shots, seed_simulator=seed).result()
    out = {}
    for bits, ct in res.get_counts().items():
        b = bits.replace(" ", "")
        j = int(b[:NQ], 2); i = int(b[NQ:], 2)
        if i < ne and j < npb:
            out[(i, j)] = out.get((i, j), 0) + ct
    return out

def solve_subspace(cfgs):
    idx = np.array([i*npb + j for (i, j) in cfgs])
    w_, u_ = eigh(H[np.ix_(idx, idx)])
    return float(w_[0]), u_[:, 0], idx

def sqd_run(label, sampler_fn, shots, iters=4, seed0=7):
    cfg_set = {}
    for it in range(iters):
        got = sample_configs(sampler_fn(it), shots, seed0 + it)
        for c_, ct in got.items():
            cfg_set[c_] = cfg_set.get(c_, 0) + ct
        cfgs = list(cfg_set.keys())
        e, vec, idx = solve_subspace(cfgs)
        print(f"  {label} iter {it}: shots {shots}, distinct {len(cfgs):4d}, "
              f"E = {e:.6f} (dE {1000*(e-E_FCI):7.2f} mHa)")
        # configuration recovery: marginals/joint from the current subspace ground vector
        m_e = np.zeros(ne); m_p = np.zeros(npb); Pij = np.zeros((ne, npb))
        for a_, (i, j) in zip(vec**2, cfgs):
            m_e[i] += a_; m_p[j] += a_; Pij[i, j] += a_
        state.update(m_e=m_e/m_e.sum(), m_p=m_p/m_p.sum(), Pij=Pij/Pij.sum())
    return e

state = dict(m_e=P2.sum(axis=1), m_p=P2.sum(axis=0), Pij=P2.copy())
uni_e = np.ones(ne)/ne; uni_p = np.ones(npb)/npb
for shots in (512, 2048):
    print(f"--- shot budget per iteration: {shots} ---")
    state = dict(m_e=P2.sum(axis=1), m_p=P2.sum(axis=0), Pij=P2.copy())
    print("ECG product-marginals proposer:")
    sqd_run("ecg ", lambda it: build_sampler(state["m_e"], state["m_p"]), shots)
    state = dict(m_e=uni_e, m_p=uni_p, Pij=np.outer(uni_e, uni_p))
    print("uniform proposer:")
    sqd_run("uni ", lambda it: build_sampler(state["m_e"], state["m_p"]), shots)
    state = dict(m_e=P2.sum(axis=1), m_p=P2.sum(axis=0), Pij=P2.copy())
    print("ECG joint proposer (full 2-register correlation):")
    sqd_run("join", lambda it: build_joint_sampler(state["Pij"]), shots)

rank = np.argsort(-np.abs(d["p_cfg"]))
print("\nECG-ranked deterministic E(D) ceiling:")
for D in (8, 16, 32, 64, 128, 256):
    if D >= dim: break
    idx = rank[:D]
    w_, _ = eigh(H[np.ix_(idx, idx)])
    print(f"  D={D:4d}: dE {1000*(w_[0]-E_FCI):7.2f} mHa")
