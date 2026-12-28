#!/usr/bin/env python
"""PsH-2: an ACTUAL SQD run (Aer first), architecture mirroring SQD_Alain
(github.com/AlainChance/SQD_Alain): step_1 build sampler circuits, step_2 sample on AerSimulator,
step_3 configuration-recovery + subspace diagonalization loop. The fermionic-Hamiltonian layer is
swapped for the PsH multicomponent product-space solver (phase_psh1c box: 20 x 20 x 22 = 8800).
Last part: the ECG top-256 set augmented by the sampled configurations (saved for phase_psh_topD_matched.py).

Encoding: binary registers |i>|j>|k> (5+5+5 = 15 qubits), config = (alpha-e orb, beta-e orb, e+ orb).
Sampler A (ECG-informed): per-register StatePreparation of the ECG marginal distributions —
an honest product-form proposer (the joint correlations are NOT loaded).
Sampler B (uniform): uniform over valid codes. Recovery: reload marginals from the current
subspace ground vector's occupancies (multicomponent configuration recovery), elitist config union.
"""
import io
import numpy as np
from scipy.linalg import eigh
from qiskit import QuantumCircuit
from qiskit.circuit.library import StatePreparation
from qiskit_aer import AerSimulator

# ---------- rebuild H (fast path: exec 1c source up to diagonalization) ----------
src = io.open("phase_psh1c.py").read()
src = src.split('print("diagonalizing...', 1)[0]
exec(src)          # gives H (8800x8800), ne, npb, dim, TRUE
d = np.load("data/phase_psh1c_results.npz")
p_cfg = d["p_cfg"]; fci = d["fci"]; E_FCI = float(d["wH0"])
P3 = np.abs(p_cfg.reshape(ne, ne, npb))**2
P3 = P3/P3.sum()
print(f"box: {ne}x{ne}x{npb} = {dim}; in-basis FCI = {E_FCI:.6f}; truth {TRUE}")

NQ = 5
sim = AerSimulator()

def register_prep(probs, nq=NQ):
    amp = np.zeros(2**nq); amp[:len(probs)] = np.sqrt(np.maximum(probs, 0.0))
    amp /= np.linalg.norm(amp)
    return StatePreparation(amp)

def build_sampler(m1, m2, m3):
    """step_1: product-form proposer from per-register marginals."""
    qc = QuantumCircuit(3*NQ)
    qc.append(register_prep(m1), range(0, NQ))
    qc.append(register_prep(m2), range(NQ, 2*NQ))
    qc.append(register_prep(m3), range(2*NQ, 3*NQ))
    qc.measure_all()
    return qc

def sample_configs(qc, shots, seed):
    """step_2: sample on Aer, decode to (i,j,k), drop invalid codes."""
    tqc = qc.decompose(reps=3)
    res = sim.run(tqc, shots=shots, seed_simulator=seed).result()
    counts = res.get_counts()
    out = {}
    for bits, ct in counts.items():
        b = bits.replace(" ", "")
        k = int(b[:NQ], 2); j = int(b[NQ:2*NQ], 2); i = int(b[2*NQ:], 2)
        if i < ne and j < ne and k < npb:
            out[(i, j, k)] = out.get((i, j, k), 0) + ct
    return out

def solve_subspace(cfgs):
    idx = np.array([(i*ne + j)*npb + k for (i, j, k) in cfgs])
    Hs = H[np.ix_(idx, idx)]
    w_, u_ = eigh(Hs)
    return float(w_[0]), u_[:, 0], idx

def occupancy_marginals(vec, cfgs):
    m1 = np.zeros(ne); m2 = np.zeros(ne); m3 = np.zeros(npb)
    for a_, (i, j, k) in zip(vec**2, cfgs):
        m1[i] += a_; m2[j] += a_; m3[k] += a_
    return m1/m1.sum(), m2/m2.sum(), m3/m3.sum()

def sqd_run(label, m1, m2, m3, shots, iters=4, seed0=7):
    """step_3: sample -> diagonalize -> recover marginals -> resample (elitist union)."""
    cfg_set = {}
    hist = []
    for it in range(iters):
        qc = build_sampler(m1, m2, m3)
        got = sample_configs(qc, shots, seed0 + it)
        for c_, ct in got.items():
            cfg_set[c_] = cfg_set.get(c_, 0) + ct
        cfgs = list(cfg_set.keys())
        e, vec, idx = solve_subspace(cfgs)
        hist.append((it, len(cfgs), e))
        m1, m2, m3 = occupancy_marginals(vec, cfgs)   # configuration recovery
        print(f"  {label} iter {it}: shots {shots}, distinct configs {len(cfgs):5d}, "
              f"E = {e:.6f} (dE {1000*(e-E_FCI):7.2f} mHa)")
    return hist

print("\n=== SQD on Aer: ECG-informed vs uniform proposer (multicomponent PsH) ===")
me1 = P3.sum(axis=(1, 2)); me2 = P3.sum(axis=(0, 2)); me3 = P3.sum(axis=(0, 1))
uni_e = np.ones(ne)/ne; uni_p = np.ones(npb)/npb
for shots in (512, 2048):
    print(f"--- shot budget per iteration: {shots} ---")
    print("ECG-informed proposer:")
    h_ecg = sqd_run("ecg", me1.copy(), me2.copy(), me3.copy(), shots)
    print("uniform proposer:")
    h_uni = sqd_run("uni", uni_e.copy(), uni_e.copy(), uni_p.copy(), shots)

# ---------- pair-correlated proposer: joint (i,j) on 10 qubits — the LUCJ-coupler analog ----------
def build_pair_sampler(Pij, m3):
    amp = np.zeros(2**(2*NQ))
    for i in range(ne):
        for j in range(ne):
            amp[i + (2**NQ)*j] = np.sqrt(max(Pij[i, j], 0.0))
    amp /= np.linalg.norm(amp)
    qc = QuantumCircuit(3*NQ)
    qc.append(StatePreparation(amp), range(0, 2*NQ))
    qc.append(register_prep(m3), range(2*NQ, 3*NQ))
    qc.measure_all()
    return qc

def sqd_run_pair(shots, iters=4, seed0=17):
    Pij = P3.sum(axis=2); Pij /= Pij.sum()
    m3 = P3.sum(axis=(0, 1))
    cfg_set = {}
    for it in range(iters):
        qc = build_pair_sampler(Pij, m3)
        got = sample_configs(qc, shots, seed0 + it)
        for c_, ct in got.items():
            cfg_set[c_] = cfg_set.get(c_, 0) + ct
        cfgs = list(cfg_set.keys())
        e, vec, idx = solve_subspace(cfgs)
        print(f"  pair iter {it}: shots {shots}, distinct configs {len(cfgs):5d}, "
              f"E = {e:.6f} (dE {1000*(e-E_FCI):7.2f} mHa)")
        Pij = np.zeros((ne, ne)); m3 = np.zeros(npb)
        for a_, (i, j, k) in zip(vec**2, cfgs):
            Pij[i, j] += a_; m3[k] += a_
        Pij /= Pij.sum(); m3 /= m3.sum()
    return cfgs

for shots in (512, 2048):
    print(f"--- pair-correlated proposer, shots {shots} ---")
    pair_cfgs = sqd_run_pair(shots)

print(f"\nreference: in-basis FCI {E_FCI:.6f}; ECG variational bound (E_proj) {float(d['E_proj']):.6f}")
rank = np.argsort(-np.abs(p_cfg))
def dE_top(sel):
    sel = np.array(sorted(sel)); return 1000*(float(eigh(H[np.ix_(sel, sel)])[0][0]) - E_FCI)
print("ECG-ranked E(D) ceiling: " + " | ".join(f"D={D} {dE_top(rank[:D]):.2f}" for D in (128, 256, 512)) + " mHa")

# reference augmentation: ECG top-256 together with every configuration of the pair-correlated run (2,048 shots x 4)
aug = set(rank[:256].tolist()) | {(i*ne + j)*npb + k for (i, j, k) in pair_cfgs}
import json
rec = {"N_aer_distinct": len(pair_cfgs), "N_aug_aer": len(aug), "aer_aug_mHa": dE_top(aug), "top256_mHa": dE_top(rank[:256])}
print(f"ECG top-256 alone {rec['top256_mHa']:.2f} mHa; with the {len(pair_cfgs)} sampled configurations "
      f"({len(aug)} in all) {rec['aer_aug_mHa']:.2f} mHa")
json.dump(rec, open("data/phase_psh2_aer_augmented.json", "w"), indent=1)
print("saved phase_psh2_aer_augmented.json")
