#!/usr/bin/env python
"""Size-matched control for reference augmentation (manuscript §3.1.4).

The hardware headline compares 'ECG top-256 ∪ hardware-sampled' (a larger subspace) with
'ECG top-256 alone'. The fair question is whether the DETERMINISTIC ECG ranking, given the same
number of configurations as the augmented set, does as well — if it does, the hardware sample
added nothing beyond size. This script answers it from banked data only (no QPU, no account):
  * rebuilds the largest PsH box and the exact ECG projection (phase_psh1c.py, exec up to the FCI
    vector — the single source of truth for the box);
  * rebuilds the augmented set from the archived hardware sample (phase_psh2_qpu_results.npz)
    and re-derives its energy (gate: 3.26 mHa, 1,272 configurations);
  * evaluates the deterministic ECG-ranked and oracle-ranked top-N energies at N = |augmented set|,
    and at N = 402 (the size of the Aer-augmented set of phase_psh2_sqd_aer.py);
  * saves data/phase_psh_topD_matched.json.
Run from the psh/ folder."""
import io
import json
import numpy as np
from scipy.linalg import eigh

src = io.open("phase_psh1c.py").read()
src = src.split('print("diagonalizing...', 1)[0]   # stop BEFORE the 8,800x8,800 FCI (minutes);
exec(src)                     # H, ne, npb, dim, ...   the FCI vector is banked in the npz
d1c = np.load("data/phase_psh1c_results.npz")
p_cfg = d1c["p_cfg"]; fci = d1c["fci"]; E_FCI = float(d1c["wH0"])

def E_sub(idx):
    idx = np.asarray(sorted(idx))
    return float(eigh(H[np.ix_(idx, idx)])[0][0])

def dE(e):
    return 1000.0 * (e - E_FCI)

rank_ecg = np.argsort(-np.abs(p_cfg))
rank_orc = np.argsort(-np.abs(fci))

# --- the archived hardware sample (pair-correlated circuit), as configuration indices -----------
hw = np.load("data/phase_psh2_qpu_results.npz")["pair"]
samp = {int((i * ne + j) * npb + k) for i, j, k, c in hw}
ref256 = set(rank_ecg[:256].tolist())
union = sorted(ref256 | samp)
N_aug = len(union)
E_aug = E_sub(union)
E_256 = E_sub(rank_ecg[:256])
E_hw_alone = E_sub(samp)
print(f"box dim {dim}; in-basis FCI {E_FCI:.6f}")
print(f"ECG top-256 alone                : {dE(E_256):6.2f} mHa   (manuscript: 4.47)")
print(f"hardware-sampled alone ({len(samp)} cfgs): {dE(E_hw_alone):6.2f} mHa   (manuscript: 70.7)")
print(f"top-256 ∪ hardware-sampled ({N_aug}): {dE(E_aug):6.2f} mHa   (manuscript: 3.26)")
assert N_aug == 1272, N_aug
assert abs(dE(E_aug) - 3.26) < 0.05 and abs(dE(E_256) - 4.47) < 0.05, "archived numbers not reproduced"

# --- size-matched deterministic controls ------------------------------------------------------
AER_N = 402          # size of the Aer 'top-256 ∪ sampled' set (phase_psh2_sqd_aer.py, 2,048 shots x 4)
AER_AUG_MHA = 4.4    # its energy above in-basis FCI (same run)
rows = []
print(f"\n{'N':>5} | {'ECG top-N':>10} | {'oracle top-N':>12} | comparison")
for N, label, comp in ((256, "top-256 reference", None),
                       (AER_N, "Aer augmented set", AER_AUG_MHA),
                       (N_aug, "hardware augmented set", dE(E_aug))):
    e_ecg = dE(E_sub(rank_ecg[:N])); e_orc = dE(E_sub(rank_orc[:N]))
    rows.append({"N": N, "label": label, "ecg_topN_mHa": e_ecg, "oracle_topN_mHa": e_orc,
                 "augmented_mHa": comp})
    tail = "" if comp is None else f"augmented: {comp:.2f} mHa -> deterministic {'WINS' if e_ecg < comp else 'LOSES'} by {abs(comp - e_ecg):.2f}"
    print(f"{N:>5} | {e_ecg:10.2f} | {e_orc:12.2f} | {label}; {tail}")

# the full deterministic curve around those sizes, for the record
curve = {int(N): dE(E_sub(rank_ecg[:N])) for N in (256, 402, 512, 1024, 1272, 2048)}
print("\nECG-ranked E(D) − E_FCI (mHa):", {k: round(v, 2) for k, v in curve.items()})

out = {"E_FCI": E_FCI, "N_hw_distinct": len(samp), "N_aug_hw": N_aug, "hw_aug_mHa": dE(E_aug),
       "top256_mHa": dE(E_256), "hw_alone_mHa": dE(E_hw_alone), "matched": rows, "ecg_curve_mHa": curve}
json.dump(out, open("data/phase_psh_topD_matched.json", "w"), indent=1)
verdict = ("the hardware sample adds nothing beyond subspace size" if rows[2]["ecg_topN_mHa"] <= rows[2]["augmented_mHa"]
           else "the hardware sample beats the size-matched deterministic seed")
print(f"\nVERDICT at N = {N_aug}: {verdict} "
      f"(deterministic ECG top-{N_aug} {rows[2]['ecg_topN_mHa']:.2f} vs augmented {rows[2]['augmented_mHa']:.2f} mHa)")
print("saved data/phase_psh_topD_matched.json")
