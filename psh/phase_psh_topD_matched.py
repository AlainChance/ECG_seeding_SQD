#!/usr/bin/env python
"""Size-matched control for reference augmentation (manuscript §3.1.4).

'ECG top-256 ∪ sampled' is a larger subspace than 'ECG top-256 alone'. The fair question is
whether the DETERMINISTIC ECG ranking, given the same number of configurations as the augmented
set, does as well — if it does, the sample added nothing beyond size. This script answers it from
saved data only (no QPU, no account):
  * rebuilds the largest PsH box and the exact ECG projection (phase_psh1c.py, exec up to the FCI
    vector — the single source of truth for the box);
  * rebuilds the augmented set from the archived hardware sample (phase_psh2_qpu_results.npz)
    and derives its energy;
  * evaluates the deterministic ECG-ranked and oracle-ranked top-N energies at N = |augmented set|,
    and at the size of the Aer-augmented set (data/phase_psh2_aer_augmented.json, written by
    phase_psh2_sqd_aer.py);
  * saves data/phase_psh_topD_matched.json.
Run from the psh/ folder."""
import io
import json
import numpy as np
from scipy.linalg import eigh

src = io.open("phase_psh1c.py").read()
src = src.split('print("diagonalizing...', 1)[0]   # stop BEFORE the 8,800x8,800 FCI (minutes);
exec(src)                     # H, ne, npb, dim, ...   the FCI vector is in the npz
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
print(f"ECG top-256 alone                : {dE(E_256):6.2f} mHa")
print(f"hardware-sampled alone ({len(samp)} cfgs): {dE(E_hw_alone):6.2f} mHa")
print(f"top-256 ∪ hardware-sampled ({N_aug}): {dE(E_aug):6.2f} mHa")

# --- size-matched deterministic controls ------------------------------------------------------
aer = json.load(open("data/phase_psh2_aer_augmented.json"))   # 'top-256 ∪ sampled' set of phase_psh2_sqd_aer.py (2,048 shots x 4)
AER_N = aer["N_aug_aer"]; AER_AUG_MHA = aer["aer_aug_mHa"]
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
curve = {int(N): dE(E_sub(rank_ecg[:N])) for N in sorted({256, AER_N, 512, 1024, N_aug, 2048})}
print("\nECG-ranked E(D) − E_FCI (mHa):", {k: round(v, 2) for k, v in curve.items()})

out = {"E_FCI": E_FCI, "N_hw_distinct": len(samp), "N_aug_hw": N_aug, "hw_aug_mHa": dE(E_aug),
       "top256_mHa": dE(E_256), "hw_alone_mHa": dE(E_hw_alone), "matched": rows, "ecg_curve_mHa": curve}
json.dump(out, open("data/phase_psh_topD_matched.json", "w"), indent=1)
verdict = ("the hardware sample adds nothing beyond subspace size" if rows[2]["ecg_topN_mHa"] <= rows[2]["augmented_mHa"]
           else "the hardware sample beats the size-matched deterministic seed")
print(f"\nVERDICT at N = {N_aug}: {verdict} "
      f"(deterministic ECG top-{N_aug} {rows[2]['ecg_topN_mHa']:.2f} vs augmented {rows[2]['augmented_mHa']:.2f} mHa)")
print("saved data/phase_psh_topD_matched.json")
