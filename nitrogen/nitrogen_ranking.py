"""nitrogen_ranking.py [output npz] - the data of manuscript section 3.7: a pool of 2,000 determinants (the 1,500
largest FCI amplitudes and 500 random controls among the other symmetry-allowed determinants), with the exact
amplitudes and those of the four ECG states.

Input:   data/nitrogen_projection_K32.npz, _K40, _K48, _K56, written by nitrogen_projection.py
Output:  data/nitrogen_ranking_recomputed.npz unless another name is given; the shipped data/nitrogen_ranking.npz,
         which nitrogen.ipynb reads, is compared with it and is not overwritten.
"""
import os
import sys

import numpy as np
from scipy.stats import spearmanr

KS = (32, 40, 48, 56)
SHIPPED = "data/nitrogen_ranking.npz"
out = sys.argv[1] if len(sys.argv) > 1 else "data/nitrogen_ranking_recomputed.npz"
P = {k: np.load(f"data/nitrogen_projection_K{k}.npz") for k in KS}

ci, allowed = P[KS[0]]["ci"], P[KS[0]]["allowed"]
for k in KS:                                    # the same orbitals and the same exact state in every file
    assert np.abs(np.abs(P[k]["mo"])-np.abs(P[KS[0]]["mo"])).max() < 1e-6
    assert np.abs(np.abs(P[k]["ci"])-np.abs(ci)).max() < 1e-6

a = np.round(np.abs(ci).ravel(), 7)             # rounded: equal amplitudes are ordered by index
top = np.lexsort((np.arange(a.size), -a))[:1500]
rest = np.setdiff1d(np.flatnonzero(allowed.ravel()), top)
sel = np.sort(np.r_[top, np.random.default_rng(20260901).choice(rest, 500, replace=False)])


def pick(k, name):
    return np.abs(P[k][name]).ravel()[sel]


o = dict(sel=sel, orc=np.abs(ci).ravel()[sel], mo=P[KS[0]]["mo"], K=np.array(KS), E_fci=P[KS[0]]["E_fci"])
for n in ("E_ecg", "norm2", "E_proj"):
    o[n] = np.array([float(P[k][n]) for k in KS])
o["overlap2"] = np.array([np.sum(P[k]["amp"]*P[k]["ci"])**2/float(P[k]["norm2"]) for k in KS])
for k in KS:
    o[f"amp_K{k}"], o[f"amp_K{k}_a"], o[f"amp_K{k}_b"] = (pick(k, n) for n in ("amp", "amp_a", "amp_b"))
o["rho"] = np.array([spearmanr(pick(k, "amp"), o["orc"]).statistic for k in KS])
o["rho_split"] = np.array([spearmanr(pick(k, "amp_a"), pick(k, "amp_b")).statistic for k in KS])

print("  K   E (Ha)         weight in box   E projected (Ha)   FCI weight   rho     rho, half against half")
for i, k in enumerate(KS):
    print(f"{k:4d}  {o['E_ecg'][i]:.9f}  {o['norm2'][i]:.4f}          {o['E_proj'][i]:.4f}           "
          f"{o['overlap2'][i]:.4f}       {o['rho'][i]:.3f}   {o['rho_split'][i]:.3f}")

if os.path.exists(SHIPPED):
    s = np.load(SHIPPED)
    print(f"against the shipped data: same pool {np.array_equal(s['sel'], sel)}; largest deviation of "
          f"the exact amplitudes {np.abs(s['orc']-o['orc']).max():.1e}")
    for i, k in enumerate(KS):
        d = np.abs(s[f"amp_K{k}"]-o[f"amp_K{k}"])
        e = P[k]["err"].ravel()[sel]
        print(f"  K = {k}: largest deviation of the amplitudes {d.max():.1e} (their largest Monte Carlo error "
              f"{e.max():.1e}); rho {s['rho'][i]:.4f} shipped, {o['rho'][i]:.4f} here")
if os.path.abspath(out) == os.path.abspath(SHIPPED):
    sys.exit("the shipped file is not overwritten: give another name")
np.savez_compressed(out, **o)
print("wrote", out)
