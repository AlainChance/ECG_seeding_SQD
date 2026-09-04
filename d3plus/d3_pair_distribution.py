#!/usr/bin/env python
"""D3+ deuteron–deuteron pair-distance distribution P(r_DD) — the structure observable as a
DISTRIBUTION, not a moment (the language of the 'quantum definition of molecular structure').

Builds on d3_cut_props.py (exec up to the cut sweep: Lang's 400-function basis, the 12-term
symmetrizer, the S gate). For each Gaussian pair (m, n), group element T and D–D pair vector d, the
electron and remaining coordinates integrate out analytically and the distance r = |d'x| is
distributed as a 3D Gaussian of width parameter q = d'M^-1 d (the same q whose square root gives
<r> in d3_cut_props.py):  P_mn(r) = sum_{T,d} Z (pi q)^{-3/2} 4 pi r^2 exp(-r^2/q) / |orbit|.
P(r) = Re sum_mn c_m^* c_n P_mn(r) / (c^+ S c), normalized numerically.
Curves: the full basis (400) and the canonical-orthogonalization cuts of the paper (394, 328).
Gates: each curve integrates to 1 and reproduces its <r_DD> from d3_cut_props.py to 1e-4.
Needs the Lang reference data (D3_LANG_REF, see README.md). Run from the d3plus/ folder."""
import io
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

src = io.open("d3_cut_props.py").read().split("# ---- the cut sweep ----", 1)[0]
exec(src)                    # As, group, dlists, sself, Ssym, Rch, S, H, c0, E0, props, K, ...

r = np.linspace(0.0, 6.0, 601)
r2 = r**2
dDD = dlists["DD"]

def pair_distribution(c):
    """4*pi*r^2 rho(r_DD), orbit-averaged over the three D–D pairs, for coefficient vector c."""
    acc = np.zeros(len(r), dtype=complex)
    for m in range(K):
        Amc = As[m].conj()
        W = np.zeros((K, len(r)), dtype=complex)          # W[n, r]
        for T in group:
            TA = np.einsum("ab,nbc,cd->nad", T.T, As, T)
            M = Amc[None, :, :] + TA
            det = np.linalg.det(M)
            Z = np.pi**6*np.exp(-1.5*np.log(det))
            Minv = np.linalg.inv(M)
            for d in dDD:
                q = np.einsum("a,nab,b->n", d, Minv, d)            # complex width parameter
                W += (Z*(np.pi*q)**(-1.5))[:, None] * np.exp(-r2[None, :]/q[:, None])
        acc += c[m].conj() * ((c/np.sqrt(sself[m]*sself)) @ W)
    P = 4*np.pi*r2*acc.real/len(dDD)
    return P/np.trapz(P, r)

# the full basis and the two cuts reported in the paper's Table (keep lambda > cut)
wS, US = eigh(S)
states = {"full basis (400)": c0}
for cut in (1e-5, 1e-3):
    keep = wS > cut
    X = US[:, keep]/np.sqrt(wS[keep])
    Ht = X.conj().T @ H @ X; Ht = (Ht + Ht.conj().T)/2
    wt, ut = eigh(Ht)
    states[f"cut {cut:.0e} ({int(keep.sum())} kept)"] = X @ ut[:, 0]

curves = {}
print("D–D pair-distance distribution: normalization and <r_DD> gates")
for name, c in states.items():
    P = pair_distribution(c)
    rmean = float(np.trapz(P*r, r)); rref = props(c)["DD"]
    print(f"  {name:22s} integral {np.trapz(P, r):.6f}   <r_DD> {rmean:.5f}  (closed form {rref:.5f})")
    assert abs(rmean - rref) < 1e-4, (name, rmean, rref)
    curves[name] = P
print("GATES PASS")
peaks = {k: float(r[np.argmax(v)]) for k, v in curves.items()}
print("peak of P(r_DD):", {k: round(v, 3) for k, v in peaks.items()})

fig, ax = plt.subplots(figsize=(6.2, 4.0))
styles = ["k-", "--", ":"]
for (name, P), st in zip(curves.items(), styles):
    ax.plot(r, P, st, lw=1.8, label=name)
ax.set_xlim(0.5, 3.0); ax.set_ylim(bottom=0)
ax.set_xlabel(r"$r_{DD}$  (bohr)"); ax.set_ylabel(r"$P(r_{DD})$")
ax.legend(frameon=False)
fig.tight_layout()
FIG = "data/d3_rDD_distribution.png"
import os; os.makedirs("data", exist_ok=True)
fig.savefig(FIG, dpi=300, bbox_inches="tight")   # manuscript-ready
np.savez("data/d3_pair_distribution_results.npz", r=r, names=np.array(list(curves)),
         P=np.array(list(curves.values())), peaks=np.array(list(peaks.values())))
print(f"figure saved: {FIG}; curves saved: data/d3_pair_distribution_results.npz")
