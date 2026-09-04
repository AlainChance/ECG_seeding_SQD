#!/usr/bin/env python
"""D3+ Phase E: the cut-test PROPERTY sweep on Lang's 400-function basis (the 2026-08-21
queued measurement: E was 16-digit stable under near-null cuts while the coefficient vector
moved 14 % — do the JACS Table-1 distances move too?).
State: GSEP of the engine-dumped H.txt/S.txt (complex, S_ii = 1). ECG functions: 5-body CGL0
f = exp[-x'(LL'+iB)x], 4 internal coords (x_k = r_{k+1}-r_1; particles d,d,d,e,e), row =
vech(L)[10] | vech(B)[10]. Symmetrizer (1+P12)(1+P13+P23)(1+P45): 12 terms, all +1 (bosonic
deuterons, electron singlet). GATE: python S_sym == dumped S elementwise (validates the T
matrices, the layout, and the complex branch in one shot).
<r_pair> per Gaussian pair: Z * (2/sqrt(pi)) * sqrt(d'M^-1 d), M = Am^* + T'An T (principal
branch). Physical values = orbit means (DD: 3 pairs, De: 6, ee: 1).
Lang Table 1 (analytic): <r_DD> 1.703, <r_De> 1.605, <r_ee> 2.021; E = -1.328299029478509."""
import numpy as np
from scipy.linalg import eigh

import os
REF = os.environ.get("D3_LANG_REF", "lang_ref")  # see README.md: reference data not redistributed
E_LIT = -1.328299029478509

def read_cmat(path):
    rows = []
    for line in open(path):
        if not line.strip(): continue
        ent = [complex(t.replace(" ", "").replace("im", "j")) for t in line.rstrip("\n").split("\t") if t.strip()]
        rows.append(ent)
    M = np.array(rows)
    assert M.shape == (400, 400), M.shape
    return M

H = read_cmat(REF + "/H.txt"); S = read_cmat(REF + "/S.txt")
H = (H + H.conj().T)/2; S = (S + S.conj().T)/2
K = 400
w0, U0 = eigh(H, S)
c0 = U0[:, 0]
E0 = float(w0[0])
print(f"full-basis GSEP: E = {E0:.15f}  (published {E_LIT}; dev {E0-E_LIT:.2e})")
assert abs(E0 - E_LIT) < 1e-9

rows = np.loadtxt(REF + "/NonlinParam.txt")
assert rows.shape == (400, 21)
As = []
for r in rows:
    p = r[1:]
    L = np.zeros((4, 4)); B = np.zeros((4, 4)); q = 0
    for a in range(4):
        for b in range(a, 4):
            L[b, a] = p[q]
            B[b, a] = p[10 + q]; B[a, b] = p[10 + q]
            q += 1
    As.append(L @ L.T + 1j*B)
As = np.stack(As)

# ---- the 12-term group on internal coordinates ----
I4 = np.eye(4)
def perm_T(swap):
    """coordinate map x' = T x for a particle transposition; particles 1..5,
    coords x_k = r_{k+1} - r_1 (0-based coord index = particle - 2)."""
    a, b = swap
    if a == 1:                       # reference swap with particle b: x'_k = x_k - x_{b-2},
        j = b - 2                    # except x'_{b-2} = -x_{b-2}
        T = np.eye(4)
        T[:, j] -= 1.0
        T[j, j] = -1.0
        return T
    T = I4.copy()                    # both particles non-reference: swap the two coords
    T[[a - 2, b - 2]] = T[[b - 2, a - 2]]
    return T

# S3 on deuterons {1,2,3} x S2 on electrons {4,5}
T12 = perm_T((1, 2)); T13 = perm_T((1, 3)); T23 = perm_T((2, 3)); T45 = perm_T((4, 5))
S3 = [I4, T12, T13, T23, T12 @ T13, T13 @ T12]
group = [g for g in S3] + [g @ T45 for g in S3]
assert len({tuple(np.round(g, 9).ravel()) for g in group}) == 12

# channels: particle-pair distance vectors in coords
def dvec(i, j):
    d = np.zeros(4)
    if i == 1: d[j - 2] = 1.0
    else: d[i - 2] = -1.0; d[j - 2] = 1.0
    return d
ORBITS = {"DD": [(1, 2), (1, 3), (2, 3)],
          "De": [(1, 4), (1, 5), (2, 4), (2, 5), (3, 4), (3, 5)],
          "ee": [(4, 5)]}

sself = np.zeros(K)
for m in range(K):
    for T in group:
        M = As[m].conj() + T.T @ As[m] @ T
        sself[m] += np.real(np.pi**6*np.exp(-1.5*np.log(np.linalg.det(M))))

Ssym = np.zeros((K, K), complex)
Rch = {k: np.zeros((K, K), complex) for k in ORBITS}
dlists = {k: [dvec(*pr) for pr in prs] for k, prs in ORBITS.items()}
for m in range(K):
    Amc = As[m].conj()
    for T in group:
        TA = np.einsum("ab,nbc,cd->nad", T.T, As, T)
        M = Amc[None, :, :] + TA
        det = np.linalg.det(M)
        Z = np.pi**6*np.exp(-1.5*np.log(det))
        Minv = np.linalg.inv(M)
        Ssym[m, :] += Z
        for k, ds in dlists.items():
            acc = 0.0
            for d in ds:
                q = np.einsum("a,nab,b->n", d, Minv, d)
                acc = acc + np.sqrt(q)
            Rch[k][m, :] += Z*(2/np.sqrt(np.pi))*acc/len(ds)
nn = np.sqrt(np.outer(sself, sself))
Ssym /= nn
for k in Rch: Rch[k] /= nn

mask = np.abs(Ssym) > 1e-10
ratio = S[mask]/Ssym[mask]
g0 = np.median(ratio.real)
dev = float(np.max(np.abs(ratio/g0 - 1.0)))
print(f"GATE S: global factor {g0:.6f}  max relative deviation {dev:.3e}")
assert dev < 1e-8, "S gate FAILED"

def props(c):
    nrm = np.real(c.conj() @ S @ c)
    return {k: float(np.real(c.conj() @ Rch[k] @ c)/nrm) for k in ORBITS}

p0 = props(c0)
print(f"full basis: r_DD {p0['DD']:.4f}  r_De {p0['De']:.4f}  r_ee {p0['ee']:.4f}"
      f"   (Lang Table 1: 1.703 / 1.605 / 2.021)")

# ---- the cut sweep ----
wS, US = eigh(S)
print(f"\nlambda_min(S) = {wS[0]:.4e}   kappa = {wS[-1]/wS[0]:.3e}")
print(f"{'cut':>7} | {'kept':>4} | {'dE (Ha)':>10} | {'|<c|c0>|':>8} | {'r_DD':>7} | {'r_De':>7} | {'r_ee':>7}")
for cut in (1e-6, 3e-6, 1e-5, 1e-4, 1e-3):
    keep = wS > cut
    X = US[:, keep]/np.sqrt(wS[keep])
    Ht = X.conj().T @ H @ X
    Ht = (Ht + Ht.conj().T)/2
    wt, ut = eigh(Ht)
    cc = X @ ut[:, 0]
    ov = abs(complex(cc.conj() @ S @ c0))/np.sqrt(np.real(cc.conj() @ S @ cc))
    pp = props(cc)
    print(f"{cut:>7.0e} | {int(keep.sum()):>4} | {wt[0]-E0:>10.3e} | {ov:>8.4f} |"
          f" {pp['DD']:>7.4f} | {pp['De']:>7.4f} | {pp['ee']:>7.4f}")
