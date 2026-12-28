#!/usr/bin/env python
"""PsH box: s + p radials and one cartesian d shell per species.
Even-parity block (s+d, they mix) and odd block (p) orthonormalized separately per species.
ECG projection generalized: per-axis Gaussian moments via a recursive Isserlis evaluator over
batched M^-1; covers s/p/d and every mixed combination, parity handled implicitly.
Gates: G-S (primitive rep vs pyscf S, d normalization adapted to pyscf's own diagonal);
G-norm (c'Sc = 1: the coefficients belong to functions of unit norm INCLUDING the exchange
1 + P12); E_FCI below the s+p box (-0.732285); G-parity on odd-p-count configs; W <= 1; Rayleigh.
"""
import json
import numpy as np
from scipy.linalg import eigh
from pyscf import gto

# ---------------- ECG state ----------------
st = json.load(open("data/psh_state_K200.json"))
K = st["K"]; cvec = np.array(st["c"])
As = []
for m in range(K):
    L = np.zeros((3, 3)); q = 0
    for a in range(3):
        for b in range(a, 3):
            L[b, a] = st["vechL"][m][q]; q += 1
    As.append(L @ L.T)
As = np.stack(As)
P12 = np.array([[0., 1., 0.], [1., 0., 0.], [0., 0., 1.]])
# each basis function (1 + P12) phi_m has unit norm: self-overlap with the exchange
sself = np.array([np.pi**4.5/np.linalg.det(2*A)**1.5 + np.pi**4.5/np.linalg.det(A + P12@A@P12)**1.5 for A in As])
Sg = np.zeros((K, K))
for m in range(K):
    for m2 in range(K):
        Sg[m, m2] = (np.pi**4.5/np.linalg.det(As[m]+As[m2])**1.5
                     + np.pi**4.5/np.linalg.det(As[m]+P12@As[m2]@P12)**1.5)/np.sqrt(sself[m]*sself[m2])
norm = float(cvec @ Sg @ cvec)
print(f"G-norm: c'Sc = {norm:.10f}")
assert abs(norm - 1.0) < 1e-8, "coefficient normalization gate FAILED"
print("G-norm PASS")
PSI2 = 2.0*norm                      # Psi = sum_m c_m (1 + P12) phi_m/sqrt(sself_m), (1 + P12)^2 = 2 (1 + P12)
TRUE = st["E"]

# ---------------- union basis ----------------
raw631 = gto.basis.load("631g", "H")
S_EXTRA = [8.0, 0.05, 0.016, 0.35, 0.08, 0.032, 0.0128, 0.00512]
P_EXPS = [1.0, 0.25, 0.08, 0.3, 0.15, 0.05, 0.035]        # union of both species' p sets
D_EXPS = [0.4, 0.08]
union = [sh for sh in raw631] + [[0, [a, 1.0]] for a in S_EXTRA] \
      + [[1, [a, 1.0]] for a in P_EXPS] + [[2, [a, 1.0]] for a in D_EXPS]
mol = gto.M(atom="H 0 0 0", spin=1, basis={"H": union}, cart=True, verbose=0)
S = mol.intor("int1e_ovlp"); T = mol.intor("int1e_kin"); Vn = mol.intor("int1e_nuc")
eri = mol.intor("int2e")
nao = mol.nao
print(f"union AOs: {nao}")

# AO maps + typed primitive reps.  cart d order in pyscf: xx,xy,xz,yy,yz,zz
DCOMPS = [("x", "x"), ("x", "y"), ("x", "z"), ("y", "y"), ("y", "z"), ("z", "z")]
AX = {"x": 0, "y": 1, "z": 2}
ao_loc = mol.ao_loc_nr()
s_ao, p_ao, d_ao = {}, {}, {}
prim_rep = {}                       # ao -> list of (powers_tuple, exponent, coeff); powers per axis
def norm_s(a): return (2*a/np.pi)**0.75
for b_ in range(mol.nbas):
    l = mol.bas_angular(b_); exps = mol.bas_exp(b_); a0 = ao_loc[b_]
    key = round(float(exps[0]), 8)
    if l == 0:
        s_ao[key] = a0
        craw = np.array([p_[1] for p_ in union[b_][1:]])
        prim_rep[a0] = [((0, 0, 0), float(a), float(cc*norm_s(a))) for a, cc in zip(exps, craw)]
    elif l == 1:
        p_ao[key] = [a0, a0+1, a0+2]
        for ax in range(3):
            pw = [0, 0, 0]; pw[ax] = 1
            prim_rep[a0+ax] = [(tuple(pw), float(exps[0]), 1.0)]
    else:
        d_ao[key] = [a0+i for i in range(6)]
        for ci, (c1, c2) in enumerate(DCOMPS):
            pw = [0, 0, 0]; pw[AX[c1]] += 1; pw[AX[c2]] += 1
            prim_rep[a0+ci] = [(tuple(pw), float(exps[0]), 1.0)]

# closed-form overlap of typed prims (same center): per-axis moment of x^(pu+pv)
def ax_mom(n_, p_):                 # int x^n e^{-p x^2} dx / int e^{-p x^2} dx
    if n_ % 2 == 1: return 0.0
    if n_ == 0: return 1.0
    if n_ == 2: return 0.5/p_
    if n_ == 4: return 0.75/p_**2
    raise ValueError
def prim_ov(t1, t2):
    (pw1, a, c1), (pw2, b, c2) = t1, t2
    p_ = a + b
    v = (np.pi/p_)**1.5
    for ax in range(3):
        v *= ax_mom(pw1[ax]+pw2[ax], p_)
    return c1*c2*v
def _selfov(pl): return sum(prim_ov(x, y) for x in pl for y in pl)
for ao in range(nao):
    sc = np.sqrt(S[ao, ao]/_selfov(prim_rep[ao]))
    prim_rep[ao] = [(pw, a, c*sc) for pw, a, c in prim_rep[ao]]
Smy = np.zeros((nao, nao))
for i in range(nao):
    for j in range(nao):
        Smy[i, j] = sum(prim_ov(x, y) for x in prim_rep[i] for y in prim_rep[j])
dS = float(np.max(np.abs(Smy - S)))
print(f"G-S: max|S_mine - S_pyscf| = {dS:.3e}")
assert dS < 1e-10
print("G-S PASS")

# ---------------- species orbitals: even (s+d) and odd (p) blocks ----------------
E_S = [round(float(sh[1][0]), 8) for sh in raw631] + [8.0, 0.05, 0.016]
P_S = [round(float(sh[1][0]), 8) for sh in raw631] + [0.35, 0.08, 0.032, 0.0128, 0.00512]
E_PP = [1.0, 0.25, 0.08]
P_PP = [0.3, 0.15, 0.05]
E_D = [0.4]
P_D = [0.08]

def block_orth_idx(idx):
    Ssub = S[np.ix_(idx, idx)]
    w_, u_ = eigh(Ssub); keep = w_ > 1e-9
    return u_[:, keep]/np.sqrt(w_[keep])

def species(s_keys, p_keys, d_keys):
    even_idx = [s_ao[k] for k in s_keys] + [ao for k in d_keys for ao in d_ao[k]]
    Xe_ = block_orth_idx(even_idx)
    cols, meta = [], []
    for o in range(Xe_.shape[1]):
        v = np.zeros(nao); v[even_idx] = Xe_[:, o]
        cols.append(v); meta.append("even")
    for ax in range(3):
        pax = [p_ao[k][ax] for k in p_keys]
        Xp_ = block_orth_idx(pax)
        for o in range(Xp_.shape[1]):
            v = np.zeros(nao); v[pax] = Xp_[:, o]
            cols.append(v); meta.append("p")
    return np.array(cols).T, meta

C_e, meta_e = species(E_S, E_PP, E_D)
C_p, meta_p = species(P_S, P_PP, P_D)
ne = C_e.shape[1]; npb = C_p.shape[1]
dim = ne*ne*npb
print(f"orbitals: e {ne}, e+ {npb}; dim = {dim}")

hE = C_e.T @ (T + Vn) @ C_e
hP = C_p.T @ (T - Vn) @ C_p
Gee = np.einsum("pi,qj,rk,tl,pqrt->ijkl", C_e, C_e, C_e, C_e, eri, optimize=True)
Gep = np.einsum("pi,qj,rk,tl,pqrt->ijkl", C_e, C_e, C_p, C_p, eri, optimize=True)
Ie = np.eye(ne); Ip = np.eye(npb)
H6 = np.zeros((ne, ne, npb, ne, ne, npb))
H6 += hE[:, None, None, :, None, None]*Ie[None, :, None, None, :, None]*Ip[None, None, :, None, None, :]
H6 += Ie[:, None, None, :, None, None]*hE[None, :, None, None, :, None]*Ip[None, None, :, None, None, :]
H6 += Ie[:, None, None, :, None, None]*Ie[None, :, None, None, :, None]*hP[None, None, :, None, None, :]
Gee_t = Gee.transpose(0, 2, 1, 3)
H6 += Gee_t[:, :, None, :, :, None]*Ip[None, None, :, None, None, :]
Gep_t = Gep.transpose(0, 2, 1, 3)
H6 -= Gep_t[:, None, :, :, None, :]*Ie[None, :, None, None, :, None]
H6 -= Ie[:, None, None, :, None, None]*Gep_t[None, :, :, None, :, :]
H = H6.reshape(dim, dim); del H6
print("diagonalizing...", flush=True)
wH, UH = eigh(H)
print(f"in-basis FCI (s+p+d): E = {wH[0]:.6f}  (dE vs truth {1000*(wH[0]-TRUE):7.1f} mHa)")
assert wH[0] < -0.732285, "E must lie below the s+p box"

# ---------------- projection: typed prim coefficient matrices per species ----------------
TYPES = [(0,0,0), (1,0,0), (0,1,0), (0,0,1),
         (2,0,0), (1,1,0), (1,0,1), (0,2,0), (0,1,1), (0,0,2)]
def typed_B(C):
    exps = {t_: [] for t_ in TYPES}; rows = {t_: [] for t_ in TYPES}
    for ao in range(nao):
        col = C[ao, :]
        if not np.any(np.abs(col) > 1e-14): continue
        for pw, a, c in prim_rep[ao]:
            exps[pw].append(a); rows[pw].append(c*col)
    out = {}
    for t_ in TYPES:
        if exps[t_]:
            out[t_] = (np.array(exps[t_]), np.array(rows[t_]))
    return out
B_e = typed_B(C_e)
B_p = typed_B(C_p)

def isserlis(Minv, idx):
    """<prod x_i> / (Gaussian axis normalization); Minv batched [..,3,3]; idx = particle list."""
    if len(idx) == 0: return 1.0
    if len(idx) % 2 == 1: return None
    if len(idx) == 2: return Minv[..., idx[0], idx[1]]/2.0
    tot = 0.0
    for j in range(1, len(idx)):
        rest = idx[1:j] + idx[j+1:]
        sub = isserlis(Minv, rest)
        if sub is None: continue
        tot = tot + Minv[..., idx[0], idx[j]]/2.0*sub
    return tot

t = np.zeros((ne, ne, npb))
type_list_e = list(B_e.keys()); type_list_p = list(B_p.keys())
for m in range(K):
    gnorm = np.sqrt(sself[m])
    for Amat in (As[m], P12 @ As[m] @ P12):
        f = cvec[m]/gnorm
        cacheMB = {}
        for T1 in type_list_e:
            e1, R1 = B_e[T1]
            for T2 in type_list_e:
                e2, R2 = B_e[T2]
                for T3 in type_list_p:
                    # parity per axis
                    ok = all((T1[ax]+T2[ax]+T3[ax]) % 2 == 0 for ax in range(3))
                    if not ok: continue
                    e3, R3 = B_p[T3]
                    keyMB = (id(e1), id(e2), id(e3))
                    if keyMB not in cacheMB:
                        M = np.zeros((len(e1), len(e2), len(e3), 3, 3)) + Amat
                        M[:, :, :, 0, 0] += e1[:, None, None]
                        M[:, :, :, 1, 1] += e2[None, :, None]
                        M[:, :, :, 2, 2] += e3[None, None, :]
                        dt = np.linalg.det(M)
                        cacheMB[keyMB] = (np.pi**4.5/dt**1.5, np.linalg.inv(M))
                    base, Minv = cacheMB[keyMB]
                    mom = 1.0
                    for ax in range(3):
                        idx = [0]*T1[ax] + [1]*T2[ax] + [2]*T3[ax]
                        sub = isserlis(Minv, idx)
                        if sub is None: mom = None; break
                        mom = mom*sub
                    if mom is None: continue
                    t += f*np.einsum("abc,au,bv,cw->uvw", base*mom, R1, R2, R3, optimize=True)
p_cfg = t.reshape(dim)/np.sqrt(PSI2)

# G-parity: odd p-orbital count must vanish
is_p_e = np.array([m_ == "p" for m_ in meta_e])
is_p_p = np.array([m_ == "p" for m_ in meta_p])
npar = (is_p_e[:, None, None].astype(int) + is_p_e[None, :, None] + is_p_p[None, None, :]).reshape(dim)
odd = npar % 2 == 1
print(f"G-parity: max|p| over odd-p configs = {np.max(np.abs(p_cfg[odd])):.3e}")
assert np.max(np.abs(p_cfg[odd])) < 1e-10
print("G-parity PASS")

W = float(p_cfg @ p_cfg)
pn = p_cfg/np.linalg.norm(p_cfg)
E_proj = float(pn @ H @ pn)
print(f"W (s+p+d) = {W:.4f}   E_proj = {E_proj:.6f}")
assert W <= 1.0 + 1e-9 and E_proj >= wH[0] - 1e-10, "norm / Rayleigh gate"

fci = UH[:, 0]
orders = {
    "ecg":      np.argsort(-np.abs(p_cfg)),
    "oracle":   np.argsort(-np.abs(fci)),
    "baseline": np.argsort(np.diag(H)),
}
print(f"\nE(D) (dim {dim}, E_FCI {wH[0]:.6f}), dE vs in-basis FCI in mHa:")
print(f"{'D':>5} | " + " | ".join(f"{n_:>10}" for n_ in orders))
for D in (16, 32, 64, 128, 256, 512, 1024, 2048):
    row = []
    for name, o in orders.items():
        idx = o[:D]
        e = eigh(H[np.ix_(idx, idx)])[0][0]
        row.append(f"{1000*(e-wH[0]):10.2f}")
    print(f"{D:>5} | " + " | ".join(row))
np.savez("data/phase_psh1c_results.npz",
         p_cfg=p_cfg, fci=fci, wH0=wH[0], W=W, E_proj=E_proj)
print("saved phase_psh1c_results.npz")
