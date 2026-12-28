#!/usr/bin/env python
"""HD+ electron (x) proton box vs the CGL0 ECG reference (Phase C of hdplus_neo_box_design.md).
Internal frame per Chapter 9: deuteron central (m0 = 3670.4829652), pseudo-proton x1
(mu_p = m0*mp/(m0+mp)), electron x2 (mu_e = m0/(m0+1)); charges d,p,e = +1,+1,-1.
Single-particle: electron ATTRACTED to the centre, proton REPELLED (bound only through the
electron). Mass polarization -(1/m0) grad1.grad2 kept as a two-register kinetic coupling
(nonzero only through s<->p blocks for origin-centred Gaussians). ECG functions are CGL0:
f_k = exp[-r'(L L' + iB)r], NonlinParam row = (vechL | vechB) (kernel-verified layout).
Gates: G-S (typed prim rep vs pyscf); G-e (s-only electron vs -mu_e/2); G-D (ip-ovlp
antisymmetry); G-norm (c'Sc = 1 under the layout — decisive for layout+branch); G-parity;
Rayleigh. Observable: the proton radial density profile + <r_p>, <r_p^2> + <delta_ep>.
Input: ECG state json (default data/hd_state_K141.json; HD_STATE env for another one). Output: phase_hd_box_results.npz (H, p_cfg, marginals, dims).
"""
import json
import os
import numpy as np
from scipy.linalg import eigh
from pyscf import gto

MD = 3670.4829652
MP = 1836.1526726100
MUP = MD*MP/(MD + MP)
MUE = MD*1.0/(MD + 1.0)
E_GATE = -0.597897968609   # Frolov, arXiv:2001.10649, Table I, corrected to these masses

HD_DATA = "data"
cand = [os.environ.get("HD_STATE", ""),
        "data/hd_state_K141.json"]
STATE = next(p for p in cand if p and os.path.isfile(p))
st = json.load(open(STATE))
K = st["K"]
cvec = np.array(st["c_re"]) + 1j*np.array(st["c_im"])
E_ECG = float(st["E"])
print(f"ECG state: {STATE}  K={K}  E={E_ECG:.9f}  (lit gate {E_GATE})")

As = []
for m in range(K):
    row = st["NonlinParam"][m]
    L = np.array([[row[0], 0.0], [row[1], row[2]]])
    B = np.array([[row[3], row[4]], [row[4], row[5]]])
    As.append(L @ L.T + 1j*B)
As = np.stack(As)
# harness normalization: unit-normalized functions (identity operator) — <f|f> uses A*+A = 2Re(A)
sself = np.array([np.pi**3/np.linalg.det(2*A.real)**1.5 for A in As])

# G-norm: the ECG Gram under this layout must give c'Sc = 1 (harness convention)
S_ecg = np.zeros((K, K), complex)
for m in range(K):
    for n in range(K):
        M = As[m].conj() + As[n]
        S_ecg[m, n] = np.pi**3/np.linalg.det(M)**1.5/np.sqrt(sself[m]*sself[n])
norm = complex(cvec.conj() @ S_ecg @ cvec)
print(f"G-norm: c'Sc = {norm.real:.10f} + {norm.imag:.1e}i")
assert abs(norm - 1.0) < 1e-8, "CGL0 layout/branch gate FAILED"
print("G-norm PASS (layout f = exp[-r'(LL'+iB)r] confirmed)")

# ---------------- union basis on the deuteron centre ----------------
E_S = [round(0.002*1.85**k, 10) for k in range(26)]          # electron s (hydrogenic, mu_e~1)
P_S = [round(0.05*1.35**k, 8) for k in range(24)]            # proton s: dense shell ladder
E_P = [0.06, 0.2, 0.7]
P_P = [0.2, 0.8, 3.0]
union = [[0, [a, 1.0]] for a in E_S + P_S] + [[1, [a, 1.0]] for a in E_P + P_P]
mol = gto.M(atom="H 0 0 0", charge=0, spin=1, basis={"H": union}, cart=True, verbose=0)
S = mol.intor("int1e_ovlp"); T = mol.intor("int1e_kin"); Vn = mol.intor("int1e_nuc")
eri = mol.intor("int2e")
Dip = mol.intor("int1e_ipovlp")     # (3, nao, nao): <d/dx mu | nu>
nao = mol.nao
print(f"union AOs: {nao}")

ao_loc = mol.ao_loc_nr()
s_ao, p_ao = {}, {}
prim_rep = {}
def norm_s(a): return (2*a/np.pi)**0.75
for b_ in range(mol.nbas):
    l = mol.bas_angular(b_); exps = mol.bas_exp(b_); a0 = ao_loc[b_]
    key = round(float(exps[0]), 8)
    if l == 0:
        s_ao[key] = a0
        prim_rep[a0] = [((0, 0, 0), float(exps[0]), norm_s(float(exps[0])))]
    else:
        p_ao[key] = [a0, a0+1, a0+2]
        for ax in range(3):
            pw = [0, 0, 0]; pw[ax] = 1
            prim_rep[a0+ax] = [(tuple(pw), float(exps[0]), 1.0)]

def ax_mom(n_, p_):
    if n_ % 2 == 1: return 0.0
    if n_ == 0: return 1.0
    if n_ == 2: return 0.5/p_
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
assert dS < 1e-9, dS
print("G-S PASS")
# G-D: derivative overlap antisymmetry (real basis): <mu|d|nu> = -<nu|d|mu>
dAS = float(np.max(np.abs(Dip + Dip.transpose(0, 2, 1))))
assert dAS < 1e-9, dAS
print("G-D PASS (ip-ovlp antisymmetric)")

# ---------------- species machinery (block-orth + canonical) ----------------
def block_orth_idx(idx):
    Ssub = S[np.ix_(idx, idx)]
    w_, u_ = eigh(Ssub); keep = w_ > 1e-9
    return u_[:, keep]/np.sqrt(w_[keep])

def species(s_keys, p_keys, h1):
    blocks = [("even", [s_ao[round(k, 8)] for k in s_keys])]
    for ax in range(3):
        pax = [p_ao[round(k, 8)][ax] for k in p_keys]
        if pax: blocks.append(("p", pax))
    cols, meta, eps = [], [], []
    for tag, idx in blocks:
        X_ = block_orth_idx(idx)
        hsub = X_.T @ h1[np.ix_(idx, idx)] @ X_
        w_, u_ = eigh(hsub)
        Xc = X_ @ u_
        for o in range(Xc.shape[1]):
            v = np.zeros(nao); v[idx] = Xc[:, o]
            cols.append(v); meta.append(tag); eps.append(w_[o])
    order = np.argsort(eps)
    return np.array(cols).T[:, order], [meta[i] for i in order]

H1_E = T/MUE + Vn          # electron: attraction to the +1 centre
H1_P = T/MUP - Vn          # proton: REPULSION from the +1 centre
C_e0, _ = species(E_S, [], H1_E)
w_e = eigh(C_e0.T @ H1_E @ C_e0)[0]
print(f"G-e: E_e(s-only) = {w_e[0]:.8f} vs exact {-0.5*MUE:.8f} "
      f"(dE {1e6*(w_e[0] + 0.5*MUE):.2f} uHa)")
assert w_e[0] + 0.5*MUE < 5e-5
print("G-e PASS")

# ---------------- mean-field bootstrap (proton bound only through the electron) ----------------
ce0 = C_e0[:, 0]
Je = np.einsum("pqrs,rs->pq", eri, np.outer(ce0, ce0), optimize=True)
C_p, meta_p = species(P_S, P_P, H1_P - Je)          # e-p ATTRACTION
cp0 = C_p[:, 0]
Jp = np.einsum("pqrs,rs->pq", eri, np.outer(cp0, cp0), optimize=True)
C_e, meta_e = species(E_S, E_P, H1_E - Jp)
ne_, np_ = C_e.shape[1], C_p.shape[1]
dim = ne_*np_
print(f"box: e {ne_} x p {np_} = {dim}")

hE = C_e.T @ H1_E @ C_e
hP = C_p.T @ H1_P @ C_p
Gep = np.einsum("pi,qj,rk,tl,pqrt->ijkl", C_e, C_e, C_p, C_p, eri, optimize=True)
De_ax = np.stack([C_e.T @ Dip[ax] @ C_e for ax in range(3)])
Dp_ax = np.stack([C_p.T @ Dip[ax] @ C_p for ax in range(3)])
Ie = np.eye(ne_); Ip = np.eye(np_)
H4 = (hE[:, None, :, None]*Ip[None, :, None, :]
      + Ie[:, None, :, None]*hP[None, :, None, :]
      - Gep.transpose(0, 2, 1, 3))                       # e-p ATTRACTION
# mass polarization: -(1/m0) sum_ax <e|d|e><p|d|p> (De, Dp real antisymmetric)
H4 += -(1.0/MD)*np.einsum("xik,xjl->ijkl", De_ax, Dp_ax, optimize=True)
H = H4.reshape(dim, dim)
# analytic symmetry is exact; the residual is float accumulation through the near-singular
# ladder orthonormalization (block-orth columns are O(1e4)) — symmetrize and REPORT.
asym = float(np.max(np.abs(H - H.T)))
print(f"H asymmetry (float accumulation): {asym:.2e}  (symmetrized)")
assert asym < 1e-3, asym
H = (H + H.T)/2
wH, UH = eigh(H)
fci = UH[:, 0]
print(f"E_FCI(box) = {wH[0]:.8f}   ECG {E_ECG:.8f}   lit {E_GATE}")
assert wH[0] > E_GATE - 1e-6, "box below the exact ground state — variational violation"

# ---------------- typed blocks + projection (complex A; x1 = proton, x2 = electron) ----------------
TYPES = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
def typed_B(C):
    exps = {t_: [] for t_ in TYPES}; rows = {t_: [] for t_ in TYPES}
    for ao in range(nao):
        col = C[ao, :]
        if not np.any(np.abs(col) > 1e-14): continue
        for pw, a, c in prim_rep[ao]:
            exps[pw].append(a); rows[pw].append(c*col)
    return {t_: (np.array(exps[t_]), np.array(rows[t_])) for t_ in TYPES if exps[t_]}

def isserlis(Minv, idx):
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

B_e = typed_B(C_e); B_p = typed_B(C_p)
def project():
    t = np.zeros((ne_, np_), complex)
    for m in range(K):
        f = cvec[m]/np.sqrt(sself[m])
        A = As[m]                                   # ket: no conjugate
        for Te_, (ee_, Re) in B_e.items():
            for Tp_, (ep_, Rp) in B_p.items():
                if any((Te_[ax]+Tp_[ax]) % 2 for ax in range(3)): continue
                M = np.zeros((len(ep_), len(ee_), 2, 2), complex) + A
                M[:, :, 0, 0] += ep_[:, None]       # coordinate 1 = proton
                M[:, :, 1, 1] += ee_[None, :]       # coordinate 2 = electron
                dt = np.linalg.det(M)
                base = np.pi**3*np.exp(-1.5*np.log(dt))
                Minv = np.linalg.inv(M)
                mom = 1.0
                for ax in range(3):
                    idx = [0]*Tp_[ax] + [1]*Te_[ax]
                    sub = isserlis(Minv, idx)
                    if sub is None: mom = None; break
                    mom = mom*sub
                if mom is None: continue
                t += f*np.einsum("ab,bu,aw->uw", base*mom, Re, Rp, optimize=True)
    return t

p_cfg = project().reshape(dim)
is_p = (np.array([m_ == "p" for m_ in meta_e], int)[:, None]
        + np.array([m_ == "p" for m_ in meta_p], int)[None, :]).reshape(dim)
odd = is_p % 2 == 1
if odd.any():
    mx = float(np.max(np.abs(p_cfg[odd])))
    assert mx < 1e-8, f"G-parity fail {mx}"
print("G-parity PASS")
W = float(np.real(p_cfg.conj() @ p_cfg))
pn = p_cfg/np.linalg.norm(p_cfg)
E_proj = float(np.real(pn.conj() @ H @ pn))
assert E_proj >= wH[0] - 1e-9
print(f"1-W = {1.0-W:.3e}   E_proj = {E_proj:.8f}  (Rayleigh PASS)")

# ---------------- the observable: proton density ----------------
R2 = mol.intor("int1e_r2")
r2_p = C_p.T @ R2 @ C_p
def props(vec):
    Tv = vec.reshape(ne_, np_)
    dm_p = np.einsum("ik,il->kl", Tv.conj(), Tv).real
    return float(np.einsum("kl,kl->", dm_p, r2_p)), dm_p
r2_fci, dmp_fci = props(fci.astype(complex))
r2_ecg, dmp_ecg = props(pn)
# ECG-side proton marginal moments (closed form over the complex Gaussian pairs)
num_r2 = 0.0; num_n = 0.0
for m in range(K):
    for n in range(K):
        M = As[m].conj() + As[n]
        det = np.linalg.det(M)
        w = (cvec[m].conj()*cvec[n]/np.sqrt(sself[m]*sself[n])*np.pi**3
             * np.exp(-1.5*np.log(det)))
        alpha_eff = det/M[1, 1]                    # Schur complement: x1 width after x2 integration
        num_n += w
        num_r2 += w*1.5/alpha_eff
r2_ecg_exact = float(np.real(num_r2/num_n))
print(f"<r_p^2>: box FCI {r2_fci:.5f} | projected ECG {r2_ecg:.5f} | ECG closed form {r2_ecg_exact:.5f}")
print(f"<r_pd> ~ sqrt: {np.sqrt(r2_fci):.4f} (box) vs {np.sqrt(r2_ecg_exact):.4f} (ECG)")

P2 = np.abs(p_cfg.reshape(ne_, np_))**2
P2 = P2/P2.sum()
np.savez(HD_DATA + "/phase_hd_box_results.npz",
         H=H, p_cfg=p_cfg, fci=fci, E_FCI=wH[0], E_ECG=E_ECG, E_proj=E_proj, W=W,
         ne=ne_, npb=np_, P2=P2, r2_fci=r2_fci, r2_ecg=r2_ecg_exact,
         dmp_fci=dmp_fci, dmp_ecg=dmp_ecg, r2_p=r2_p, state=STATE,
         # proton orbitals in the AO basis + one normalized primitive per AO, so that the
         # proton radial density can be rebuilt downstream (phase_hd_density.py)
         C_p=C_p,
         ao_pow=np.array([prim_rep[a][0][0] for a in range(nao)], dtype=int),
         ao_exp=np.array([prim_rep[a][0][1] for a in range(nao)]),
         ao_coef=np.array([prim_rep[a][0][2] for a in range(nao)]))
print("saved phase_hd_box_results.npz")
