#!/usr/bin/env python
"""Muonic box at Z = 4: the 9Be-mue orbital-product space vs the INFINITE-mass ECG twin.
Clamped Be nucleus (pyscf Be3+, Z=4), electron register x muon register, NO antisymmetry
(distinguishable particles). Muon: kinetic/m_mu, same-sign nuclear attraction, e-mu REPULSION.
Coordinates match the twin exactly (x1 = r_mu, x2 = r_e; nucleus at origin).
Adapted from phase_mu_box.py (Z = 2): electron ladders scaled x(Z/2)^2, muon ladder scales
automatically via SC = (Z m_mu)^2, single-particle gate tolerances scaled by Z^2/4.
Gates: G-S (typed prim rep vs pyscf S); G-mu (muon-only vs exact -Z^2 m/2 = -1654.146264);
G-e (electron-only vs -8.0); G-quad (contact ERI vs quadrature); G-parity (odd-p amplitudes
vanish); Rayleigh (E_proj >= E_FCI).  Twin reference: be9_inf_reference.json
(E = -1658.6456952427, contacts muN 1.78146e8 / eN 8.589986 / emu 8.488491).
Anatomy ladder: s(x)s -> +e_p -> +mu_p -> full; then property(D) selector sweep on the full box.
"""
import json
import numpy as np
from scipy.linalg import eigh
from pyscf import gto

MMU = 206.768283
ZN = 4.0
E_MU_EXACT = -0.5*ZN**2*MMU           # -1654.146264
SC = (ZN*MMU)**2                      # hydrogenic exponent scale for the muon channel

ref = json.load(open("data/be9_inf_reference.json"))
E_TWIN = ref["E"]; C_TWIN = ref["contacts"]

# ---------------- ECG twin state ----------------
st = json.load(open("data/be9_state_inf_K128.json"))
K = st["K"]; cvec = np.array(st["c"])
As = []
for m in range(K):
    L = np.zeros((2, 2)); q = 0
    for a in range(2):
        for b in range(a, 2):
            L[b, a] = st["vechL"][m][q]; q += 1
    As.append(L @ L.T)
As = np.stack(As)
sself = np.array([np.pi**3/np.linalg.det(2*A)**1.5 for A in As])   # identity op, c'Sc = 1

# ---------------- union basis (one fake center, Z=4) ----------------
E_S = [round(0.008*1.85**k, 10) for k in range(26)]       # electron s: Z=2 ladder x (Z/2)^2
M_S = [round(0.02*1.85**k*SC, 6) for k in range(26)]      # muon s: hydrogenic ladder x (Zm)^2
E_P = [0.24, 0.8, 2.8]                                    # (0.06, 0.2, 0.7) x (Z/2)^2
M_P = [round(a*SC, 6) for a in (0.08, 0.25, 0.8)]
union = [[0, [a, 1.0]] for a in E_S + M_S] + [[1, [a, 1.0]] for a in E_P + M_P]
mol = gto.M(atom="Be 0 0 0", charge=3, spin=1, basis={"Be": union}, cart=True, verbose=0)
S = mol.intor("int1e_ovlp"); T = mol.intor("int1e_kin"); Vn = mol.intor("int1e_nuc")
eri = mol.intor("int2e")
nao = mol.nao
print(f"union AOs: {nao}")

ao_loc = mol.ao_loc_nr()
s_ao, p_ao = {}, {}
prim_rep = {}
def norm_s(a): return (2*a/np.pi)**0.75
for b_ in range(mol.nbas):
    l = mol.bas_angular(b_); exps = mol.bas_exp(b_); a0 = ao_loc[b_]
    key = round(float(exps[0]), 6)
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
print(f"G-S: max|S_mine - S_pyscf| = {dS:.3e}")
assert dS < 1e-9
print("G-S PASS")

# ---------------- species machinery ----------------
def block_orth_idx(idx):
    Ssub = S[np.ix_(idx, idx)]
    w_, u_ = eigh(Ssub); keep = w_ > 1e-9
    return u_[:, keep]/np.sqrt(w_[keep])

def species(s_keys, p_keys, h1):
    """block-orthonormalized then CANONICAL (h1-eigenbasis) orbitals, per parity/axis block,
    sorted by orbital energy — config (0,0) is the Hartree product, D-sweeps are meaningful."""
    blocks = []
    even_idx = [s_ao[round(k, 6)] for k in s_keys]
    blocks.append(("even", even_idx))
    for ax in range(3):
        pax = [p_ao[round(k, 6)][ax] for k in p_keys]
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
    C = np.array(cols).T[:, order]
    return C, [meta[i] for i in order]

# gates on the single-particle channels
H1_E = T + Vn
H1_M = T/MMU + Vn
C_mu_s, _ = species(M_S, [], H1_M)
hMu_s = C_mu_s.T @ H1_M @ C_mu_s
w_mu = eigh(hMu_s)[0]
print(f"G-mu: E_mu(s-only) = {w_mu[0]:.6f}  vs exact {E_MU_EXACT:.6f}  "
      f"(dE = {1e6*(w_mu[0]-E_MU_EXACT):.1f} uHa)")
assert w_mu[0] - E_MU_EXACT < 8e-4                      # Z=2 tol 2e-4 x (Z^2/4)
C_e_s, _ = species(E_S, [], H1_E)
hE_s = C_e_s.T @ H1_E @ C_e_s
w_e = eigh(hE_s)[0]
print(f"G-e : E_e(Z=4, s-only) = {w_e[0]:.8f}  vs exact -8.0")
assert w_e[0] + 8.0 < 2e-4                              # Z=2 tol 5e-5 x (Z^2/4)
print("G-mu / G-e PASS")

# ---------------- typed blocks, contacts ----------------
TYPES = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
def typed_B(C):
    exps = {t_: [] for t_ in TYPES}; rows = {t_: [] for t_ in TYPES}
    for ao in range(nao):
        col = C[ao, :]
        if not np.any(np.abs(col) > 1e-14): continue
        for pw, a, c in prim_rep[ao]:
            exps[pw].append(a); rows[pw].append(c*col)
    return {t_: (np.array(exps[t_]), np.array(rows[t_])) for t_ in TYPES if exps[t_]}

def dfact(n):
    r = 1
    for k_ in range(n - 1, 0, -2): r *= k_
    return r

def contact_eri(Ba, Bb, Bc, Bd):
    def odim(B): return next(iter(B.values()))[1].shape[1]
    Tm = np.zeros((odim(Ba), odim(Bb), odim(Bc), odim(Bd)))
    for T1, (e1, R1) in Ba.items():
        for T2, (e2, R2) in Bb.items():
            for T3, (e3, R3) in Bc.items():
                for T4, (e4, R4) in Bd.items():
                    pw = [T1[ax]+T2[ax]+T3[ax]+T4[ax] for ax in range(3)]
                    if any(p_ % 2 for p_ in pw): continue
                    P4 = (e1[:, None, None, None] + e2[None, :, None, None]
                          + e3[None, None, :, None] + e4[None, None, None, :])
                    V = (np.pi/P4)**1.5
                    for ax in range(3):
                        n_ = pw[ax]
                        if n_: V = V*dfact(n_)/(2*P4)**(n_//2)
                    Tm += np.einsum("abcd,au,bv,cw,dx->uvwx", V, R1, R2, R3, R4, optimize=True)
    return Tm

from scipy import integrate
def quad_check(exps, pws):
    p_ = sum(exps)
    ana = (np.pi/p_)**1.5
    num = 1.0
    for ax in range(3):
        n_ = sum(pw[ax] for pw in pws)
        if n_ % 2: ana = 0.0
        elif n_: ana *= dfact(n_)/(2*p_)**(n_//2)
        f = lambda x, n=n_: x**n*np.exp(-p_*x*x)
        num *= integrate.quad(f, -30, 30, limit=200)[0]
    return ana, num
for exps, pws in [([1.3, 0.7, 2.1, 0.4], [(0, 0, 0)]*4),
                  ([1.3, 0.7, 2.1, 0.4], [(1, 0, 0), (1, 0, 0), (0, 0, 0), (0, 0, 0)])]:
    ana, num = quad_check(exps, pws)
    assert abs(ana - num) < 1e-10*max(1, abs(ana)), (ana, num)
print("G-quad PASS")

def val0(C):
    v = np.zeros(C.shape[1])
    for ao in range(nao):
        col = C[ao, :]
        if not np.any(np.abs(col) > 1e-14): continue
        for pw, a_, c_ in prim_rep[ao]:
            if pw == (0, 0, 0):
                v += c_*col
    return v

# ---------------- 2-coordinate Isserlis projection (x1 = mu, x2 = e) ----------------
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

def project(B_e, B_mu, ne, nmu):
    t = np.zeros((ne, nmu))
    for m in range(K):
        f = cvec[m]/np.sqrt(sself[m])
        A = As[m]
        for Te_, (ee_, Re) in B_e.items():
            for Tm_, (em_, Rm) in B_mu.items():
                if any((Te_[ax]+Tm_[ax]) % 2 for ax in range(3)): continue
                M = np.zeros((len(em_), len(ee_), 2, 2)) + A
                M[:, :, 0, 0] += em_[:, None]     # coordinate 1 = muon
                M[:, :, 1, 1] += ee_[None, :]     # coordinate 2 = electron
                dt = np.linalg.det(M)
                base = np.pi**3/dt**1.5
                Minv = np.linalg.inv(M)
                mom = 1.0
                for ax in range(3):
                    idx = [0]*Tm_[ax] + [1]*Te_[ax]
                    sub = isserlis(Minv, idx)
                    if sub is None: mom = None; break
                    mom = mom*sub
                if mom is None: continue
                t += f*np.einsum("ab,bu,aw->uw", base*mom, Re, Rm, optimize=True)
    return t

# ---------------- box builder ----------------
def run_box(label, e_p, mu_p, sweep=False):
    C_mu, meta_mu = species(M_S, mu_p, H1_M)
    # muon ground-orbital mean field screens the nucleus for the electron (the electron's
    # field is a near-constant shift at the muon's scale, so the muon keeps the bare h)
    cmu0 = C_mu[:, 0]
    Jmu = np.einsum("pqrs,rs->pq", eri, np.outer(cmu0, cmu0), optimize=True)
    C_e, meta_e = species(E_S, e_p, H1_E + Jmu)
    ne, nmu = C_e.shape[1], C_mu.shape[1]
    dim = ne*nmu
    hE = C_e.T @ (T + Vn) @ C_e
    hM = C_mu.T @ (T/MMU + Vn) @ C_mu
    Gem = np.einsum("pi,qj,rk,tl,pqrt->ijkl", C_e, C_e, C_mu, C_mu, eri, optimize=True)
    Ie = np.eye(ne); Im = np.eye(nmu)
    H4 = (hE[:, None, :, None]*Im[None, :, None, :]
          + Ie[:, None, :, None]*hM[None, :, None, :]
          + Gem.transpose(0, 2, 1, 3))            # + : e-mu repulsion
    H = H4.reshape(dim, dim)
    wH, UH = eigh(H)
    fci = UH[:, 0]

    B_e = typed_B(C_e); B_mu = typed_B(C_mu)
    t = project(B_e, B_mu, ne, nmu)
    p_cfg = t.reshape(dim)
    is_p = (np.array([m_ == "p" for m_ in meta_e], int)[:, None]
            + np.array([m_ == "p" for m_ in meta_mu], int)[None, :]).reshape(dim)
    odd = is_p % 2 == 1
    if odd.any():
        mx = np.max(np.abs(p_cfg[odd]))
        assert mx < 1e-9, f"G-parity fail {mx}"
    W = float(p_cfg @ p_cfg)
    pn = p_cfg/np.linalg.norm(p_cfg)
    E_proj = float(pn @ H @ pn)
    assert E_proj >= wH[0] - 1e-10

    v0e = val0(C_e); v0m = val0(C_mu)
    D_e = np.outer(v0e, v0e); D_m = np.outer(v0m, v0m)
    CE = contact_eri(B_e, B_e, B_mu, B_mu)
    def props(vec):
        Tv = vec.reshape(ne, nmu)
        return dict(
            eN=float(np.einsum("ik,Ik,iI->", Tv, Tv, D_e)),
            muN=float(np.einsum("ik,iK,kK->", Tv, Tv, D_m)),
            emu=float(np.einsum("ik,IK,iIkK->", Tv, Tv, CE)))
    pf = props(fci); pp = props(pn)
    print(f"\n=== box {label}: e {ne} x mu {nmu} = {dim} ===")
    print(f"E_FCI = {wH[0]:.7f}  (twin {E_TWIN:.7f}, dE = {1000*(wH[0]-E_TWIN):+.3f} mHa)"
          f"   1-W = {1.0-W:.3e}   E_proj = {E_proj:.7f}")
    print(f"{'vector':>14} | {'muN':>14} | {'eN':>10} | {'emu':>10}")
    print(f"{'hydrogenic muN':>14} | {(ZN*MMU)**3/np.pi:>14.0f} |    (Zm)^3/pi, screening-free anchor")
    print(f"{'twin (ECG)':>14} | {C_TWIN['muN']:>14.0f} | {C_TWIN['eN']:>10.6f} | {C_TWIN['emu']:>10.6f}")
    for nm, pr in (("box FCI", pf), ("projected ECG", pp)):
        print(f"{nm:>14} | {pr['muN']:>14.0f} | {pr['eN']:>10.6f} | {pr['emu']:>10.6f}"
              f"   (muN {100*(pr['muN']/C_TWIN['muN']-1):+.2f} %, eN {100*(pr['eN']/C_TWIN['eN']-1):+.2f} %,"
              f" emu {100*(pr['emu']/C_TWIN['emu']-1):+.2f} %)")

    if sweep:
        orders = {"ecg": np.argsort(-np.abs(p_cfg)), "oracle": np.argsort(-np.abs(fci))}
        print(f"\n--- property(D), box {label} (dE mHa vs box FCI; contact dev % vs twin) ---")
        print(f"{'D':>4} {'sel':>7} | {'dE':>8} | {'muN%':>7} | {'eN%':>7} | {'emu%':>7}")
        for D in (1, 2, 4, 8, 16, 32, 64, 128, 256):
            if D >= dim: break
            for name, o in orders.items():
                idx = o[:D]
                w_, u_ = eigh(H[np.ix_(idx, idx)])
                vec = np.zeros(dim); vec[idx] = u_[:, 0]
                pr = props(vec)
                print(f"{D:>4} {name:>7} | {1000*(w_[0]-wH[0]):>8.3f} |"
                      f" {100*(pr['muN']/C_TWIN['muN']-1):>7.2f} |"
                      f" {100*(pr['eN']/C_TWIN['eN']-1):>7.2f} |"
                      f" {100*(pr['emu']/C_TWIN['emu']-1):>7.2f}")
    return dict(E=wH[0], W=W, E_proj=E_proj, fci=pf, proj=pp, ne=ne, nmu=nmu)

res = {}
res["s x s"] = run_box("s x s", [], [])
res["+e_p"] = run_box("+e_p", E_P, [])
res["+mu_p"] = run_box("+mu_p", [], M_P)
res["full"] = run_box("full (s+p x s+p)", E_P, M_P, sweep=True)

np.savez("data/phase_be9_box_results.npz",
         summary=json.dumps({k: {kk: vv for kk, vv in v.items()} for k, v in res.items()}))
print("\nsaved phase_be9_box_results.npz")
