#!/usr/bin/env python
"""Ps2 internal-coordinate register box (ps2_design.md Phase C design (ii), validated on
Ps- by phase_psm_box.py) + the Phase D E(D)/property(D) fork measurement.
Frame: reference particle 1 = e+ (m0 = 1); x1 = r2-r1 (the other e+), x2 = r3-r1,
x3 = r4-r1 (the electrons); pseudo-particle masses mu = 1/2. Internal Hamiltonian
(Ch. 9 hierarchy, mass polarization O(1)):
  H = sum_k [-(1/(2mu)) lap_k] + 1/|x1| - 1/|x2| - 1/|x3|
      - 1/|x1-x2| - 1/|x1-x3| + 1/|x2-x3| - (1/m0)[g1.g2 + g1.g3 + g2.g3]
Register 1 (e+) is REPELLED by the reference (bound only through the electrons — the
HD+ proton-register situation); registers 2,3 alone are each EXACTLY the Ps atom
(E = -0.25, gate G-1). Thresholds: 2xPs = -0.5; ECG reference E = -0.5159992873
(K=128, contacts ps2_contacts.json). ECG projection through the order-8 symmetrizer
(+1 weights; amplitude c_m/sqrt(|G| sself_m), the psm-validated convention).
Contacts (box side): pm orbit {delta(x2), delta(x3), CE(1,2), CE(1,3)} vs ECG
2.176863e-2 per pair; same-sign {pp = delta(x1), ee = CE(2,3)} vs ECG 6.601081e-4."""
import json
import numpy as np
from scipy.linalg import eigh
from pyscf import gto

MU, M0 = 0.5, 1.0

st = json.load(open("data/ps2_state_K128.json"))
K = st["K"]; cvec = np.array(st["c"]); E_ECG = st["E"]
As = []
for m in range(K):
    L = np.zeros((3, 3)); q = 0
    for a in range(3):
        for b in range(a, 3):
            L[b, a] = st["vechL"][m][q]; q += 1
    As.append(L @ L.T)
As = np.stack(As)
# order-8 group on internal coords (ps2_contacts.py, gated vs the harness Gram)
T_e = np.eye(3)
T_12 = np.array([[-1., 0, 0], [-1, 1, 0], [-1, 0, 1]])
T_34 = np.array([[1., 0, 0], [0, 0, 1], [0, 1, 0]])
T_C = np.array([[0., -1, 1], [0, -1, 0], [1, -1, 0]])
GROUP = [T_e]; frontier = [T_e]
for _ in range(64):
    if not frontier: break
    Tg = frontier.pop()
    for G_ in (T_12, T_34, T_C):
        for TT in (Tg @ G_, G_ @ Tg):
            if not any(np.allclose(TT, U) for U in GROUP):
                GROUP.append(TT); frontier.append(TT)
assert len(GROUP) == 8, len(GROUP)
sself = np.zeros(K)
for m in range(K):
    for Tg in GROUP:
        M = As[m] + Tg.T @ As[m] @ Tg
        sself[m] += np.pi**4.5/np.linalg.det(M)**1.5
REF = json.load(open("data/ps2_contacts.json"))
PM_REF = REF["delta_pm_per_pair"]; SS_REF = REF["delta_samesign_per_pair"]

# ---------------- union basis on one fake center ----------------
E_S = [round(0.0008*2.2**k, 10) for k in range(16)]
E_P = [0.02, 0.08]
union = [[0, [a, 1.0]] for a in E_S] + [[1, [a, 1.0]] for a in E_P]
mol = gto.M(atom="H 0 0 0", charge=0, spin=1, basis={"H": union}, cart=True, verbose=0)
S = mol.intor("int1e_ovlp"); T = mol.intor("int1e_kin"); Vn = mol.intor("int1e_nuc")
eri = mol.intor("int2e")
Dip = mol.intor("int1e_ipovlp")
nao = mol.nao
print(f"union AOs: {nao}")

ao_loc = mol.ao_loc_nr()
s_ao, p_ao = {}, {}
prim_rep = {}
def norm_s(a): return (2*a/np.pi)**0.75
for b_ in range(mol.nbas):
    l = mol.bas_angular(b_); exps = mol.bas_exp(b_); a0 = ao_loc[b_]
    key = round(float(exps[0]), 10)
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
asymD = float(np.max(np.abs(Dip + Dip.transpose(0, 2, 1))))
assert asymD < 1e-10
print("G-D PASS (ip-ovlp antisymmetric)")

def block_orth_idx(idx):
    Ssub = S[np.ix_(idx, idx)]
    w_, u_ = eigh(Ssub); keep = w_ > 1e-9
    return u_[:, keep]/np.sqrt(w_[keep])

def species(s_keys, p_keys, h1):
    blocks = [("even", [s_ao[round(k, 10)] for k in s_keys])]
    for ax in range(3):
        pax = [p_ao[round(k, 10)][ax] for k in p_keys]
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

H1_att = T/MU + Vn        # registers 2,3: -(1/(2mu))lap - 1/r
H1_rep = T/MU - Vn        # register 1  : -(1/(2mu))lap + 1/r (e+ e+ repulsion)
w1 = eigh(species(E_S, [], H1_att)[0].T @ H1_att @ species(E_S, [], H1_att)[0])[0]
print(f"G-1: E(e- register, s-only) = {w1[0]:.8f}  vs exact -0.25 (Ps atom); "
      f"dE = {1e6*(w1[0]+0.25):.1f} uHa")
assert w1[0] + 0.25 < 3e-4
w1r = eigh(species(E_S, [], H1_rep)[0].T @ H1_rep @ species(E_S, [], H1_rep)[0])[0]
print(f"G-1r: E(e+ register alone, s-only) = {w1r[0]:.6f}  (repelled: must be >= 0)")
assert w1r[0] > -1e-8
print("G-1 / G-1r PASS")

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

def val0(C):
    v = np.zeros(C.shape[1])
    for ao in range(nao):
        col = C[ao, :]
        if not np.any(np.abs(col) > 1e-14): continue
        for pw, a_, c_ in prim_rep[ao]:
            if pw == (0, 0, 0):
                v += c_*col
    return v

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

def project(B1, B2, B3, n1, n2, n3):
    t = np.zeros((n1, n2, n3))
    for m in range(K):
        f = cvec[m]/np.sqrt(len(GROUP)*sself[m])
        for Tg in GROUP:
            A = Tg.T @ As[m] @ Tg
            for T1_, (e1_, R1) in B1.items():
                for T2_, (e2_, R2) in B2.items():
                    for T3_, (e3_, R3) in B3.items():
                        if any((T1_[ax]+T2_[ax]+T3_[ax]) % 2 for ax in range(3)): continue
                        M = np.zeros((len(e1_), len(e2_), len(e3_), 3, 3)) + A
                        M[..., 0, 0] += e1_[:, None, None]
                        M[..., 1, 1] += e2_[None, :, None]
                        M[..., 2, 2] += e3_[None, None, :]
                        dt = np.linalg.det(M)
                        base = np.pi**4.5/dt**1.5
                        Minv = np.linalg.inv(M)
                        mom = 1.0
                        for ax in range(3):
                            idx = [0]*T1_[ax] + [1]*T2_[ax] + [2]*T3_[ax]
                            sub = isserlis(Minv, idx)
                            if sub is None: mom = None; break
                            mom = mom*sub
                        if mom is None: continue
                        t += f*np.einsum("abc,au,bv,cw->uvw", base*mom, R1, R2, R3,
                                         optimize=True)
    return t

def embed(P4, pos, n):
    """P4[(p,P,q,Q)] two-register operator -> dim x dim with identity on the third."""
    I = np.eye(n)
    if pos == (0, 1):
        H6 = np.einsum("iIjJ,kK->ijkIJK", P4, I, optimize=True)
    elif pos == (0, 2):
        H6 = np.einsum("iIkK,jJ->ijkIJK", P4, I, optimize=True)
    else:
        H6 = np.einsum("jJkK,iI->ijkIJK", P4, I, optimize=True)
    return H6.reshape(n**3, n**3)

def run_box(label, p_keys, sweep=False):
    ce0 = species(E_S, [], H1_att)[0][:, 0]
    J0 = np.einsum("pqrs,rs->pq", eri, np.outer(ce0, ce0), optimize=True)
    C_e, meta_e = species(E_S, p_keys, H1_att + J0)      # e- registers: screened by other e-
    C_p, meta_p = species(E_S, p_keys, H1_rep - 2*J0)    # e+ register: attracted by both e-
    n = C_e.shape[1]
    assert C_p.shape[1] == n
    dim = n**3
    h_e = C_e.T @ H1_att @ C_e
    h_p = C_p.T @ H1_rep @ C_p
    def pair_coul(Ca, Cb):
        # G4[i,j,k,l] = (ij|kl) chemist = the wanted P4[p,P,q,Q] = (pP|qQ) directly
        return np.einsum("pi,qj,rk,tl,pqrt->ijkl", Ca, Ca, Cb, Cb, eri, optimize=True)
    def pair_mp(Ca, Cb):
        Da = np.stack([Ca.T @ Dip[ax] @ Ca for ax in range(3)])
        Db = np.stack([Cb.T @ Dip[ax] @ Cb for ax in range(3)])
        return np.einsum("xpP,xqQ->pPqQ", Da, Db, optimize=True)
    I = np.eye(n)
    H = np.zeros((dim, dim))
    H += np.einsum("iI,jJ,kK->ijkIJK", h_p, I, I, optimize=True).reshape(dim, dim)
    H += np.einsum("jJ,iI,kK->ijkIJK", h_e, I, I, optimize=True).reshape(dim, dim)
    H += np.einsum("kK,iI,jJ->ijkIJK", h_e, I, I, optimize=True).reshape(dim, dim)
    P12 = pair_coul(C_p, C_e)          # (x1, x2): e+ e- attraction
    P13 = pair_coul(C_p, C_e)
    P23 = pair_coul(C_e, C_e)
    H += embed(-P12 - pair_mp(C_p, C_e)/M0, (0, 1), n)
    H += embed(-P13 - pair_mp(C_p, C_e)/M0, (0, 2), n)
    H += embed(+P23 - pair_mp(C_e, C_e)/M0, (1, 2), n)
    asym = float(np.max(np.abs(H - H.T)))
    print(f"H asymmetry (float accumulation): {asym:.2e}  (symmetrized)")
    assert asym < 1e-3, asym
    H = (H + H.T)/2
    wH, UH = eigh(H)
    fci = UH[:, 0]

    B_p = typed_B(C_p); B_e = typed_B(C_e)
    t = project(B_p, B_e, B_e, n, n, n)
    p_cfg = t.reshape(dim)
    isp = np.array([m_ == "p" for m_ in meta_p], int)
    ise = np.array([m_ == "p" for m_ in meta_e], int)
    par = (isp[:, None, None] + ise[None, :, None] + ise[None, None, :]).reshape(dim)
    odd = par % 2 == 1
    if odd.any():
        mx = np.max(np.abs(p_cfg[odd]))
        assert mx < 1e-9, f"G-parity fail {mx}"
    W = float(p_cfg @ p_cfg)
    assert W <= 1.0 + 1e-9, f"G-norm fail W={W}"
    pn = p_cfg/np.linalg.norm(p_cfg)
    E_proj = float(pn @ H @ pn)
    assert E_proj >= wH[0] - 1e-10

    v0p = val0(C_p); v0e = val0(C_e)
    D0p = np.outer(v0p, v0p); D0e = np.outer(v0e, v0e)
    CEpe = contact_eri(B_p, B_p, B_e, B_e)
    CEee = contact_eri(B_e, B_e, B_e, B_e)
    def props(vec):
        Tv = vec.reshape(n, n, n)
        d2 = float(np.einsum("abc,aBc,bB->", Tv, Tv, D0e))
        d3 = float(np.einsum("abc,abC,cC->", Tv, Tv, D0e))
        c12 = float(np.einsum("abc,ABc,aAbB->", Tv, Tv, CEpe))
        c13 = float(np.einsum("abc,AbC,aAcC->", Tv, Tv, CEpe))
        pp = float(np.einsum("abc,Abc,aA->", Tv, Tv, D0p))
        ee = float(np.einsum("abc,aBC,bBcC->", Tv, Tv, CEee))
        return dict(pm=(d2+d3+c12+c13)/4, ss=(pp+ee)/2,
                    d2=d2, d3=d3, c12=c12, c13=c13, pp=pp, ee=ee)
    pf = props(fci); pp_ = props(pn)
    print(f"\n=== box {label}: {n}^3 = {dim} ===")
    print(f"E_FCI = {wH[0]:.7f}  (ECG {E_ECG:.7f}; threshold 2xPs = -0.5; "
          f"binding {'YES' if wH[0] < -0.5 else 'NO'} {1000*(-0.5-wH[0]):+.2f} mHa)")
    print(f"1-W = {1.0-W:.3e}   E_proj = {E_proj:.7f}")
    print(f"{'vector':>14} | {'<d+-> /pair':>12} | {'<d_same> /pair':>14}")
    print(f"{'ECG (ref)':>14} | {PM_REF:>12.6e} | {SS_REF:>14.6e}")
    for nm, pr in (("box FCI", pf), ("projected ECG", pp_)):
        print(f"{nm:>14} | {pr['pm']:>12.6e} | {pr['ss']:>14.6e}"
              f"   (pm {100*(pr['pm']/PM_REF-1):+.2f} %, ss {100*(pr['ss']/SS_REF-1):+.2f} %)")
        print(f"{'':>14}   pm orbit {pr['d2']:.3e}/{pr['d3']:.3e}/{pr['c12']:.3e}/{pr['c13']:.3e}"
              f"   pp {pr['pp']:.3e}  ee {pr['ee']:.3e}")

    rows = []
    if sweep:
        orders = {"ecg": np.argsort(-np.abs(p_cfg)), "oracle": np.argsort(-np.abs(fci))}
        print(f"\n--- E(D)/property(D), box {label} (dE mHa vs box FCI; dev % vs ECG ref) ---")
        print(f"{'D':>5} {'sel':>7} | {'dE':>8} | {'pm%':>7} | {'ss%':>8}")
        for D in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096):
            if D >= dim: break
            for name, o in orders.items():
                idx = o[:D]
                w_, u_ = eigh(H[np.ix_(idx, idx)])
                vec = np.zeros(dim); vec[idx] = u_[:, 0]
                pr = props(vec)
                rows.append(dict(D=D, sel=name, E=float(w_[0]), **pr))
                print(f"{D:>5} {name:>7} | {1000*(w_[0]-wH[0]):>8.3f} |"
                      f" {100*(pr['pm']/PM_REF-1):>7.2f} |"
                      f" {100*(pr['ss']/SS_REF-1):>8.2f}")
    return dict(E=wH[0], W=W, E_proj=E_proj, fci=pf, proj=pp_, n=n, sweep=rows)

res = {}
res["s^3"] = run_box("s x s x s", [])
res["full"] = run_box("full (s+p)^3", E_P, sweep=True)

np.savez("data/phase_ps2_box_results.npz",
         summary=json.dumps(res))
print("\nsaved phase_ps2_box_results.npz")
