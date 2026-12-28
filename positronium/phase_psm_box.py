#!/usr/bin/env python
"""Ps- internal-coordinate register box — THE DECISIVE TEST for the Ps2 box design (ii)
(ps2_design.md Phase C): the same construction with TWO pseudo-particle registers, run
first because we hold the reference (K=97 ECG: E = -0.2620050651, contacts in data/psm_contacts.json).
Frame: reference particle = the e+ (m0 = 1); internal coords x1 = r2-r1, x2 = r3-r1
(the two electrons); pseudo-particle masses mu = 1/2 each. Internal Hamiltonian
(Sharkey & Chance Ch. 9 / Chem. Rev. 113, 36 (2013) hierarchy, m0 finite so the
mass-polarization coupling is O(1), NOT a correction):
  H = sum_k [-(1/(2 mu)) lap_k - 1/|x_k|] + 1/|x1-x2| - (1/m0) grad_1 . grad_2
Gates: G-S (typed prim rep vs pyscf); G-D (ip-ovlp antisymmetry); G-1 (single register
= Ps atom, E = -mu/2 = -0.25 exactly); G-quad; G-parity (odd-p ECG amplitudes vanish);
Rayleigh (E_proj >= E_FCI); BINDING (box FCI < -0.25: the 12 mHa second-electron well
is 100 % correlation). ECG projection through the 2-term symmetrizer {I, x1<->x2}.
Property(D): <delta+-> per pair (channels delta(x1), delta(x2)) and <delta--> (contact
ERI between registers) vs the psm_contacts.py values (data/psm_contacts.json)."""
import json
import numpy as np
from scipy.linalg import eigh
from pyscf import gto

MU = 0.5                      # pseudo-particle reduced mass
M0 = 1.0                      # reference-particle mass (e+)
E_ONE_EXACT = -MU/2           # -0.25: one register alone IS the Ps atom
E_ECG = None                  # set from the state json

st = json.load(open("data/psm_state_K97.json"))
K = st["K"]; cvec = np.array(st["c"]); E_ECG = st["E"]
As = []
for m in range(K):
    L = np.zeros((2, 2)); q = 0
    for a in range(2):
        for b in range(a, 2):
            L[b, a] = st["vechL"][m][q]; q += 1
    As.append(L @ L.T)
As = np.stack(As)
GROUP = [np.eye(2), np.array([[0., 1.], [1., 0.]])]     # {I, P23: x1 <-> x2}
sself = np.zeros(K)
for m in range(K):
    for T in GROUP:
        M = As[m] + T.T @ As[m] @ T
        sself[m] += np.pi**3/np.linalg.det(M)**1.5      # harness: symmetrized fn unit norm
REF = json.load(open("data/psm_contacts.json"))

# ---------------- union basis on one fake center (Z = 1 attraction) ----------------
# hydrogenic exponent scale for mu = 1/2 is mu^2 = 0.25; system is diffuse (12 mHa well)
E_S = [round(0.0005*1.85**k, 10) for k in range(26)]
E_P = [0.015, 0.05, 0.175]
union = [[0, [a, 1.0]] for a in E_S] + [[1, [a, 1.0]] for a in E_P]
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
print(f"G-D: max|Dip + Dip'| = {asymD:.3e}")
assert asymD < 1e-10
print("G-D PASS (ip-ovlp antisymmetric)")

# ---------------- species (block-orth + canonical) ----------------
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

# single-register Hamiltonian: -(1/(2 mu)) lap - 1/r  =  T/mu + Vn
H1 = T/MU + Vn
C_s, _ = species(E_S, [], H1)
w1 = eigh(C_s.T @ H1 @ C_s)[0]
print(f"G-1: E(one register, s-only) = {w1[0]:.8f}  vs exact {E_ONE_EXACT} (Ps atom)")
assert w1[0] - E_ONE_EXACT < 5e-5
print("G-1 PASS")

# ---------------- typed blocks, contact machinery (phase_mu_box pattern) ----------------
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

# ---------------- 2-coordinate Isserlis projection through the symmetrizer ----------------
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

def project(B1, B2, n1, n2):
    # Psi = sum_m c_m Yphi_m / ||Yphi_m||; for a group-sum Y (all +1), Y^2 = |G| Y so
    # ||Yphi||^2 = |G| <phi|Y|phi> = |G| sself -> amplitude c_m/sqrt(|G| sself_m)
    t = np.zeros((n1, n2))
    for m in range(K):
        f = cvec[m]/np.sqrt(len(GROUP)*sself[m])
        for TG in GROUP:
            A = TG.T @ As[m] @ TG
            for T1_, (e1_, R1) in B1.items():
                for T2_, (e2_, R2) in B2.items():
                    if any((T1_[ax]+T2_[ax]) % 2 for ax in range(3)): continue
                    M = np.zeros((len(e1_), len(e2_), 2, 2)) + A
                    M[:, :, 0, 0] += e1_[:, None]     # coordinate 1 = register 1
                    M[:, :, 1, 1] += e2_[None, :]     # coordinate 2 = register 2
                    dt = np.linalg.det(M)
                    base = np.pi**3/dt**1.5
                    Minv = np.linalg.inv(M)
                    mom = 1.0
                    for ax in range(3):
                        idx = [0]*T1_[ax] + [1]*T2_[ax]
                        sub = isserlis(Minv, idx)
                        if sub is None: mom = None; break
                        mom = mom*sub
                    if mom is None: continue
                    t += f*np.einsum("ab,au,bw->uw", base*mom, R1, R2, optimize=True)
    return t

# ---------------- box builder ----------------
def run_box(label, p_keys, sweep=False):
    # one-shot screening: each register canonicalized in h1 + J from the OTHER register's
    # bare ground orbital (symmetric registers) so config (0,0) is the Hartree product
    c0 = species(E_S, [], H1)[0][:, 0]
    J = np.einsum("pqrs,rs->pq", eri, np.outer(c0, c0), optimize=True)
    C, meta = species(E_S, p_keys, H1 + J)
    n1 = C.shape[1]
    dim = n1*n1
    h = C.T @ H1 @ C
    G12 = np.einsum("pi,qj,rk,tl,pqrt->ijkl", C, C, C, C, eri, optimize=True)
    Dax = np.stack([C.T @ Dip[ax] @ C for ax in range(3)])
    Ie = np.eye(n1)
    H4 = (h[:, None, :, None]*Ie[None, :, None, :]
          + Ie[:, None, :, None]*h[None, :, None, :]
          + G12.transpose(0, 2, 1, 3))              # + : e- e- REPULSION
    H4 += -(1.0/M0)*np.einsum("xik,xjl->ijkl", Dax, Dax, optimize=True)  # mass polarization
    Hb = H4.reshape(dim, dim)
    asym = float(np.max(np.abs(Hb - Hb.T)))
    print(f"H asymmetry (float accumulation): {asym:.2e}  (symmetrized)")
    assert asym < 1e-3, asym
    Hb = (Hb + Hb.T)/2
    wH, UH = eigh(Hb)
    fci = UH[:, 0]

    B = typed_B(C)
    t = project(B, B, n1, n1)
    p_cfg = t.reshape(dim)
    is_p = (np.array([m_ == "p" for m_ in meta], int)[:, None]
            + np.array([m_ == "p" for m_ in meta], int)[None, :]).reshape(dim)
    odd = is_p % 2 == 1
    if odd.any():
        mx = np.max(np.abs(p_cfg[odd]))
        assert mx < 1e-9, f"G-parity fail {mx}"
    W = float(p_cfg @ p_cfg)
    assert W <= 1.0 + 1e-9, f"G-norm fail W={W}"
    pn = p_cfg/np.linalg.norm(p_cfg)
    E_proj = float(pn @ Hb @ pn)
    assert E_proj >= wH[0] - 1e-10

    v0 = val0(C)
    D0 = np.outer(v0, v0)
    CE = contact_eri(B, B, B, B)
    def props(vec):
        Tv = vec.reshape(n1, n1)
        d1 = float(np.einsum("ik,Ik,iI->", Tv, Tv, D0))     # delta(x1): e+ e-(1)
        d2 = float(np.einsum("ik,iK,kK->", Tv, Tv, D0))     # delta(x2): e+ e-(2)
        dmm = float(np.einsum("ik,IK,iIkK->", Tv, Tv, CE))  # delta(x1-x2): e- e-
        return dict(pm=(d1+d2)/2, d1=d1, d2=d2, mm=dmm)
    pf = props(fci); pp = props(pn)
    print(f"\n=== box {label}: {n1} x {n1} = {dim} ===")
    print(f"E_FCI = {wH[0]:.7f}  (ECG {E_ECG:.7f}; threshold Ps+e- = -0.25; "
          f"binding {'YES' if wH[0] < -0.25 else 'NO'} {1000*(-0.25-wH[0]):+.2f} mHa)")
    print(f"1-W = {1.0-W:.3e}   E_proj = {E_proj:.7f}")
    print(f"{'vector':>14} | {'<d+-> /pair':>12} | {'<d-->':>10}")
    print(f"{'ECG (ref)':>14} | {REF['delta_pm_per_pair']:>12.6e} | {REF['delta_mm']:>10.4e}")
    for nm, pr in (("box FCI", pf), ("projected ECG", pp)):
        print(f"{nm:>14} | {pr['pm']:>12.6e} | {pr['mm']:>10.4e}"
              f"   (pm {100*(pr['pm']/REF['delta_pm_per_pair']-1):+.2f} %, "
              f"mm {100*(pr['mm']/REF['delta_mm']-1):+.2f} %)")

    rows = []
    if sweep:
        orders = {"ecg": np.argsort(-np.abs(p_cfg)), "oracle": np.argsort(-np.abs(fci))}
        print(f"\n--- E(D)/property(D), box {label} (dE mHa vs box FCI; dev % vs ECG ref) ---")
        print(f"{'D':>4} {'sel':>7} | {'dE':>8} | {'pm%':>7} | {'mm%':>8}")
        for D in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512):
            if D >= dim: break
            for name, o in orders.items():
                idx = o[:D]
                w_, u_ = eigh(Hb[np.ix_(idx, idx)])
                vec = np.zeros(dim); vec[idx] = u_[:, 0]
                pr = props(vec)
                rows.append(dict(D=D, sel=name, E=float(w_[0]), **pr))
                print(f"{D:>4} {name:>7} | {1000*(w_[0]-wH[0]):>8.3f} |"
                      f" {100*(pr['pm']/REF['delta_pm_per_pair']-1):>7.2f} |"
                      f" {100*(pr['mm']/REF['delta_mm']-1):>8.2f}")
    return dict(E=wH[0], W=W, E_proj=E_proj, fci=pf, proj=pp, n=n1, sweep=rows)

res = {}
res["s x s"] = run_box("s x s", [])
res["full"] = run_box("full (s+p x s+p)", E_P, sweep=True)

np.savez("data/phase_psm_box_results.npz",
         summary=json.dumps(res))
print("\nsaved phase_psm_box_results.npz")
