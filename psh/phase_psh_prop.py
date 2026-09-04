#!/usr/bin/env python
"""Orbital-side contact matrix elements + the PROPERTY ANATOMY of PsH.
Builds on phase_psh1c (exec up to and including its FCI + projection). Operators in the product
space |i j k>:
  one-body: delta(r_e at origin) (only s-orbitals contribute), delta(r_pos at origin)
  two-body: delta(r_e - r_pos) and delta(r_e1 - r_e2) as 4-Gaussian contact ERIs, typed-block
            vectorized (per-axis Gaussian moments up to x^8 for d x d pairs)
Gates: (G-quad) contact-ERI closed form vs numeric quadrature on sample primitive quadruples;
positivity; and the anatomy itself — the projected-ECG vector's <delta> must approach the ECG-side
truths (psh_contact_operators.py: eN_total 0.29797015, pN 0.00134922, eP_total 0.04172880,
ee 0.00388392) as the box grows.
"""
import io
import numpy as np

src = io.open("phase_psh1c.py").read()
src = src.split("fci = UH[:, 0]", 1)[0]
exec(src)                     # H, wH, UH, p_cfg, ne, npb, dim, B_e, B_p, TYPES, prim_rep, ...
fci = UH[:, 0]

ECG_TRUTH = {"eN": 0.29797015, "pN": 0.00134922, "eP": 0.04172880, "ee": 0.00388392}

# ---------- one-body: orbital values at the origin ----------
def val0(C):
    v = np.zeros(C.shape[1])
    for ao in range(nao):
        col = C[ao, :]
        if not np.any(np.abs(col) > 1e-14): continue
        for pw, a_, c_ in prim_rep[ao]:
            if pw == (0, 0, 0):
                v += c_*col
    return v
v0_e = val0(C_e); v0_p = val0(C_p)
D_e = np.outer(v0_e, v0_e); D_p = np.outer(v0_p, v0_p)

# ---------- two-body contact ERIs, typed-block vectorized ----------
def dfact(n):                       # (n-1)!! for even n>=0 -> moment x^n: (n-1)!!/(2p)^(n/2)
    r = 1
    for k_ in range(n - 1, 0, -2): r *= k_
    return r
def mom(n_, p_):
    if n_ % 2 == 1: return 0.0
    return dfact(n_)/(2*p_)**(n_//2)

def contact_eri(Ba, Bb, Bc, Bd):
    """T[u,u2,w,w2] = int phi_u phi_u2 chi_w chi_w2 d3r over typed prim blocks."""
    def odim(B): return next(iter(B.values()))[1].shape[1]
    T = np.zeros((odim(Ba), odim(Bb), odim(Bc), odim(Bd)))
    for T1, (e1, R1) in Ba.items():
        for T2, (e2, R2) in Bb.items():
            for T3, (e3, R3) in Bc.items():
                for T4, (e4, R4) in Bd.items():
                    pw = [T1[ax] + T2[ax] + T3[ax] + T4[ax] for ax in range(3)]
                    if any(p_ % 2 for p_ in pw): continue
                    P4 = (e1[:, None, None, None] + e2[None, :, None, None]
                          + e3[None, None, :, None] + e4[None, None, None, :])
                    V = (np.pi/P4)**1.5
                    for ax in range(3):
                        n_ = pw[ax]
                        if n_: V = V*dfact(n_)/(2*P4)**(n_//2)
                    T += np.einsum("abcd,au,bv,cw,dx->uvwx", V, R1, R2, R3, R4, optimize=True)
    return T

CE_ep = contact_eri(B_e, B_e, B_p, B_p)      # indices [u,u2,w,w2]: electron pair, positron pair
CE_ee = contact_eri(B_e, B_e, B_e, B_e)

# G-quad: closed form vs numeric quadrature for two primitive quadruples (s^4 and p-pair x s^2)
from scipy import integrate
def quad_check(exps, pws):
    p_ = sum(exps)
    ana = (np.pi/p_)**1.5
    for ax in range(3):
        n_ = sum(pw[ax] for pw in pws)
        ana *= mom(n_, p_) if n_ else 1.0
    # numeric: product of 3 1-D integrals
    num = 1.0
    for ax in range(3):
        n_ = sum(pw[ax] for pw in pws)
        f = lambda x, n=n_: x**n*np.exp(-p_*x*x)
        num *= integrate.quad(f, -30, 30, limit=200)[0]
    return ana, num
for exps, pws in [([1.3, 0.7, 2.1, 0.4], [(0,0,0)]*4),
                  ([1.3, 0.7, 2.1, 0.4], [(1,0,0), (1,0,0), (0,0,0), (0,0,0)]),
                  ([0.9, 0.5, 1.1, 0.8], [(2,0,0), (2,0,0), (0,0,0), (0,0,0)])]:
    ana, num = quad_check(exps, pws)
    assert abs(ana - num) < 1e-10*max(1, abs(ana)), (ana, num)
print("G-quad PASS (contact-ERI closed form vs numeric quadrature)")

# ---------- expectation values on a product-space vector ----------
def props(vec):
    T = vec.reshape(ne, ne, npb)
    eN = (np.einsum("ijk,Ijk,iI->", T, T, D_e) + np.einsum("ijk,iJk,jJ->", T, T, D_e))
    pN = np.einsum("ijk,ijK,kK->", T, T, D_p)
    eP = (np.einsum("ijk,IjK,iIkK->", T, T, CE_ep) + np.einsum("ijk,iJK,jJkK->", T, T, CE_ep))
    ee = np.einsum("ijk,IJk,iIjJ->", T, T, CE_ee)
    return dict(eN=eN, pN=pN, eP=eP, ee=ee)

pn = p_cfg/np.linalg.norm(p_cfg)
rows = {"in-box FCI (s+p+d, dim 8800)": props(fci),
        "projected ECG (normalized)":   props(pn)}
print(f"\n=== contact densities in the 1c box vs ECG truth ===")
print(f"{'vector':>30} | {'eN(tot)':>10} | {'pN':>10} | {'eP(tot)':>10} | {'ee':>10}")
print(f"{'ECG K=128 truth':>30} | {ECG_TRUTH['eN']:>10.6f} | {ECG_TRUTH['pN']:>10.6f} | "
      f"{ECG_TRUTH['eP']:>10.6f} | {ECG_TRUTH['ee']:>10.6f}")
for name, pr in rows.items():
    assert all(v > 0 for v in pr.values()), "positivity gate"
    print(f"{name:>30} | {pr['eN']:>10.6f} | {pr['pN']:>10.6f} | {pr['eP']:>10.6f} | {pr['ee']:>10.6f}")

# ---------- property(D): do the selectors fork on properties? ----------
orders = {
    "ecg":    np.argsort(-np.abs(p_cfg)),
    "oracle": np.argsort(-np.abs(fci)),
}
from scipy.linalg import eigh as _eigh
print(f"\n=== property(D) in the 1c box (subspace ground vector; E dE in mHa vs box FCI) ===")
print(f"{'D':>5} {'sel':>7} | {'dE':>8} | {'eN':>10} | {'pN':>10} | {'eP':>10} | {'ee':>10}")
for D in (64, 128, 256, 512, 1024):
    for name, o in orders.items():
        idx = o[:D]
        w_, u_ = _eigh(H[np.ix_(idx, idx)])
        vec = np.zeros(dim); vec[idx] = u_[:, 0]
        pr = props(vec)
        print(f"{D:>5} {name:>7} | {1000*(w_[0]-wH[0]):>8.2f} | {pr['eN']:>10.6f} | "
              f"{pr['pN']:>10.6f} | {pr['eP']:>10.6f} | {pr['ee']:>10.6f}")
np.savez("data/phase_psh_prop_results.npz",
         D_e=D_e, D_p=D_p, CE_ep=CE_ep, CE_ee=CE_ee, fci_props=np.array(
             [rows["in-box FCI (s+p+d, dim 8800)"][k] for k in ("eN", "pN", "eP", "ee")]))
print("\nsaved phase_psh_prop_results.npz")
