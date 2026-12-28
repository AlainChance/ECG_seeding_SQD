#!/usr/bin/env python
"""Independent re-verification of every reference energy in Table 1 from the deposited wavefunction
parameters alone (no optimizer, no Julia): rebuild the ECG Hamiltonian and overlap matrices in
closed form, then reproduce E as the Rayleigh quotient of the deposited coefficients AND as the
lowest generalized eigenvalue.

Internal coordinates x_k = r_{k+1} - r_1 (particle 1 = reference; masses m_0, m_1..m_n; charges
q_0, q_1..q_n). Basis function phi_k = exp[-x'(A_k (x) I_3) x], A_k = L_k L_k' (real, L = 0 states) or
L_k L_k' + i B_k (complex, HD+). Symmetry projector Y = sum_g s_g P_g acts on the coordinates as
x -> T_g x, i.e. A -> T_g' A T_g. With M = conj(A_k) + T_g' A_l T_g (n x n):
  S      = (pi^n / det M)^{3/2}
  T      = 6 tr(Lambda conj(A_k) M^-1 T_g' A_l T_g) S,   Lambda_ii = 1/(2 mu_i), Lambda_ij = 1/(2 m_0)
  1/r_ij = (2/sqrt(pi)) (J M^-1 J')^{-1/2} S,           J = e_i (pair with the reference) or e_i - e_j
(Kinghorn 1996; Bubin, Pavanello, Tung, Sharkey & Adamowicz, Chem. Rev. 113, 36 (2013)). Each
symmetrized function Y phi_k has unit norm, the convention of every script of this repository, so the
deposited c is used as is.
Gates per system: |E_Rayleigh - E_deposit| < 1e-8 Ha, |E_eig - E_deposit| < 1e-8 Ha, |c'Sc - 1| < 1e-8.
Run from the repository root."""
import json
import numpy as np
from scipy.linalg import eigh

INF = 1e30

def vech_to_L(v, n):
    L = np.zeros((n, n)); q = 0
    for a in range(n):
        for b in range(a, n):
            L[b, a] = v[q]; q += 1
    return L

def swap_T(n, a, b):
    """coordinate map for the transposition of particles a<->b (1-based, 1 = reference)."""
    T = np.eye(n)
    if a == 1 or b == 1:
        j = (b if a == 1 else a) - 2
        T[:, j] -= 1.0; T[j, j] = -1.0
        return T
    T[[a - 2, b - 2]] = T[[b - 2, a - 2]]
    return T

def group_from_generators(n, gens, coeffs):
    """expand (1 + s1 g1)(1 + s2 g2)... into (T, sign) terms; gens = list of (T, s)."""
    terms = [(np.eye(n), 1.0)]
    for T, s in gens:
        terms = terms + [(Tt @ T, ct*s) for Tt, ct in terms]
    return terms

SYSTEMS = {
    "PsH": dict(file="psh/data/psh_state_K200.json", n=3,
                masses=(INF, 1.0, 1.0, 1.0), charges=(1.0, -1.0, -1.0, 1.0),
                proj=lambda n: [(np.eye(n), 1.0), (swap_T(n, 2, 3), 1.0)],       # 1 + P12 (electrons = coords 1,2)
                E="E", ref=-0.7891967),
    "4He-mue": dict(file="muonic/data/mu_state_K70.json", n=2,
                    masses=(7294.29954142, 206.768283, 1.0), charges=(2.0, -1.0, -1.0),
                    proj=lambda n: [(np.eye(n), 1.0)], E="E", ref=-402.637302650),
    "4He-mue inf": dict(file="muonic/data/mu_state_inf_K70.json", n=2,
                        masses=(INF, 206.768283, 1.0), charges=(2.0, -1.0, -1.0),
                        proj=lambda n: [(np.eye(n), 1.0)], E="E", ref=None),
    "9Be-mue": dict(file="muonic/data/be9_state_K73.json", n=2,
                    masses=(16424.2055204, 206.768283, 1.0), charges=(4.0, -1.0, -1.0),
                    proj=lambda n: [(np.eye(n), 1.0)], E="E", ref=-1638.080534553),
    "9Be-mue inf": dict(file="muonic/data/be9_state_inf_K73.json", n=2,
                        masses=(INF, 206.768283, 1.0), charges=(4.0, -1.0, -1.0),
                        proj=lambda n: [(np.eye(n), 1.0)], E="E", ref=-1658.646346288),
    "Ps2": dict(file="positronium/data/ps2_state_K161.json", n=3,
                masses=(1.0, 1.0, 1.0, 1.0), charges=(1.0, 1.0, -1.0, -1.0),
                # (1+P12)(1+P34)(1+P13P24): particles 1,2 = e+, 3,4 = e-
                proj=lambda n: group_from_generators(n, [(swap_T(n, 1, 2), 1.0), (swap_T(n, 3, 4), 1.0),
                                                         (swap_T(n, 1, 3) @ swap_T(n, 2, 4), 1.0)], None),
                E="E", ref=-0.516003790316),
    "Ps-": dict(file="positronium/data/psm_state_K97.json", n=2,
                masses=(1.0, 1.0, 1.0), charges=(1.0, -1.0, -1.0),
                proj=lambda n: [(np.eye(n), 1.0), (swap_T(n, 2, 3), 1.0)], E="E", ref=-0.2620050702330),
    # HD+ ref: Frolov, arXiv:2001.10649, Table I, corrected to these masses
    "HD+": dict(file="hdplus/data/hd_state_K141.json", n=2,
                masses=(3670.4829652, 1836.15267261, 1.0), charges=(1.0, 1.0, -1.0),
                proj=lambda n: [(np.eye(n), 1.0)], E="E", ref=-0.597897968609, complex=True),
}

def load_state(spec):
    d = json.load(open(spec["file"]))
    n = spec["n"]; K = d["K"]
    if spec.get("complex"):
        rows = np.array(d["NonlinParam"]); As = []
        for r in rows:
            L = vech_to_L(r[:n*(n+1)//2], n)
            Bv = r[n*(n+1)//2:]; B = np.zeros((n, n)); q = 0
            for a in range(n):
                for b in range(a, n):
                    B[b, a] = Bv[q]; B[a, b] = Bv[q]; q += 1
            As.append(L @ L.T + 1j*B)
        c = np.array(d["c_re"]) + 1j*np.array(d["c_im"])
    else:
        As = [ (lambda L: L @ L.T)(vech_to_L(np.array(v), n)) for v in d["vechL"] ]
        c = np.array(d["c"], dtype=float)
    return np.stack(As), c, d

def lambda_matrix(masses, n):
    m0 = masses[0]; Lam = np.zeros((n, n))
    for i in range(n):
        mi = masses[i + 1]
        mu = mi if m0 >= 1e20 else m0*mi/(m0 + mi)
        Lam[i, i] = 1.0/(2*mu)
    if m0 < 1e20:
        off = 1.0/(2*m0)
        for i in range(n):
            for j in range(n):
                if i != j: Lam[i, j] = off
    return Lam

def pair_rows(n):
    """(J row, charge product index pairs): particle 0 (reference) with i, and i with j."""
    rows = []
    for i in range(n):
        e = np.zeros(n); e[i] = 1.0; rows.append((e, (0, i + 1)))
    for i in range(n):
        for j in range(i + 1, n):
            e = np.zeros(n); e[i] = -1.0; e[j] = 1.0; rows.append((e, (i + 1, j + 1)))
    return rows

def build_HS(As, spec):
    n = spec["n"]; K = len(As)
    Lam = lambda_matrix(spec["masses"], n)
    q = spec["charges"]
    rows = pair_rows(n)
    terms = spec["proj"](n)
    S = np.zeros((K, K), complex); H = np.zeros((K, K), complex)
    for T, s in terms:
        TA = np.einsum("ab,kbc,cd->kad", T.T, As, T)              # T' A_l T for all l
        for k in range(K):
            Ak = As[k].conj()
            M = Ak[None, :, :] + TA                               # (K, n, n)
            det = np.linalg.det(M)
            Sk = np.pi**(1.5*n)*np.exp(-1.5*np.log(det))
            Minv = np.linalg.inv(M)
            # kinetic: 6 tr(Lambda Ak M^-1 TA_l)
            kin = 6.0*np.einsum("ab,bc,kcd,kda->k", Lam, Ak, Minv, TA)
            pot = np.zeros(K, complex)
            for J, (a, b) in rows:
                pot += q[a]*q[b]*(2/np.sqrt(np.pi))*np.einsum("a,kab,b->k", J, Minv, J)**(-0.5)
            S[k, :] += s*Sk
            H[k, :] += s*Sk*(kin + pot)
    return H, S

def verify(name, spec):
    As, c, d = load_state(spec)
    H, S = build_HS(As, spec)
    diag = np.real(np.diag(S)); nn = np.sqrt(np.outer(diag, diag))      # unit norm including the symmetry projector
    Hn = H/nn; Sn = S/nn
    Hn = (Hn + Hn.conj().T)/2; Sn = (Sn + Sn.conj().T)/2
    w, v = eigh(Hn, Sn)
    # one inverse-iteration step: the Rayleigh quotient removes the rounding of eigh when max|H| >> |E|
    x = np.linalg.solve(Hn - (w[0] - 1e-9*abs(w[0]))*Sn, Sn @ v[:, 0])
    w[0] = np.real(x.conj() @ Hn @ x)/np.real(x.conj() @ Sn @ x)
    E_dep = float(d[spec["E"]])
    nrm = float(np.real(c.conj() @ Sn @ c)); E_ray = float(np.real(c.conj() @ Hn @ c))/nrm
    ok = abs(E_ray - E_dep) < 1e-8 and abs(w[0] - E_dep) < 1e-8 and abs(nrm - 1) < 1e-8
    print(f"{name:12s} K={len(c):3d}  E_deposit {E_dep:.10f}  E_eig {w[0]:.10f} (|dE| {abs(w[0]-E_dep):.1e})  "
          f"E_Rayleigh {E_ray:.10f} (|dE| {abs(E_ray-E_dep):.1e}, c'Sc {nrm:.8f})  "
          f"{'PASS' if ok else 'FAIL'}" + (f"   lit {spec['ref']}" if spec["ref"] else ""))
    return ok

if __name__ == "__main__":
    import sys
    names = sys.argv[1:] or list(SYSTEMS)
    allok = True
    for name in names:
        allok &= verify(name, SYSTEMS[name])
    print("ALL PASS" if allok else "SOME FAILED")
