#!/usr/bin/env python
"""State identity as an observable: E(D) and <S^2>(D) for three subspace constructions.
System: N atom, cc-pVDZ, M_S = 1/2 sector (4 alpha, 3 beta) — the ground state is the
4S quartet (<S^2> = 3.75 exactly), with doublet states in the same M_S sector for the
subspace minimum to drift toward.
Constructions, swept over D (dets ranked by |FCI amplitude|,
ties by index):
  naive      : top-D determinants, diagonalize H            -> E, <S^2> of ground vector
  completed  : close the set under same-spatial-occupancy spin reassignment (makes the
               quartet CSFs REPRESENTABLE in the span), rediagonalize
  adapted    : project S^2 = 3.75 within the (completed) span, minimize H there
               (representable -> PRODUCED, by construction)
Gates: full-space FCI E = -54.480115 / <S^2> = 3.75; E_adapted(D) >= E_naive(D) in the
same span; monotonicity in D. Output: table + spin_adaptation_demo.png +
spin_adaptation_demo_results.npz."""
import itertools

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pyscf import gto, scf, ao2mo, fci
from pyscf.fci import cistring, spin_op, direct_spin1

mol = gto.M(atom="N 0 0 0", basis="cc-pvdz", spin=3, verbose=0,
            symmetry="SO3")                      # fixes the orientation of the degenerate p and d orbitals
mf = scf.ROHF(mol).run()
norb = mf.mo_coeff.shape[1]
nelec = (4, 3)                                   # M_S = 1/2
h1e = mf.mo_coeff.T @ mf.get_hcore() @ mf.mo_coeff
eri = ao2mo.kernel(mol, mf.mo_coeff)
ecore = mol.energy_nuc()
cis = fci.direct_spin1.FCISolver(mol)
E_FCI, ci = cis.kernel(h1e, eri, norb, nelec, ecore=ecore)
ss_full = spin_op.spin_square0(ci, norb, nelec)[0]
print(f"FCI: E = {E_FCI:.6f} (anchor -54.480115)   <S^2> = {ss_full:.6f} (exact 3.75)")
assert abs(E_FCI - (-54.480115)) < 5e-4
assert abs(ss_full - 3.75) < 1e-8
print("GATE full-space PASS")

na, nb = ci.shape
h2e = direct_spin1.absorb_h1e(h1e, eri, norb, nelec, 0.5)
stra = cistring.make_strings(range(norb), nelec[0])
strb = cistring.make_strings(range(norb), nelec[1])

def unit(ia, ib):
    v = np.zeros((na, nb)); v[ia, ib] = 1.0
    return v

def complete(dets):
    """close under same-spatial-occupancy spin reassignment (M_S preserved)."""
    out = set(dets)
    for (ia, ib) in dets:
        a, b = int(stra[ia]), int(strb[ib])
        docc = a & b
        socc = a ^ b
        sos = [k for k in range(norb) if (socc >> k) & 1]
        n_alpha_s = nelec[0] - bin(docc).count("1")
        for pick in itertools.combinations(sos, n_alpha_s):
            aa = docc
            for k in pick: aa |= (1 << k)
            bb = docc | (socc & ~aa)
            ja = cistring.str2addr(norb, nelec[0], aa)
            jb = cistring.str2addr(norb, nelec[1], bb)
            out.add((int(ja), int(jb)))
    return sorted(out)

def build_sub(dets):
    Dn = len(dets)
    units = [unit(ia, ib) for (ia, ib) in dets]
    Hcols = [direct_spin1.contract_2e(h2e, u, norb, nelec) for u in units]
    Scols = [spin_op.contract_ss(u, norb, nelec) for u in units]
    Hs = np.array([[float(np.sum(units[i]*Hcols[j])) for j in range(Dn)] for i in range(Dn)])
    S2 = np.array([[float(np.sum(units[i]*Scols[j])) for j in range(Dn)] for i in range(Dn)])
    Hs = (Hs + Hs.T)/2 + ecore*np.eye(Dn)
    S2 = (S2 + S2.T)/2
    return Hs, S2

def ground(Hs, S2):
    w, u = np.linalg.eigh(Hs)
    v = u[:, 0]
    return float(w[0]), float(v @ S2 @ v)

def adapted(Hs, S2):
    w2, u2 = np.linalg.eigh(S2)
    keep = np.abs(w2 - 3.75) < 1e-6
    if not keep.any():
        return None, None
    X = u2[:, keep]
    w, u = np.linalg.eigh(X.T @ Hs @ X)
    v = X @ u[:, 0]
    return float(w[0]), float(v @ S2 @ v)

# equal amplitudes (determinants related by a rotation) are ordered by their index, so that every run selects the same sets
order = np.lexsort((np.arange(ci.size), -np.round(np.abs(ci).ravel(), 7)))
rows = []
print(f"\n{'D':>4} | {'E naive':>11} {'<S2>':>6} | {'E compl':>11} {'<S2>':>6} {'Dc':>4} |"
      f" {'E adapted':>11} {'<S2>':>6}")
prev = {}
for D in (4, 8, 16, 32, 64, 128, 256):
    idx = order[:D]
    dets = [(int(k // nb), int(k % nb)) for k in idx]
    Hs, S2 = build_sub(dets)
    En, ssn = ground(Hs, S2)
    detc = complete(dets)
    Hc, S2c = build_sub(detc)
    Ec, ssc = ground(Hc, S2c)
    Ea, ssa = adapted(Hc, S2c)
    assert Ea is None or Ea >= Ec - 1e-10          # projection can only raise the minimum
    if "En" in prev:
        assert En <= prev["En"] + 1e-10 and Ec <= prev["Ec"] + 1e-10
    prev = {"En": En, "Ec": Ec}
    rows.append((D, En, ssn, Ec, ssc, len(detc), Ea, ssa))
    print(f"{D:>4} | {En:>11.6f} {ssn:>6.3f} | {Ec:>11.6f} {ssc:>6.3f} {len(detc):>4} |"
          f" {Ea if Ea is not None else float('nan'):>11.6f} {ssa if ssa is not None else float('nan'):>6.3f}")

print("GATES sweep PASS (adapted >= completed in span; E monotone in D)")

r = np.array([[a if a is not None else np.nan for a in row] for row in rows])
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.5, 6), sharex=True)
ax1.plot(r[:, 0], 1000*(r[:, 1]-E_FCI), "o-", label="naive")
ax1.plot(r[:, 0], 1000*(r[:, 3]-E_FCI), "s-", label="spin-completed")
ax1.plot(r[:, 0], 1000*(r[:, 6]-E_FCI), "^-", label="spin-adapted")
ax1.set_xscale("log"); ax1.set_yscale("log")
ax1.set_ylabel(r"$E(D) - E_{\mathrm{FCI}}$  (mHa)"); ax1.legend()
ax2.axhline(3.75, color="k", lw=0.8, ls="--", label=r"exact $^{4}S$ (3.75)")
ax2.plot(r[:, 0], r[:, 2], "o-", label="naive")
ax2.plot(r[:, 0], r[:, 4], "s-", label="spin-completed")
ax2.plot(r[:, 0], r[:, 7], "^-", label="spin-adapted")
ax2.set_xscale("log")
ax2.set_xlabel("subspace dimension D"); ax2.set_ylabel(r"$\langle S^2 \rangle(D)$"); ax2.legend()
fig.tight_layout()
fig.savefig("data/spin_adaptation_demo.png", dpi=300, bbox_inches="tight")   # manuscript-ready
np.savez("data/spin_adaptation_demo_results.npz",
         rows=r, E_FCI=E_FCI)
print("saved spin_adaptation_demo.png + spin_adaptation_demo_results.npz")
