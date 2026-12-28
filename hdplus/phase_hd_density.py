#!/usr/bin/env python
"""The proton radial density of HD+ — the observable the multicomponent (NEO) community reads.

Rebuilds 4*pi*r^2*rho_p(r), spherically averaged, for
  * the in-box FCI state and the projected ECG state, from the proton density matrices and the
    proton orbital coefficients written by phase_hd_box.py (data/phase_hd_box_results.npz);
  * the exact ECG reference, in closed form: for each pair (m, n) of complex Gaussians the electron
    coordinate integrates out analytically and the proton marginal is a Gaussian of exponent
    alpha_mn = det(M)/M_22 with M = conj(A_m) + A_n (the same Schur complement phase_hd_box.py
    uses for <r_p^2>).
Gates: each curve integrates to 1 and reproduces the stored <r_p^2> (box FCI, projected ECG, ECG
closed form) to 1e-4. Saves data/phase_hd_density_results.npz and the manuscript figure
data/hdplus_proton_radial_density.png (300 dpi). Run from the hdplus/ folder."""
import io
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ECG state (As, cvec, sself, K) — the single source of truth is phase_hd_box.py, exec'd up to the box
src = io.open("phase_hd_box.py").read().split("# ---------------- union basis", 1)[0]
exec(src)

d = np.load("data/phase_hd_box_results.npz", allow_pickle=True)
C_p = d["C_p"]; ao_pow = d["ao_pow"]; ao_exp = d["ao_exp"]; ao_coef = d["ao_coef"]
r2_ref = {"box FCI": float(d["r2_fci"]), "projected ECG": None, "ECG (closed form)": float(d["r2_ecg"])}
# projected-ECG <r^2> from its density matrix and the stored r2_p operator (same route as the box script)
r2_ref["projected ECG"] = float(np.einsum("kl,kl->", d["dmp_ecg"], d["r2_p"]))

# grid to 20 bohr: the most diffuse proton s function (exponent 0.05) still carries ~1e-5 of the
# projected-ECG norm beyond 10 bohr, enough to fail the <r^2> gate at 1e-4
r = np.linspace(0.0, 20.0, 8001)
r2 = r**2

def radial_from_dm(dm_mo):
    """spherically averaged 4*pi*r^2*rho(r) from a proton density matrix in the MO basis"""
    g = C_p @ dm_mo @ C_p.T                          # AO-basis density matrix (nao x nao)
    rho = np.zeros_like(r)
    nz = np.argwhere(np.abs(g) > 1e-14)
    for mu, nu in nz:
        n = ao_pow[mu] + ao_pow[nu]
        if np.any(n % 2):                            # odd total power on any axis: angular average 0
            continue
        ang = 1.0
        for k in n:                                  # <x^k> over the sphere for x = r * cos: k=0 ->1, k=2 -> r^2/3
            if k == 2: ang *= r2/3.0
            elif k != 0: raise ValueError(k)
        rho = rho + g[mu, nu]*ao_coef[mu]*ao_coef[nu]*np.exp(-(ao_exp[mu]+ao_exp[nu])*r2)*ang
    return 4*np.pi*r2*rho

def radial_ecg_closed_form():
    """exact ECG proton marginal: pair sum of Gaussians after analytic integration over the electron"""
    rho = np.zeros_like(r, dtype=complex)
    for m in range(K):
        for n in range(K):
            M = As[m].conj() + As[n]
            M22 = M[1, 1]; alpha = np.linalg.det(M)/M22
            w = cvec[m].conj()*cvec[n]/np.sqrt(sself[m]*sself[n])*(np.pi/M22)**1.5
            rho += w*np.exp(-alpha*r2)
    return 4*np.pi*r2*rho.real

# --- in-box NEO-HF: the self-consistent Hartree product phi_e(i) phi_p(k) in the box's own orbital
# space, i.e. the NEO-HF (mean-field) state of this NEO-FCI space. Alternate the effective one-particle
# problems until the product energy is stationary; the box Hamiltonian H (with mass polarization)
# is the stored one, so this is exactly what a NEO-HF code would return in these orbitals.
H = d["H"]; ne_ = int(d["ne"]); np_ = int(d["npb"])
H4 = H.reshape(ne_, np_, ne_, np_)
a = np.zeros(ne_); a[0] = 1.0; b = np.zeros(np_); b[0] = 1.0
E_hf_prev = np.inf
for it in range(500):
    h_e = np.einsum("k,ikjl,l->ij", b, H4, b); a = np.linalg.eigh(h_e)[1][:, 0]
    h_p = np.einsum("i,ikjl,j->kl", a, H4, a); w_p, u_p = np.linalg.eigh(h_p); b = u_p[:, 0]
    v = np.einsum("i,k->ik", a, b).ravel(); E_hf = float(v @ H @ v)
    if abs(E_hf - E_hf_prev) < 1e-12: break
    E_hf_prev = E_hf
E_FCI = float(d["E_FCI"]); E_proj = float(d["E_proj"]); E_ECG = float(d["E_ECG"])
dmp_hf = np.outer(b, b)
r2_ref["NEO-HF (in-box)"] = float(np.einsum("kl,kl->", dmp_hf, d["r2_p"]))
print(f"in-box NEO-HF converged in {it+1} iterations: E = {E_hf:.8f}  "
      f"({1000*(E_hf-E_FCI):.2f} mHa above box FCI {E_FCI:.8f}; E_proj {E_proj:.8f}; E_ECG {E_ECG:.8f})")
print(f"<r_p^2>: NEO-HF {r2_ref['NEO-HF (in-box)']:.5f} | box FCI {r2_ref['box FCI']:.5f} | "
      f"projected ECG {r2_ref['projected ECG']:.5f} | ECG exact {r2_ref['ECG (closed form)']:.5f}")

curves = {"NEO-HF (in-box)": radial_from_dm(dmp_hf),
          "box FCI": radial_from_dm(d["dmp_fci"]),
          "projected ECG": radial_from_dm(d["dmp_ecg"]),
          "ECG (closed form)": radial_ecg_closed_form()}

print("proton radial density 4*pi*r^2*rho_p(r): normalization and <r_p^2> gates")
for name, y in curves.items():
    norm = np.trapz(y, r); r2m = np.trapz(y*r2, r)
    print(f"  {name:18s} integral {norm:.6f}   <r^2> {r2m:.5f}   (box script {r2_ref[name]:.5f})")
    assert abs(norm - 1.0) < 1e-4, (name, norm)
    assert abs(r2m - r2_ref[name]) < 1e-4, (name, r2m, r2_ref[name])
print("GATES PASS")
rpk = {name: float(r[np.argmax(y)]) for name, y in curves.items()}
print("peak of 4*pi*r^2*rho_p:", {k: round(v, 3) for k, v in rpk.items()})

fig, ax = plt.subplots(figsize=(6.2, 4.0))
ax.plot(r, curves["ECG (closed form)"], "k-", lw=2.0, label="ECG reference (exact, closed form)")
ax.plot(r, curves["projected ECG"], "-", color="tab:orange", lw=1.6, label="projected ECG (in the box)")
ax.plot(r, curves["box FCI"], "--", color="tab:blue", lw=1.6, label="box FCI")
ax.plot(r, curves["NEO-HF (in-box)"], ":", color="tab:gray", lw=1.8, label="NEO-HF (in-box mean field)")
ax.set_xlim(0, 10); ax.set_ylim(bottom=0)        # 10 bohr: the unbound NEO-HF proton peaks near 8 bohr
ax.set_xlabel(r"$r_{pd}$  (bohr)"); ax.set_ylabel(r"$4\pi r^2\,\rho_p(r)$")
ax.legend(frameon=False)
fig.tight_layout()
FIG = "data/hdplus_proton_radial_density.png"
fig.savefig(FIG, dpi=300, bbox_inches="tight")   # manuscript-ready
np.savez("data/phase_hd_density_results.npz", r=r, **{k.replace(" ", "_").replace("(", "").replace(")", "").replace("-", "_"): v for k, v in curves.items()},
         r2=np.array([r2_ref[k] for k in curves]), names=np.array(list(curves)),
         E_hf=E_hf, E_FCI=E_FCI, E_proj=E_proj, E_ECG=E_ECG, hf_a=a, hf_b=b)
import json
json.dump({"E_hf": E_hf, "E_FCI": E_FCI, "E_proj": E_proj, "E_ECG": E_ECG,
           "dE_hf_vs_fci_mHa": 1000*(E_hf-E_FCI), "r2": r2_ref, "r2_exact": r2_ref["ECG (closed form)"],
           "r2_dev_percent": {k: 100*(v/r2_ref["ECG (closed form)"]-1) for k, v in r2_ref.items()},
           "peak_r_bohr": rpk},
          open("data/phase_hd_density_summary.json", "w"), indent=1)
print(f"figure saved: {FIG}; curves saved: data/phase_hd_density_results.npz")
