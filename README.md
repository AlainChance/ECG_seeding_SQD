# ECG_seeding_SQD

**Explicitly Correlated Wavefunctions as Classical Seeds and Property References for Sample-Based Quantum Diagonalization beyond the Born–Oppenheimer Approximation**

📄 **Full paper:** [docs/ECG_Seeding_SQD.pdf](docs/ECG_Seeding_SQD.pdf)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22303449.svg)](https://doi.org/10.5281/zenodo.22303449)

`ECG_seeding_SQD` is the reproduction package for the paper above. Every result
downstream of the explicitly correlated Gaussian (ECG) wavefunctions is reproducible
from this package: the orbital-product boxes, the exact ECG projections, the
sample-based quantum diagonalization (SQD) runs (Aer simulator and IBM hardware
retrieval/post-processing), the property sweeps, the symmetrized contact-density
machinery, and the hyperfine assembly. The ECG wavefunctions themselves ship as
**data** (nonlinear basis parameters, linear coefficients, energies)
in each folder's `data/` directory. The variational program that produced them is not
part of this package. One input is not included: the published D₃⁺ wavefunction (§3.6) is not
redistributed (see `d3plus/README.md`).

> **The self-explanatory route through the package is the seven Jupyter notebooks in
> `notebooks/`** — each carries the narrative of its manuscript section alongside the
> runnable scripts and shipped data.

---

## Map to the manuscript

| folder | manuscript | contents |
|---|---|---|
| `notebooks/` | §2.1 | `psh2.ipynb` (§3.1.1–3.1.4, §3.1.6: PsH anatomy, seeding, Aer, hardware, size-matched control), `HDplus.ipynb` (§3.1.5: HD⁺ box, Aer, hardware, in-box NEO-HF and proton densities — Figure 1, Table 3 — and the measured fork), `muonic.ipynb` (§3.2–3.4), `positronium.ipynb` (§2.2, §3.5), `d3plus.ipynb` (§3.6, Figure 2), `nitrogen.ipynb` (§3.7, Figure 3), `spin.ipynb` (§3.8, Figure 4) |
| `docs/` | — | the manuscript source (`ECG_seeding_sqd.tex`), its PDF, and `figures/` (the four manuscript figures as produced by the notebooks) |
| `psh/` | §2.2, §3.1 | PsH reference contacts, the box ladder and the exact ECG projections, contact operators, SQD on Aer, analysis of the archived hardware samples (`phase_psh2_qpu_archived.py`), gated QPU submission, job retrieval, and the size-matched control for reference augmentation (`phase_psh_topD_matched.py`) |
| `muonic/` | §3.2–3.4 | ⁴He-μe and ⁹Be-μe boxes vs the ∞-mass twins, contact machinery for all states, hyperfine assembly with Earwood-row calibration gates |
| `positronium/` | §2.2, §3.5 | Ps₂ (8-term) and Ps⁻ (2-term) symmetrized annihilation contacts; the internal-coordinate register boxes — Ps⁻ decisive test and the Ps₂ three-register box with the fork sweep |
| `hdplus/` | §3.1.5 | HD⁺ electron⊗proton box with mass polarization, reference contacts, SQD on Aer, property(D) sweep, analysis of the archived hardware samples (`phase_hd_qpu_archived.py`), gated QPU submission, and the in-box NEO-HF product with the proton radial densities of every box state (`phase_hd_density.py`, Figure 1 / Table 3) |
| `d3plus/` | §3.6 | D₃⁺ structural-property cut test and the closed-form D–D pair-distance distribution (`d3_pair_distribution.py`, Figure 2) on the published 400-function wavefunction of Lang *et al.* (reference data **not redistributed** — see `d3plus/README.md`; our derived curves ship in `d3plus/data/`) |
| `nitrogen/` | §3.7 | ECG-seeded selection on the nitrogen atom: four ECG states with 32 to 56 functions, copied from the public [ECG V2 reproducibility deposits](https://doi.org/10.5281/zenodo.25669716), their Monte Carlo projection onto the box (`nitrogen_projection.py`, `nitrogen_ranking.py`; see `nitrogen/README.md`), its result (ECG and exact amplitudes on 2,000 determinants, Figure 3) + the E(D)/sampling study in `nitrogen.ipynb` |
| `spin/` | §3.8 | state-identity demonstration: E(D) and ⟨S²⟩(D) for three subspace constructions (Figure 4) |
| `verify_reference_energies.py` | §2.2, §6 | stand-alone closed-form rebuild of the ECG Hamiltonian and overlap matrices from the deposited parameters; reproduces every Table 1 energy (see below) |

---

## Environment

Tested with Python 3.13.11 and the pinned versions in `requirements.txt`
(pyscf 2.12.1, qiskit 2.5.0, qiskit-aer 0.17.2, qiskit-ibm-runtime 0.48.0,
numpy 2.3.0, scipy 1.17.1, matplotlib 3.11.1). No GPU required, with one exception: `nitrogen/nitrogen_projection.py`
needs PyTorch (tested with 2.10.0) and is practical only on a GPU. No notebook runs it.

```bash
pip install -r requirements.txt
```

---

## Quick start

**Notebooks** (the recommended route) are launched with Jupyter started **in
`notebooks/`**; each notebook chdirs to its section folder (`../psh`, `../hdplus`,
`../muonic`, `../positronium`, `../d3plus`, `../nitrogen`, `../spin`):

```bash
cd notebooks && jupyter lab
```

`d3plus.ipynb` needs the non-redistributed Lang reference data (see
`d3plus/README.md`; point the `D3_LANG_REF` environment variable at your local copy),
and `positronium.ipynb`'s Ps₂ box cell takes about ten minutes. **Notebooks ship executed** —
their outputs are the manuscript's run of the shipped scripts and data, so the package can
be read without running anything; re-executing a notebook regenerates every number and
figure of its section.

**Scripts are run from their own folder** — all paths are relative to it:

```bash
cd psh && python psh_contacts.py && python phase_psh_boxes.py   # reference contacts, the five smaller boxes
cd psh && python phase_psh1c.py        # largest box + ECG projection (rewrites data/phase_psh1c_results.npz)
cd psh && python phase_psh_prop.py     # contact operators, both sides
cd positronium && python ps2_contacts.py && python psm_contacts.py
cd positronium && python phase_psm_box.py && python phase_ps2_box.py   # §3.5 boxes (~15 min for Ps₂)
cd muonic && python he4_inf_contacts.py && python mu_contacts.py && python phase_mu_box.py
cd muonic && python be9_inf_contacts.py && python phase_be9_box.py && python be9_hyperfine.py
cd hdplus && python hd_contacts.py && python phase_hd_box.py && python phase_hd_propD.py
cd hdplus && python phase_hd_density.py    # in-box NEO-HF + proton radial densities (Figure 1, Table 3)
export D3_LANG_REF=/path/to/lang_ref        # Lang et al. reference data, not redistributed
cd d3plus && python d3_cut_props.py && python d3_pair_distribution.py   # §3.6 cut test + Figure 2 (~8 min)
cd spin && python spin_adaptation_demo.py
cd nitrogen && for k in 32 40 48 56; do python nitrogen_projection.py $k; done && python nitrogen_ranking.py   # §3.7 projections (GPU, ~20 min per state)
cd psh && python phase_psh2_sqd_aer.py      # SQD on the Aer simulator
cd psh && python phase_psh2_qpu_archived.py && python phase_psh_topD_matched.py   # archived hardware samples, size-matched control
cd hdplus && python phase_hd_sqd_aer.py && python phase_hd_qpu_archived.py
```

Every script carries its own numerical gates (assertions against the shipped references)
and fails loudly if they are not met. Deterministic outputs land in `data/` next to the
shipped copies.

---

## The hardware legs

The archived IBM Quantum results ship in `data/` (`phase_psh2_qpu_results.npz`,
`phase_hd_qpu_results.npz`, with job records `psh2_qpu_job.json` / `hd_qpu_job.json`).
`phase_psh2_qpu_archived.py` and `phase_hd_qpu_archived.py` regenerate every hardware number of
the manuscript from them, without an IBM account, and are the default of the notebooks.
The distributions loaded by the circuits of these jobs ship too (`psh2_qpu_targets.npz`,
`hd_qpu_targets.npz`). Retrieving the original jobs requires the job owner's IBM account;
anyone can submit their own job — submission is **double-gated**
(`MODE='submit'` **and** `CONFIRM_SUBMIT=True` in the notebook; the HD⁺ scripts
additionally honor `HD_QPU_DRYRUN`) and prints transpiled depths and remaining quota
before acting.

---

## Contact densities of the reference wavefunctions

The contact densities below are computed in closed form from the shipped wavefunctions and
compared with values from larger expansions (manuscript §2.4):

| system | quantity | this package | literature | deviation | script |
|---|---|---|---|---|---|
| PsH | two-photon annihilation rate (10⁹ s⁻¹) | 2.4499 | 2.47178 (Mitroy) | −0.89 % | `psh/psh_contacts.py` |
| PsH | electron–electron contact | 4.4731×10⁻³ | 4.37639×10⁻³ (Mitroy) | +2.21 % | `psh/psh_contacts.py` |
| PsH | nucleus–positron contact | 1.6931×10⁻³ | 1.62828×10⁻³ (Mitroy) | +3.98 % | `psh/psh_contacts.py` |
| Ps₂ | electron–positron contact, per pair | 2.20429×10⁻² | 2.211775×10⁻² (Frolov) | −0.34 % | `positronium/ps2_contacts.py` |
| Ps⁻ | electron–positron contact, per pair | 2.06990×10⁻² | 2.07332×10⁻² (Frolov) | −0.16 % | `positronium/psm_contacts.py` |
| HD⁺ | electron–deuteron contact | 0.206233 | 0.207242 (500 functions) | −0.49 % | `hdplus/hd_contacts.py` |
| HD⁺ | electron–proton contact | 0.204352 | 0.206941 (500 functions) | −1.25 % | `hdplus/hd_contacts.py` |

Sources: J. Mitroy, Phys. Rev. A **73**, 054502 (2006),
[arXiv:physics/0603109](https://arxiv.org/abs/physics/0603109); A. M. Frolov, Phys. Rev. A **80**,
014502 (2009), [arXiv:0905.2454](https://arxiv.org/abs/0905.2454); for HD⁺, the contacts that
`hd_contacts.py` computes from the public 500-function basis of S. Bubin,
[ATOM-MOL-nonBO](https://github.com/sbubin/ATOM-MOL-nonBO/blob/9dd5584a3bd1a71accba93454532bb7293de7a66/example_input/inout_1_500.txt)
(give the downloaded file as the argument of the script to compute them again).

---

## Verifying the reference wavefunctions

`verify_reference_energies.py` (repository root) rebuilds the ECG Hamiltonian and overlap matrices in closed form from the deposited wavefunction parameters alone and reproduces every energy of the manuscript's Table 1 as the lowest generalized eigenvalue to better than 1e-8 Ha — no part of the optimization code is needed:

```bash
python verify_reference_energies.py          # all reference states (a few seconds)
python verify_reference_energies.py PsH Ps2   # a subset
```

---

## Notes

- `phase_psh_prop.py`, `phase_psh2_*.py` and the HD⁺ QPU scripts reuse the box-builder
  source by reading and executing the relevant part of `phase_psh1c.py` /
  `phase_psh2_sqd_aer.py` directly (single-source-of-truth for the box construction);
  they must therefore be run from the folder that contains those files.
- `hdplus/phase_hd_density.py` and `d3plus/d3_pair_distribution.py` likewise execute the
  relevant part of `phase_hd_box.py` / `d3_cut_props.py` to rebuild the box or basis they
  analyse, so they too run from their own folder.
- `spin/spin_adaptation_demo.py`: the 2p, 3p and 3d orbitals of the atom are degenerate; the script
  fixes their orientation and takes determinants of equal amplitude in the order of their index,
  so that every run gives the same table.

---

## Citation

If you use `ECG_seeding_SQD`, please cite the paper and the software record
(citation metadata: [`CITATION.cff`](CITATION.cff)):

> A. Chancé, *Explicitly correlated wavefunctions as classical seeds and property
> references for sample-based quantum diagonalization beyond the Born–Oppenheimer
> approximation* (2026). Preprint DOI: 10.5281/zenodo.25712098.
> Software: 10.5281/zenodo.25712153.

```bibtex
@misc{ECG_seeding_SQD,
  author = {Chanc\'e, Alain},
  title  = {{ECG\_seeding\_SQD}: Explicitly Correlated Wavefunctions as Classical
            Seeds and Property References for Sample-Based Quantum Diagonalization
            beyond the Born--Oppenheimer Approximation --- reproduction package},
  year   = {2026},
  note   = {MOLKET SAS},
  doi    = {10.5281/zenodo.25712153},
  howpublished = {\url{https://github.com/AlainChance/ECG_seeding_SQD}}
}
```

---

## License

Released under the **MIT License** — see [`LICENSE`](LICENSE).

---

## Related resources

- **[SQD_Alain]** A. Chancé, *SQD_Alain* — the public SQD companion this package
  conceptually extends. [github.com/AlainChance/SQD_Alain](https://github.com/AlainChance/SQD_Alain)
- **[ECG_Julia]** A. Chancé, *Atomic and Molecular Calculations with Explicitly
  Correlated Gaussians: An Efficient Open Implementation in Julia*, MOLKET SAS (2026).
  [github.com/AlainChance/ECG_Julia](https://github.com/AlainChance/ECG_Julia) ·
  [doi:10.5281/zenodo.20751304](https://doi.org/10.5281/zenodo.20751304)
- **[RobledoMoreno2025]** J. Robledo-Moreno *et al.*, *Chemistry beyond the scale of
  exact diagonalization on a quantum-centric supercomputer*, Sci. Adv. **11**,
  eadu9991 (2025). [doi:10.1126/sciadv.adu9991](https://doi.org/10.1126/sciadv.adu9991)
- **[Mitroy2006]** J. Mitroy, *Energy and expectation values of the PsH system*,
  Phys. Rev. A **73**, 054502 (2006).
  [doi:10.1103/PhysRevA.73.054502](https://doi.org/10.1103/PhysRevA.73.054502)
- **[Lang2024]** L. Lang, H. M. Cezar, L. Adamowicz, T. B. Pedersen, *Quantum
  Definition of Molecular Structure*, J. Am. Chem. Soc. **146** (3), 1760–1764 (2024).
  [doi:10.1021/jacs.3c11467](https://doi.org/10.1021/jacs.3c11467) — the D₃⁺
  reference wavefunction (fetch instructions in `d3plus/README.md`)
