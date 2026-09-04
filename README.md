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
**data** (nonlinear basis parameters, linear coefficients, Gram matrices, energies)
in each folder's `data/` directory. The variational program that produced them is not
part of this package.

> **The self-explanatory route through the package is the seven Jupyter notebooks in
> `notebooks/`** — each carries the narrative of its manuscript section alongside the
> runnable scripts and shipped data.

---

## Map to the manuscript

| folder | manuscript | contents |
|---|---|---|
| `notebooks/` | §2.1 | `psh2.ipynb` (§3.1.1–3.1.4, §3.1.6: PsH anatomy, seeding, Aer, hardware, size-matched control), `HDplus.ipynb` (§3.1.5: HD⁺ box, Aer, hardware, in-box NEO-HF and proton densities — Figure 1, Table 3 — and the measured fork), `muonic.ipynb` (§3.2–3.4), `positronium.ipynb` (§2.2, §3.5), `d3plus.ipynb` (§3.6, Figure 2), `nitrogen.ipynb` (§3.7, Figure 3), `spin.ipynb` (§3.8, Figure 4) |
| `docs/` | — | the manuscript source (`ECG_seeding_sqd.tex`), its Overleaf-built PDF, and `figures/` (the four manuscript figures as produced by the notebooks) |
| `psh/` | §2.2, §3.1 | PsH box builder + exact ECG projection, contact operators, SQD on Aer, gated QPU submission, job retrieval, and the size-matched control for reference augmentation (`phase_psh_topD_matched.py`, banked data only) |
| `muonic/` | §3.2–3.4 | ⁴He-μe and ⁹Be-μe boxes vs the ∞-mass twins, contact machinery for all states, hyperfine assembly with Earwood-row calibration gates |
| `positronium/` | §2.2, §3.5 | Ps₂ (8-term) and Ps⁻ (2-term) symmetrized annihilation contacts; the internal-coordinate register boxes — Ps⁻ decisive test and the Ps₂ three-register box with the fork sweep |
| `hdplus/` | §3.1.5 | HD⁺ electron⊗proton box with mass polarization, SQD on Aer, property(D) sweep, QPU leg, and the in-box NEO-HF product with the proton radial densities of every box state (`phase_hd_density.py`, Figure 1 / Table 3) |
| `d3plus/` | §3.6 | D₃⁺ structural-property cut test and the closed-form D–D pair-distance distribution (`d3_pair_distribution.py`, Figure 2) on the published 400-function wavefunction of Lang *et al.* (reference data **not redistributed** — see `d3plus/README.md`; our derived curves ship in `d3plus/data/`) |
| `nitrogen/` | §3.7 | ECG-seeded selection on the nitrogen atom: shipped ranked-determinant data (ECG-estimated probabilities vs exact amplitudes, Figure 3) + the E(D)/sampling study in `nitrogen.ipynb` |
| `spin/` | §3.8 | state-identity demonstration: E(D) and ⟨S²⟩(D) for three subspace constructions (Figure 4) |
| `verify_reference_energies.py` | §2.2, §6 | stand-alone closed-form rebuild of the ECG Hamiltonian and overlap matrices from the deposited parameters; reproduces every Table 1 energy (see below) |

---

## Environment

Tested with Python 3.13.11 and the pinned versions in `requirements.txt`
(pyscf 2.12.1, qiskit 2.5.0, qiskit-aer 0.17.2, qiskit-ibm-runtime 0.48.0,
numpy 2.3.0, scipy 1.17.1, matplotlib 3.11.1). No GPU required.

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
cd psh && python phase_psh1c.py        # box + ECG projection (rewrites data/phase_psh1c_results.npz)
cd psh && python phase_psh_prop.py     # contact operators, both sides
cd positronium && python ps2_contacts.py && python psm_contacts.py
cd positronium && python phase_psm_box.py && python phase_ps2_box.py   # §3.5 boxes (~15 min for Ps₂)
cd muonic && python he4_inf_contacts.py && python mu_contacts.py && python phase_mu_box.py
cd muonic && python phase_be9_box.py && python be9_hyperfine.py
cd hdplus && python phase_hd_box.py && python phase_hd_propD.py
cd hdplus && python phase_hd_density.py    # in-box NEO-HF + proton radial densities (Figure 1, Table 3)
cd psh && python phase_psh_topD_matched.py # size-matched control for reference augmentation (banked data)
export D3_LANG_REF=/path/to/lang_ref        # Lang et al. reference data, not redistributed
cd d3plus && python d3_cut_props.py && python d3_pair_distribution.py   # §3.6 cut test + Figure 2 (~8 min)
cd spin && python spin_adaptation_demo.py
cd psh && python phase_psh2_sqd_aer.py      # SQD on the Aer simulator
cd hdplus && python phase_hd_sqd_aer.py
```

Every script carries its own numerical gates (assertions against the shipped references)
and fails loudly if they are not met. Deterministic outputs land in `data/` next to the
shipped copies.

---

## The hardware legs

The archived IBM Quantum results ship in `data/` (`phase_psh2_qpu_results.npz`,
`phase_hd_qpu_results.npz`, with job records `psh2_qpu_job.json` / `hd_qpu_job.json`).
Retrieving the original jobs requires the job owner's IBM account; anyone can instead
run the Aer legs, or submit their own job — submission is **double-gated**
(`MODE='submit'` **and** `CONFIRM_SUBMIT=True` in the notebook; the HD⁺ scripts
additionally honor `HD_QPU_DRYRUN`) and prints transpiled depths and remaining quota
before acting.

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
- `muonic/data/be9_state_paused_K128.json` is a certified variational bound
  (E = −1638.0798919103) whose deep optimization is paused 0.64 mHa above the literature
  value; its contact densities moved by ≤ 0.43 % across the entire 4.43 mHa
  deep-optimization stage, so the residual gap projects to ≤ 0.06 % per channel
  (manuscript §3.3) — which is why it serves as the finite-mass reference in
  `be9_hyperfine.py`.
- `hdplus/phase_hd_density.py` and `d3plus/d3_pair_distribution.py` likewise execute the
  relevant part of `phase_hd_box.py` / `d3_cut_props.py` to rebuild the box or basis they
  analyse, so they too run from their own folder.
- `spin/spin_adaptation_demo.py`: the top-D determinant sets involve tie-breaks among
  degenerate p-shell amplitudes, so the *naive*-construction rows can differ slightly
  between runs (the completed and spin-adapted rows, and every claim in §3.8, are
  invariant). The shipped `data/` files are the manuscript's run.

---

## Citation

If you use `ECG_seeding_SQD`, please cite the paper and the software record
(citation metadata: [`CITATION.cff`](CITATION.cff)):

> A. Chancé, *Explicitly correlated wavefunctions as classical seeds and property
> references for sample-based quantum diagonalization beyond the Born–Oppenheimer
> approximation* (2026). Preprint DOI: 10.5281/zenodo.22302915.
> Software: 10.5281/zenodo.22303450.

```bibtex
@misc{ECG_seeding_SQD,
  author = {Chanc\'e, Alain},
  title  = {{ECG\_seeding\_SQD}: Explicitly Correlated Wavefunctions as Classical
            Seeds and Property References for Sample-Based Quantum Diagonalization
            beyond the Born--Oppenheimer Approximation --- reproduction package},
  year   = {2026},
  note   = {MOLKET SAS},
  doi    = {10.5281/zenodo.22303450},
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
- **[Lang2024]** L. Lang, H. M. Cezar, L. Adamowicz, T. B. Pedersen, *Quantum
  Definition of Molecular Structure*, J. Am. Chem. Soc. **146** (3), 1760–1764 (2024).
  [doi:10.1021/jacs.3c11467](https://doi.org/10.1021/jacs.3c11467) — the D₃⁺
  reference wavefunction (fetch instructions in `d3plus/README.md`)
