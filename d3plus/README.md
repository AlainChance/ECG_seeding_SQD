# d3plus — the D₃⁺ cut test and the D–D pair-distance distribution (§3.6)

`d3_cut_props.py` reproduces the cut test on the published 400-function ECG wavefunction
of Lang, Cezar, Adamowicz & Pedersen, *J. Am. Chem. Soc.* **146**, 1760 (2024), DOI
[10.1021/jacs.3c11467](https://doi.org/10.1021/jacs.3c11467): full-basis generalized
eigenproblem (E = −1.328299029478509, matching their Table 1), the 12-term bosonic
symmetrizer, closed-form pair distances ⟨r_DD⟩/⟨r_De⟩/⟨r_ee⟩ reproducing their Table 1,
and the near-null-function cut sweep. `d3_pair_distribution.py` (which executes the basis
set-up of `d3_cut_props.py` and then needs about 8 minutes) evaluates the deuteron–deuteron
pair-distance distribution P(r_DD) in closed form for the full basis and for the 394- and
328-function truncations — manuscript Figure 2, shipped as `data/d3_rDD_distribution.png` with
the curves in `data/d3_pair_distribution_results.npz`; its gates are unit normalization and
agreement of ⟨r_DD⟩ with the closed-form moment of `d3_cut_props.py`.

## Reference data — not redistributed

The wavefunction is Lang *et al.*'s published data (see their paper's data availability
and https://github.com/LucasLang/molecular_structure_analysis). It is **not**
redistributed here. The script reads a reference directory (default `lang_ref/`,
overridable via the `D3_LANG_REF` environment variable) containing:

| file | format |
|---|---|
| `NonlinParam.txt` | 400 rows × 21 columns (whitespace-separated): vech(L)[10] \| vech(B)[10] \| ZIndex, the 5-particle CGL0 nonlinear parameters converted from the published wavefunction |
| `H.txt`, `S.txt` | 400×400 complex Hamiltonian/overlap matrices in the same basis, tab-separated entries in Julia complex format (`a + bim`), Hermitian, S normalized to unit diagonal |

`H.txt`/`S.txt` are matrix elements of the internal-coordinate Hamiltonian over that
basis; computing them requires an ECG integral engine (any correlated-Gaussian code
handling complex L·L′+iB exponents will do — they are standard matrix elements, not
outputs of a fit). To verify a reconstruction against the files used for the
manuscript:

```
sha256(H.txt)            = b934420ac708e73744f39fc839d3313b2ee07f7428852639a56274ffe2c7a905
sha256(S.txt)            = 022ec20f8215499e6e2fb38e33f28146d052c029db2c023845d787c8e75a2e92
sha256(NonlinParam.txt)  = b32b84a8fb57aa6a58773a51e14a2f20ecfec567d9577a5f6bee3480d94a3c76
```

The script's own gate is stronger than any checksum: the full-basis ground-state energy
must reproduce the published E = −1.328299029478509 to 10⁻⁹ before any cut is evaluated.

```bash
export D3_LANG_REF=/path/to/lang_ref
python d3_cut_props.py
python d3_pair_distribution.py
```
