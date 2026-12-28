# nitrogen — ECG-seeded selection on the nitrogen atom (§3.7)

`nitrogen.ipynb` (in `notebooks/`) reads `data/nitrogen_ranking.npz` and produces the tables and the
figure of the section. The two scripts of this folder produce that file from the basis sets.

```bash
for k in 32 40 48 56; do python nitrogen_projection.py $k; done   # GPU, about 20 minutes per state
python nitrogen_ranking.py                                        # pool, amplitudes, comparison with the shipped file
```

`nitrogen_projection.py` projects one ECG state onto all determinants of N/cc-pVDZ (five α and two β
electrons) by Monte Carlo integration, with the full spin projector of the state (5,040 permutations),
and writes `data/nitrogen_projection_K<K>.npz` (not shipped, 1 MB each). It needs PyTorch (tested with
2.10.0) in addition to `requirements.txt`. `nitrogen_ranking.py` collects the four projections on the pool
of 2,000 determinants and compares them with the shipped file, which it does not overwrite. The random numbers
have fixed seeds; another device or library version draws other samples, and its results agree
within the Monte Carlo error.

## Data

| file | content |
|---|---|
| `nitrogen_K32_basis.txt`, `_K40`, `_K48`, `_K56` | the ECG basis sets: index, ZIndex and 28 Cholesky factors per function |
| `nitrogen_YHY_operator.txt` | the spin projector Y†Y: coefficient, permutation and inverse permutation, 5,040 terms |
| `nitrogen_coefficients.json` | energy, linear coefficients (for functions of unit norm, the projector included) and S_kk of each state |
| `nitrogen_ranking.npz` | the pool, the exact amplitudes and those of the four states |
| `phase1_n_atom_anchors.csv` | ROHF, CCSD and FCI energies of the box |

The basis sets and the projector are unchanged copies of the public files of A. Chancé, *ECG V2
reproducibility deposits*, version 1.3.0, https://doi.org/10.5281/zenodo.25669716, folder
`ECG_N_reproducibility_deposit/data/` (MIT licence). The files named in their header lines
(`nitrogen_system.txt`, `nitrogen_reference.jl`) are in that folder and in `reference/`; the reference
program there rebuilds the Hamiltonian and overlap matrices and reproduces the energies. The
coefficients are the lowest eigenvector of those two matrices.

| K | E (Ha) | md5 of the basis file |
|---|---|---|
| 32 | −54.451954996 | 7729de5a0ee3a315b232a08293cf9a3a |
| 40 | −54.474962816 | 3a9a6090b22c95e07687c70213621616 |
| 48 | −54.497001102 | 2f0a1bc7dab13f24d5d676bbfa95e6dc |
| 56 | −54.511165037 | 0f8dfbe2c29eea5c0cb7320d98fb2196 |
