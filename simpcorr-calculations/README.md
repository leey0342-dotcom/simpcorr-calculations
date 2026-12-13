# Simplicity of correlators in inflationary models

Calculation scripts and supporting data for *Simplicity of correlators in inflationary models*. The scripts compare wavefunction coefficients $W$ and equal-time correlators $C$, from the ordered time integrals of Section 3 to the symbol letters and finite-parameter periods of Sections 4 and 5. Loop results are evaluated at fixed spatial loop momentum.

The section, table and appendix references below follow manuscript v19. Its TeX source has SHA-256 digest `e32760bb798102aeeaa0f489931b17593402590b90c9d82f505828dda7cd13ba`.

## Start here

From the repository root, run

```sh
python3 reproduce.py verify
```

This uses only the Python standard library. It verifies the distributed data and figure checksums, rebuilds the seven Appendix D triangle witnesses and the nine cyclic words covering all sixteen rolling-spectator letters, and checks the leading Goldstone contour coefficients against the supplied finite-field data. It writes its results to a temporary directory.

To reproduce all the outputs in [data/](data/), run

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-full.txt
python reproduce.py all
```

On Windows, activate the virtual environment with `.venv\Scripts\Activate.ps1` in PowerShell. PyTorch supplies the modified Bessel functions in two numerical Goldstone calculations. For all other calculations, install `requirements.txt` and run `python reproduce.py core`. Neither workflow requires a GPU. The full calculation was tested with Python 3.14.7, SymPy 1.14.0, mpmath 1.3.0, NumPy 2.4.6 and PyTorch 2.14.0.

New results go into `generated/`. The runner compares the exact word data to the distributed tensors, checks the same named identities, and requires the numerical calculations to pass the tolerances in their respective scripts. The original results remain available in `data/`.

## Calculations by section

| Paper | Entry point | What to inspect |
| --- | --- | --- |
| Sec. 2 and App. D. Conformal triangle | [triangle_witnesses.py](calculations/triangle_witnesses.py) | [triangle-witnesses.json](data/triangle-witnesses.json) lists the 336 weight-three wavefunction words on 28 letters. Each Appendix D row gives the coefficient in both the all-direct sector and the signed wavefunction sum. |
| Sec. 3 and App. A. Ordered seeds | [seed_reduction.py](calculations/seed_reduction.py), [seed_words.py](calculations/seed_words.py) | [seed-reduction.json](data/seed-reduction.json) gives the two-site Cayley matrix and toric relation, the reduction of the doubly shifted two-time integral, and the three-time middle-vertex reduction. The code also checks the two-time result by quadrature. The integer reduction routine accepts nonnegative shifts and keeps the twists symbolic. |
| Sec. 4.1, Table 1. Spectator profiles | [spectator_bubble.py](calculations/spectator_bubble.py), [spectator_triangle.py](calculations/spectator_triangle.py), [cycle_words.py](calculations/cycle_words.py) | [Bubble words](data/words.json), [triangle words](data/triangle-words.json.gz), and the selected [box](data/cycle4-target-words.json.gz) and [pentagon](data/cycle5-target-words.json.gz) tensors through degree two. The triangle alphabet sizes at degrees 0, 1 and 2 are 28, 28, 28 for the wavefunction and 12, 19, 19 for the correlator. |
| Sec. 4.2, Tables 2–3 and App. B. Rolling spectator | [triangle_witnesses.py](calculations/triangle_witnesses.py), [profile_phases.py](calculations/profile_phases.py) | The `rolling_witnesses` array gives the coefficients of the three cyclic word families. In the normalization of Table 2 they are +3, −3 and −3 for each cyclic index. The [physical Jacobian](data/profile-phases.json) checks that the six energies are local coordinates. |
| Sec. 4.3, Table 4 and App. B. Goldstone folded letters | [goldstone_degrees.py](calculations/goldstone_degrees.py), [goldstone_folded.py](calculations/goldstone_folded.py), [profile_phases.py](calculations/profile_phases.py) | [First appearances at the physical sample](data/goldstone-degrees.json), [symbolic folded-pole coefficients](data/symbolic_verification.json) and [profile phases](data/profile-phases.json). The phase calculation includes the compensated profile and the line $h=-\alpha$. |
| Sec. 5.1, Table 5. Bubble periods | [spectator_bubble.py](calculations/spectator_bubble.py) | [Bubble checks and quadratures](data/checks.json) include the elliptic and genus-two cases and the nonzero genus-two period. Appendix C gives the non-ellipticity argument. |
| Sec. 5.2, Table 6. Fermat periods | [cycle_sources.py](calculations/cycle_sources.py), [fermat_periods.py](calculations/fermat_periods.py), [physical_flags.py](calculations/physical_flags.py), [kinematic_checks.py](calculations/kinematic_checks.py) | [Hodge types and contour multipliers](data/profile-phases.json), [monodromy matrices and period checks](data/fermat-cycle-checks.json), and [physical energy flags](data/physical-flag-checks.json). The comparison concerns the specified relative integral on its specified energy path. |
| Sec. 5.3, Table 7 and App. C. Finite-parameter Goldstone exchange | [elliptic_extension.py](calculations/elliptic_extension.py), [goldstone_quadrature.py](calculations/goldstone_quadrature.py), [goldstone_contact.py](calculations/goldstone_contact.py) | [Inhomogeneous elliptic equation and soft coefficient](data/unbalanced-extension-checks.json), [exchange quadratures](data/goldstone-checks.json), and the [local contact polynomial](data/local_proof_result.txt). The field-theoretic exclusion argument is in the paper. |

## Reading the data

- Compressed `.json.gz` files contain UTF-8 JSON and can be read directly with Python's `gzip.open(path, "rt")` and `json.load`. Each triangle word is an ordered list of letters. A vector denotes the coefficients of a linear form in the variables listed in that file. For the triangle, `g12, g23, g31` in the profile file correspond to `y1, y2, y3` in the witness file. Overall constant multiples represent the same symbol letter.
- The ordered-seed recurrence uses the collision boundary of each ordering. Maximal-length words can be compared directly across orderings. Interpreting shorter terms with period constants at a common base point requires transporting the boundary constants. The spectator triangle data retain the collision-boundary convention.
- For the box and pentagon, `collected_W0` gives the complete degree-zero projection onto the selected letter. At degrees one and two, `native_tensors`, `physical_maps` and the stored phase formula specify how to reconstruct that projection across the three labeled boxes or twelve labeled pentagons.
- The two files in [inputs/](inputs/) contain the sampled Goldstone coefficients used by the folded-letter check. Each file records the prime, spatial momenta, external partitions, energy variables and target letter. Keys such as `balanced:1,2` give the profile and the powers of $h$ and $\alpha$ in that order. These are distributed inputs at one physical momentum configuration. The all-kinematics argument for first appearance uses the folded-pole residue and contour phase in the paper.
- The [triangle diagram](figures/cisf-triangle.pdf) is supplied with its [TikZ source](figures/cisf-triangle.tex). To rebuild it with a TeX installation, run `pdflatex cisf-triangle.tex` inside `figures/`.
