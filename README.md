# MBQC on the 3D RHG cluster state: fault-tolerant gates under GKP noise

Code and data behind the paper. The code compiles a defect-based logical
gate set on the Raussendorf–Harrington–Goyal cluster state: memory, Paulis,
a braided CNOT, a Hadamard by dislocation, a rebit phase gate and state
injection. It decodes the gates with minimum-weight matching and benchmarks
them under a GKP noise model.

## Layout

| Folder | Contents |
| --- | --- |
| [paper/figures/](paper/figures/) | The figures of the paper as PDFs, written there by the figure scripts. |
| [figures/](figures/) | Figures that are not in the paper. [figures/scripts/](figures/scripts/) draws the paper's lattice figures. |
| [utils/](utils/) | The core package: lattice, gate geometry, measurement pattern, noise model, decoder. Architecture guide in [utils/README.md](utils/README.md). |
| [sweeps/](sweeps/) | The noise benchmarks: chunk workers, job generators, launchers, aggregators, fits and the plot scripts of the result figures. |
| [verification/](verification/) | Regressions for the gates and the decoder (Stim truth tables, p = 0 pipeline checks, exact distances). |
| [diagnostics/ft/](diagnostics/ft/) | Exact tools for the fault-tolerant gates: clearance checks, Choi test, distances. |
| [results/](results/) | Data behind the paper: the v2 campaign (`*_v2`) and the fault-tolerant gate benchmarks (`cnot_ft_v2`, `hft_v2`, `sft_v2`). |

## Installing

The results were produced with Python 3.9 and the package versions in
[requirements.txt](requirements.txt):

```bash
pip install -r requirements.txt
```

## Running things

Every script has a path shim, so it runs from any folder.

```bash
# decoder regression (run after any change to utils/)
python3 verification/_dbg_io_matrix.py

# geometry checks of the fault-tolerant gates (must pass before any launch)
python3 diagnostics/ft/s_clearance.py --d 6 9 12

# paper result figures from the v2 data, written into paper/figures/
MBQC_RESULTS_TAG=_v2 python3 sweeps/plot_paper_results_single.py

# paper lattice figures, written into paper/figures/
python3 figures/scripts/make_gate_geometry_lattice.py
```

Set `MBQC_PAPER_FIG=<folder>` to send the paper figures somewhere else, for
example for a test run. The benchmarks are described in
[sweeps/README.md](sweeps/README.md).

## License

MIT, copyright (c) 2026 Jakub Garwola and Xiang Zou. See [LICENSE](LICENSE).
