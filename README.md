# Spin contamination and target-state error in ADAPT-VQE zero-field splittings: numerical experiments

Python code for the numerical experiments of *Separating Spin Contamination from Target-State Error in
ADAPT-VQE Spin-Spin Zero-Field Splittings* (Y.-H. Chen and R. Wong): spin-spin D tensors from ADAPT-VQE
states (GSD, QEB and spin-flip-free sfGSD pools) for CH2, NH, stretched NH, O2, TMM (12 qubits) and triplet
naphthalene (20 qubits), error bounds, remedies, penalized ADAPT, and a certified Gaussian spectral filter
with its fault-tolerant cost.

## Installation

Python 3.12 or later.

```
pip install -r requirements.txt
```

The last line of `requirements.txt` installs the PySCF properties extension from GitHub (it is not on PyPI);
it is needed only by `test_zfs.py` and `o2_convergence.py`. `geometric` is needed only by `naph_geom.py`;
CVXPY, Clarabel and SCS only by `v2rdm_bound.py`.

## Layout and usage

```
scripts/   experiment scripts and shared modules
results/   precomputed results (JSON) and the inputs that later steps read
```

Run every script from the repository root, so that `results/` is found. Shared modules are imported from
`scripts/` automatically:

```
python scripts/test_vqe.py
python scripts/run.py CH2
```

Each script writes its output to `results/` and overwrites the stored file of the same name. Many scripts
read the output of earlier steps (see **Reproduce** for the order); the shipped `results/` lets any single
step run without redoing the steps before it.

Not shipped: the full 20-qubit ADAPT state histories (`results/naph_*_states.npy`, about 300 MB), read by
`errbar.py naph`, `naph_filter.py`, `naph_remedies.py`, `krylov_naph.py` and `shiftinvert_test.py naph`.
`python scripts/naph_run.py <pool> 300 <hours> no` regenerates them (several hours per pool). The states at
chemical accuracy (`results/naph_no_<pool>_chem_state.npy`) are included.

## Shared modules

| File | Purpose |
| --- | --- |
| `zfs.py` | Spin-spin D tensor from spin-resolved 2-RDMs (spin-dipole integrals, Wigner-Eckart projection) |
| `fockmap.py` | PySCF CI vector to Jordan-Wigner state; second-quantized H and D operators |
| `xop.py` | Direct application of the D operator X to CI vectors (used at 20 qubits) |
| `vqe.py` | Dense determinant-space pools (GSD, QEB, sfGSD) and ADAPT-VQE with adjoint gradients |
| `vqe_sparse.py` | Sparse ADAPT-VQE (string-operator generators, direct-CI Hamiltonian) for naphthalene |
| `naph_filter_lib.py` | Gaussian filter in a Lanczos basis |
| `filter_guarantee_lib.py` | Certificate from measured inputs (Temple bound, fidelity bound, filter bound) |

## Experiments

| Script | What it computes | Output |
| --- | --- | --- |
| `test_zfs.py`, `test_zfs2.py`, `test_vqe.py`, `test_sparse.py` | Validation of the ZFS code, operator machinery and sparse ADAPT | printed |
| `stress_test.py t1 CH2 O2 TMM`, `stress_test.py t3 CH2 NH_stretch O2` | Stress tests of the theory | printed |
| `run.py <system>` | 12-qubit systems: ROHF, CASCI/CASSCF references, ADAPT-VQE with the three pools | `<system>.json` |
| `analyze.py` | Summary of the 12-qubit runs | printed |
| `measure.py`, `measure_full.py`, `shots_seeds.py` | Contamination scan; shot costs (principal axis, full tensor, grouping seeds) | `measure*.json`, `shots_seeds.json` |
| `cost.py`, `cnot_counts.py` | Parameter counts; CNOT counts of the Pauli-gadget compilation | `cost.json`, `cnot_counts.json` |
| `o2_convergence.py` | Classical D of O2 versus active space and basis | `o2_convergence.json` |
| `theory_check.py` | Every inequality of the theory at every ADAPT iterate (12 qubits) | `theory_check.json` |
| `sec2_stress.py` | Adversarial stress test of the theory on random and model states | `sec2_stress.json` |
| `naph_geom.py` | UB3LYP/def2-SVP T1 geometry of naphthalene | `naph_T1_geometry.json` |
| `naph_setup.py`, `naph_setup_no.py` | CAS(10,10) setup in ROHF orbitals and CASSCF natural orbitals | `naph_setup*.npz`, `naph_reference*.json` |
| `naph_convergence.py` | Active-space and basis convergence of D for naphthalene | `naph_convergence.json` |
| `naph_run.py <pool> <max_ops> <hours> <rohf\|no>` | 20-qubit ADAPT-VQE | `naph[_no]_<pool>.json`, states |
| `analyze_naph.py` | Naphthalene convergence summary | `naph_summary.json` |
| `errbar.py small`, `errbar.py naph no` | Rigorous bounds and measurable error estimate along trajectories | `errbar_*.json` |
| `errbar_ceiling.py` | Best case of the estimate with the exact s | `errbar_ceiling.json` |
| `stopping.py`, `shotnoise.py` | Stability-window stopping rule; finite-shot readout of D | `stopping.json`, `shotnoise.json` |
| `remedies.py`, `remedies_post.py`, `naph_remedies.py` | Remedies A, B, B2, C1, C2, D (D is "V" in the paper) | `remedies*.json`, `naph_remedies*.json` |
| `spread.py`, `naph_spread.py`, `spread_analyze.py` | Repeated ADAPT runs with tie-breaking, orbital gauge and selection noise | `spread_*.json`, `naph_spread_*.json` |
| `penalty.py`, `penalty_scan.py`, `penalty_noise3.py`, `penalty_shots.py` | Spin- and variance-penalized ADAPT, mu scan, noise robustness, shot cost | `penalty*.json` |
| `naph_penalty.py` | Penalized ADAPT for naphthalene (checkpoints and resumes) | `naph_penalty_*.json` |
| `fix_study.py`, `krylov_test.py`, `krylov_naph.py`, `shiftinvert_test.py [naph]` | Penalized pools, Krylov refinement, shift-invert steps | `fix_*.json`, `krylov_*.json`, `shiftinvert_*.json` |
| `property_filter.py` (`MU_F=1` for the 1 Eh check), `naph_filter.py`, `naph_pen_filter.py` | Spin densities and their error split; Gaussian spectral filter | `propfilter_*.json`, `naph_filter.json`, `naph_pen_filter.json` |
| `naph_bounds.py` | Fidelity bound and filter guarantee for naphthalene | `naph_bounds.json` |
| `filter_compile.py` | Logical compilation of the filter: double factorization, qubitization, Toffoli and surface-code costs | `filter_compile.json` |
| `filter_guarantee.py` | Filter length that proves 0.1% and 1% accuracy | `filter_guarantee.json` |
| `naph_certificate.py` | Certificate from measured inputs for naphthalene with a two-stage filter | `naph_certificate.json` |
| `w_bound.py`, `w_bound_cost.py` | Scalable bound on the spectral width of X and its cost | `w_bound*.json` |
| `qpe_compare.py` | Gaussian filter versus phase estimation and QSVT | `qpe_projector_compare.json` |
| `certified_cost.py`, `precision_scaling.py` | Compiled cost of the certified protocol; run time versus target precision | `certified_cost.json`, `precision_scaling.json` |
| `finite_shot.py` | End-to-end finite-shot simulation of the certified protocol | `finite_shot.json` |
| `v2rdm_bound.py` | Lower bound on E0 from a 2-RDM relaxation (check of hypothesis H2) | `v2rdm_bound.json` |

## Orbital gauge

`run.axis_gauge` fixes degenerate active ROHF orbital pairs of linear molecules (NH, O2) to pi_x / pi_y.
Without it the orientation returned by the eigensolver is arbitrary, and the O2 results differ between
machines. TMM has a degenerate e'' pair that is not fixed; its shot estimates (`results/shots_seeds.json`)
can vary at the 10% level between environments.

## Reproduce

In this order, from the repository root (steps marked "hours" are long):

```
python scripts/test_zfs.py && python scripts/test_zfs2.py && python scripts/test_vqe.py && python scripts/test_sparse.py
for s in CH2 NH NH_stretch O2 TMM; do python scripts/run.py $s; done
python scripts/measure.py && python scripts/measure_full.py && python scripts/shots_seeds.py
python scripts/cost.py && python scripts/o2_convergence.py
python scripts/theory_check.py && python scripts/stress_test.py t1 CH2 O2 TMM && python scripts/stress_test.py t3 CH2 NH_stretch O2
python scripts/errbar.py small
python scripts/naph_geom.py && python scripts/naph_setup.py && python scripts/naph_setup_no.py && python scripts/naph_convergence.py
for p in GSD QEB sfGSD; do python scripts/naph_run.py $p 300 5 rohf; python scripts/naph_run.py $p 300 4 no; done   # hours each
python scripts/errbar.py naph no && python scripts/stopping.py && python scripts/analyze_naph.py
python scripts/cnot_counts.py
python scripts/remedies.py && python scripts/remedies_post.py && python scripts/naph_remedies.py
python scripts/spread.py && for s in 1 2 3; do for p in GSD sfGSD; do python scripts/naph_spread.py $p $s; python scripts/naph_spread.py $p $s 0.16 30 330 8 rohf; done; done
python scripts/spread_analyze.py && python scripts/shotnoise.py && python scripts/errbar_ceiling.py
python scripts/penalty.py && python scripts/penalty_scan.py && python scripts/penalty_noise3.py && python scripts/penalty_shots.py
python scripts/fix_study.py && python scripts/krylov_naph.py && python scripts/shiftinvert_test.py naph
python scripts/naph_penalty.py GSD 3 0 30 420 12   # hours; resumes from its checkpoint
python scripts/property_filter.py && MU_F=1 python scripts/property_filter.py && python scripts/naph_filter.py && python scripts/naph_pen_filter.py && python scripts/filter_compile.py
python scripts/naph_bounds.py
python scripts/filter_guarantee.py && python scripts/naph_certificate.py && python scripts/w_bound.py && python scripts/qpe_compare.py
python scripts/certified_cost.py && python scripts/w_bound_cost.py && python scripts/precision_scaling.py
python scripts/sec2_stress.py && python scripts/finite_shot.py && python scripts/v2rdm_bound.py
```
