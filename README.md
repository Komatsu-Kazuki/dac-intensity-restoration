# Restoring diffraction intensities missing in diamond-anvil-cell experiments

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25330641.svg)](https://doi.org/10.5281/zenodo.25330641)

Code, trained network weights, structure lists and numerical results for

> K. Komatsu, *Restoring diffraction intensities missing in diamond-anvil-cell experiments using Patterson sparsity and an unrolled neural network*, ChemRxiv (2026), [doi:10.26434/chemrxiv.15014530](https://doi.org/10.26434/chemrxiv.15014530).

and for an extended version of this work ("the paper" below), with a model for a wider range of reflection indices and a new phasing procedure. The material of the preprint is described under [Earlier version](#earlier-version-n--8).

In single-crystal X-ray diffraction with a diamond anvil cell (DAC), the opening angle of the cell leaves a wedge of reciprocal space unmeasured. This repository contains

* a **sparse Patterson model**: a non-negative point model of the Patterson function of normalized intensities (ε·E²), fitted with an L1 penalty to the measured reflections only (FISTA), which completes the missing intensities without machine learning;
* an **unrolled, dual-domain neural network**: a conditioned 3D U-Net followed by three cycles that alternate learned corrections with Patterson-positivity constraints, taking the sparse Patterson completion as an additional input;
* a **phasing procedure that does not fix the restored amplitudes**: charge flipping in which the missing amplitudes move between the estimated and the calculated values, combined with the inversion centre and atomic peaks;
* the baselines (Patterson positivity iteration and its variants, Patterson peak model, MEM Patterson after Palatinus et al., 2007) and the charge-flipping evaluation used in the paper.

## Contents

| Path | Contents |
|---|---|
| `src/` | All Python scripts. Run them from `src/`. |
| `app/` | GUI and command-line tool that restores the missing reflections of a measured SHELX HKLF 4 file (see `app/README.md`). |
| `weights/final_grid16_sparse_input.pt` | **Final model of the paper.** Mo Kα masks, sparse Patterson input, index range up to \|h\|, \|k\|, \|l\| ≤ 16. |
| `data/cod_list_grid16.csv` | COD entries used for the final model (36 845), with the random seed of the DAC orientations and the split: `paper_*` are structures of up to 600 Å³ (train 26 587, validation 1 476, test 1 476), `new_*` those of 600–1500 Å³ (6 226, 370, 710). |
| `data/lists/` | Structures of each evaluation (see the table below). |
| `results/paper/` | Per-structure results behind the tables and figures (see the table below) and the training history of the final model. |
| `figures/fig3_angle.png`, `figures/fig4_example.png` | Figs 3 and 4, made by `make_fig_angle.py` and `grid_example.py`. `arch_*.png` are Figs 1 and 2. |
| `data/cod_split.csv`, other files in `weights/`, `results/` and `figures/` | Earlier version (N = 8), see [below](#earlier-version-n--8). |

The network has about 13 million parameters: U-Net width 96, three unrolled cycles, dual-domain Patterson CNN width 16, Laue symmetrization. Each structure uses the smallest index cube \|h\|, \|k\|, \|l\| ≤ N (N = 8, 12 or 16) that holds all reflections with d ≥ 0.8 Å; the weights are the same for all N.

## Requirements

Python ≥ 3.10 with the packages in `requirements.txt` (tested with NumPy 2.5, SciPy 1.18, gemmi 0.7.5, PyTorch 2.15, Matplotlib 3.11). Training needs a CUDA GPU (we used NVIDIA T4 and L4); the completion baselines and the evaluation run on a CPU.

```
pip install -r requirements.txt
```

## Preparing the structures

The crystal structures are not redistributed here. Download them from the [Crystallography Open Database](https://www.crystallography.net/cod/) by the IDs in `data/` (e.g. `https://www.crystallography.net/cod/<id>.cif`) into one directory, `CIF`. For the tests with measured intensities, also download the `<id>.hkl` files of `data/lists/measured_178.csv` into `HKL`. `make_list.py` adds the local paths to a list:

```
python make_list.py ../data/lists/small_low_sym.csv CIF small_low_sym.csv
python make_list.py ../data/lists/measured_178.csv  CIF measured_178.csv --hkl HKL
```

## Evaluation

```
M=../weights/final_grid16_sparse_input.pt
# R(I) of the missing reflections, 35 deg, Mo Ka (Table 1)
python make_list.py ../data/cod_list_grid16.csv CIF all.csv
python grid_data.py all.csv ../data/grid16                      # structure factors, 4 random DAC masks per structure
python grid_sparse.py ../data/grid16                            # sparse Patterson completion (GPU recommended)
python grid_stage.py ../data/grid16 paper_test $M stage.json     # sparse model, U-Net stage, network
python grid_base.py  ../data/grid16 paper_test base.json         # positivity iteration, peak model
# conventional charge flipping with and without completion (Table 3, Fig. 3; --wl for Table 5)
python grid_cf.py small_low_sym.csv $M out.json --angle 35
# the same with measured COD intensities (Table 6; fc = calculated intensities, same reflections)
python grid_cf.py measured_178.csv $M out.json --measured fo
# MEM and sparse model with and without normalization (Table 2); treatment of the missing reflections (Table 4)
python grid_norm.py representative_135.csv out.json
python grid_cause.py harm_small_60.csv $M out.json --angle 35 --variants fix0,wilson,shuffle,mem,memsoft,AI,AIsoft,sparse   # full and zero: grid_cf.py
# phasing without fixed estimates (Table 8; methods and constants in the docstring of phasing.py)
export CACHE=cache
python phasing_prep.py phasing_test_triclinic.csv $M 35
python phasing.py phasing_test_triclinic.csv out.json 'free;fix;soft:w=.5,sym=.5,pk=.8,w2=.5,s2=.4'
```

All evaluations run on a CPU (`--workers` sets the number of processes). `paper_tables.py` and `paper_tables_phasing.py` compute the tables from `results/paper/`.

| Table / figure | Structures (`data/lists/`) | Results (`results/paper/`) |
|---|---|---|
| Table 1 | splits `paper_test`, `new_test` | `stage_old`, `stage_new`, `base`, `base_new` |
| Table 2 | `representative_135` | `norm` |
| Table 3, Fig. 3 | `small_low_sym`, `small_high_sym` (35°), `small_high_sym_300` (45–65°), `large_low_sym` | `AL*`, `AH*`, `AN*` (number = half opening angle) |
| Table 4 | `harm_small_60`, `harm_large_60` | `ca*`, `cb*` |
| Table 5 | `wavelength_40` | `w*` (wavelength in Å) |
| Table 6 | `measured_178` | `m35_*`, `m55_*` (`fo` measured, `fc` calculated intensities) |
| Table 7 (phasing) | DL-aspartic acid | `dl_*` (success rates) |
| Table 8 | `phasing_test_*`, `measured_178` | `T_*`, `U_*`, `M35` |
| Tables S5, S6 | `phasing_validation` | `s*` |
| Table S7 | `phasing_repeat_*` | `RL*`, `RM*` |

The crystal structure and structure factors of DL-aspartic acid (Section 3.9, Figs 5–7) are in the supporting information of the paper.

## Training

The final model was trained further from the N = 8 model of the earlier version:

```
python run_grid.py ../data/grid16 runs/grid16 --init ../weights/final_moka_sparse_input.pt --amp      # GPU; see -h
```

`results/paper/training_history.json` holds the losses of every epoch. The list of the 600–1500 Å³ structures was made with `select_large_cells.py`.

## Restoring your own data

`app/` contains a GUI (`app/restore_gui.py`; on Windows run `app/setup_windows.bat` once, then `app/run_gui.bat`) and a command-line tool:

```
python app/restore_cli.py data.hkl data.ins -m weights/final_grid16_sparse_input.pt -o data_restored.hkl
```

Input: an HKLF 4 file and a `.cif` or `.ins`/`.res` file with the cell, space group and composition. Output: an HKLF 4 file with the measured reflections unchanged plus the restored ones (d ≥ 0.8 Å and indices up to 16), a CSV list of the restored reflections and a JSON report. `app/tests/` checks that the tool reproduces the evaluation path of the paper.

## Earlier version (N = 8)

The material of the ChemRxiv version, kept because the final model was built on it. Table and figure numbers in this section are those of the preprint; the results also appear in Sections S1–S3 of the supporting information of the paper. Structures of up to 600 Å³, reflections with \|h\|, \|k\|, \|l\| ≤ 8.

| Path | Contents |
|---|---|
| `data/cod_split.csv` | The 29 716 COD entries used, with space-group number and split (`train` 26 587, `validation` 1 476, `test` 1 476, `excluded` 177 by the quality filter). `index` is the position in the shard order produced by `build_dataset.py`. |
| `weights/final_moka_sparse_input.pt` | Final model of the preprint (Mo Kα masks, sparse-Patterson pre-completion input).  |
| `weights/moka_peak_input.pt` | Earlier model of the same architecture with the peak-model pre-completion input (Mo Kα). "Network (peak input)" in Table 3 and the Mo Kα model of Table 7. |
| `weights/lambda0.4959_peak_input.pt` | Same architecture trained on λ = 0.4959 Å (25 keV) masks with the peak-model input. The 25 keV model of Table 7. |
| `results/cf/` | Per-structure outputs of the charge-flipping and completion evaluations (JSON). |
| `results/sparse/` | Penalty-strength scan of the sparse Patterson model. |
| `results/memnorm/` | MEM vs. sparse model with and without normalization (Table 6). |

### Data set

The crystal structures are not redistributed here; download them from the [Crystallography Open Database](https://www.crystallography.net/cod/) using the IDs in `data/cod_split.csv` (e.g. `https://www.crystallography.net/cod/<id>.cif`) into `data/cod/cif/`. Then, from `src/`:

```
python build_dataset.py ../data/cod/cif ../data/ds_N8          # structure factors on the 17^3 hkl grid (d >= 0.8 A)
python prep_wilson.py   ../data/ds_N8 ../data/cod/cif           # eps * sum f^2, absences, s^2
GENF_WL=0.7107 python prep_masks.py ../data/ds_N8               # 4 random DAC masks per structure (35 deg, Mo Ka)
GENF_WL=0.7107 python prep_kb.py    ../data/ds_N8               # Wilson k and B for every mask
GENF_WL=0.7107 python prep_masks_angles.py ../data/ds_N8 35 45 55 65   # test masks for other opening angles
GENF_WL=0.7107 python prep_sparse.py ../data/ds_N8 --wl 0.7107  # sparse Patterson pre-completion (GPU recommended)
GENF_WL=0.7107 python prep_peaks.py  ../data/ds_N8              # peak-model pre-completion (earlier models)
```

The split is deterministic (`numpy.random.default_rng(0)` permutation after the quality filter) and reproduces `data/cod_split.csv`.

### Training

The final model was obtained in stages; each stage starts from the previous weights with `--init-full`:

```
# λ = 0.4959 Å, peak-model input, dual domain (after earlier development runs)
python run_gpu.py ../data/ds_N8 runs/w96_K3_dual ../data/cod/cif --width 96 --K 3 --pwidth 16 --laue --amp \
       --peaks ../data/ds_N8/peaks_K4.npz --epochs 6 --init-full runs/w96_K3_peaks/model.pt
# Mo Ka masks, peak-model input: 8 + 10 epochs
python run_gpu.py ... runs/w96_K3_dual_mo  ... --wl 0.7107 --peaks ../data/ds_N8/peaks_K4_wl0.7107.npz --epochs 8 \
       --init-full runs/w96_K3_dual/model.pt
python run_gpu.py ... runs/w96_K3_dual_mo2 ... --wl 0.7107 --peaks ../data/ds_N8/peaks_K4_wl0.7107.npz --epochs 10 --lr 5e-4 \
       --init-full runs/w96_K3_dual_mo/model.pt
# Final: pre-completion input replaced by the sparse Patterson model, 8 epochs
python run_gpu.py ... runs/w96_K3_dual_mo_sp ... --wl 0.7107 --peaks ../data/ds_N8/sparse_K4_wl0.7107.npz --epochs 8 --lr 5e-4 \
       --init-full runs/w96_K3_dual_mo2/model.pt
```

(`...` stands for the same data, CIF and architecture arguments as in the first command.) One epoch takes about 8–10 min on a T4 with `--amp`. `--resume` continues an interrupted run.

### Evaluation

```
# completion error R(I) and charge flipping at a 35 deg half opening angle (Tables 3-5, Fig. 4 of the preprint)
GENF_WL=0.7107 python cf_eval.py ../data/ds_N8 ../weights/final_moka_sparse_input.pt out.json ../data/cod/cif \
    --width 96 --K 3 --pwidth 16 --laue --sparsefeat --spc 0.01 \
    --variants full,zero,mem,sparse,unrolled --masks masks_test_a35_wl0.7107.npy
# measured COD intensities (.hkl files in HKL_DIR) with DAC masks (Table 8)
GENF_WL=0.7107 python cf_measured.py ../data/ds_N8 ../weights/final_moka_sparse_input.pt out.json ../data/cod/cif HKL_DIR --sparsefeat
# Patterson constraints without machine learning (Table 1; lambda = 0.4959 A masks)
python patt_variants.py ../data/ds_N8 out.json --per-system 30
# MEM vs. sparse with and without normalization (Table 6)
GENF_WL=0.7107 python mem_norm.py out.json --per-system 30
```

Run each script with `-h` for all options; the module docstrings describe the procedures. Figures: `make_arch_en.py` (Figs 1–2), `make_fig1_R.py` (Fig. 3), `make_fig2_mosp.py` (Fig. 4, from `results/cf/`), `example_fig3.py` (Fig. 5).

### Scripts

| Script | Purpose |
|---|---|
| `xtal.py` | Structure factors (gemmi), DAC masks, symmetry utilities |
| `build_dataset.py`, `prep_*.py` | Data set, masks, Wilson statistics and pre-completion features |
| `intensity.py` | Wilson normalization, Patterson positivity iteration, MEM Patterson |
| `patt_variants.py` | Smoothing, Patterson flipping and squaring |
| `patt_peaks.py` | Patterson peak model |
| `sparse_patt.py` | Sparse Patterson model (FISTA) |
| `laue.py` | Laue-group symmetrization |
| `train.py`, `train_int.py`, `train_unroll.py` | Model definitions (U-Net, unrolled dual-domain cycles) and CPU training |
| `run_gpu.py` | GPU training and test evaluation |
| `cf_eval.py`, `cf_measured.py`, `sum_measured.py`, `wl_table.py` | Charge-flipping evaluation and summaries |
| `validate_hkl.py` | Agreement of COD measured intensities with calculated ones |
| `mem_norm.py`, `eval_intensity.py` | Comparisons of completion methods |

## License

Code: MIT License (see `LICENSE`). Trained weights and result files: CC BY 4.0. Crystal structures are from the Crystallography Open Database.

## Citation

Please cite the paper above. Citation metadata is in `CITATION.cff`.
