# Restoring DAC-missing reflections: GUI and command-line tool

This tool restores the intensities of reflections that could not be measured in a diamond-anvil-cell (DAC)
experiment, using the trained network of the paper, and writes an HKLF 4 file that can be used directly in SHELXL.

## Input

- **Measured reflections**: a SHELX HKLF 4 file (`.hkl`, format `3I4,2F8.2[,I4]`), merged or unmerged.
  Intensities should be corrected for Lorentz, polarization and absorption effects (e.g. SADABS output).
- **Cell, space group and composition**: a `.cif` file or a SHELXL `.ins`/`.res` file. Atom coordinates are not needed.
  - `.ins`/`.res`: `CELL`, `LATT`, `SYMM`, `SFAC` and `UNIT` (number of atoms per unit cell).
  - `.cif`: `_cell_length_*`, `_cell_angle_*`, the symmetry operators (`_space_group_symop_operation_xyz` or
    `_symmetry_equiv_pos_as_xyz`) or the space-group symbol, `_chemical_formula_sum` and `_cell_formula_units_Z`
    (Z can be typed in the program if it is missing).
- **Trained model** (`.pt`), selectable in the program. Default: `weights/final_grid16_sparse_input.pt` (final model of the paper).

## Output

For an output file named `X_restored.hkl`:

- `X_restored.hkl`: the measured reflections, unchanged (values, σ and batch numbers as in the input),
  followed by the restored reflections (one per Laue-equivalent class) and a `0 0 0` line.
- `X_restored_list.csv`: the restored reflections only (h, k, l, I, σ, d).
- `X_restored_report.json`: model, Wilson scale and B, completeness before and after, and other details.

## Installation and use

### Windows

1. Install Python 3.10 or later from https://www.python.org/ (tick "Add python.exe to PATH" during installation).
2. Double-click `setup_windows.bat` in this `app` folder (only once; it installs PyTorch and other packages, which takes a few minutes).
3. Double-click `run_gui.bat` to start the program.

### macOS / Linux

```
python3 -m venv .venv
.venv/bin/pip install -r requirements_app.txt
.venv/bin/python restore_gui.py
```
(The GUI uses tkinter; on some Linux distributions install it with e.g. `sudo apt install python3-tk`.)

### Using the program

Select the `.hkl` file, the `.cif`/`.ins`/`.res` file, the model and the output file, then press **Restore**.
A `.ins`, `.res` or `.cif` file with the same name as the `.hkl` file is filled in automatically.
**Check input** shows the space group, cell, unit-cell contents and resolution read from the files.
One data set takes about 10 s on a CPU; a GPU is used automatically if available.

Options:

| Option | Meaning |
|---|---|
| Pre-completion input | The fifth input channel of the network. *Auto* uses the setting the model was trained with (sparse Patterson model for the final model, Patterson peak model for earlier models). |
| Laue symmetrisation | Average the predictions over the Laue group. *Auto* follows the training of the model. |
| Restore down to d_min | Resolution limit of the restored reflections. Blank = resolution of the measured data (not below 0.8 Å). |
| σ of restored reflections | Restored reflections have no measured σ. They get σ = *a*·I + *b* (default *a* = 0.3, *b* = median σ of the measured data), so that they enter the refinement with lower weight than measured data. Increase *a* to reduce their weight further. |
| Also write the measured reflections | Off: only the restored reflections are written. |
| Batch number of restored reflections | 0 = none. If the measured reflections carry batch numbers, the most common one is used. |

### Command line

```
python restore_cli.py data.hkl data.ins -m ../weights/final_grid16_sparse_input.pt -o data_restored.hkl
python restore_cli.py -h      # all options
```

## What the program does

The processing follows the evaluation code of the paper (`src/grid_data.py`, `src/grid_cf.py`):

1. The observations are averaged over Laue-equivalent reflections (rotations of the space group and Friedel pairs)
   and placed on the index grid of the model: the smallest cube |h|,|k|,|l| ≤ N, N = 8, 12 or 16, that holds all reflections with d ≥ 0.8 Å
   (N = 8 only for the earlier models). F(000) is taken from the composition.
2. A Wilson scale k and overall B are fitted to the measured reflections only, and the intensities are normalized,
   E² = I / (k ε Σf² exp(−2Bs²)).
3. The pre-completion (sparse Patterson model or Patterson peak model) is computed as the fifth network input.
4. The unrolled network (3D U-Net followed by three cycles with Patterson positivity, Laue symmetrized) predicts E² of the
   unmeasured reflections, which are converted back to intensities on the scale of the measured data.

`tests/check_grid16.py` (final model) and `tests/check_against_training.py` (earlier N = 8 models) check on simulated DAC data that the
program gives the same results as the evaluation path of the paper.

## Limitations and notes

- **Only reflections with |h|,|k|,|l| ≤ 16 and d ≥ 0.8 Å are restored** (≤ 8 with the earlier models).
  For cell edges longer than about 12.8 Å (6.4 Å with the earlier models), unmeasured reflections outside this range are not restored; their number is shown in the log.
  Measured reflections outside the grid or beyond 0.8 Å are written unchanged.
- Systematically absent reflections are not written. In the training data, absent reflections inside the measured region
  were flagged as measured; if the input file contains no absent reflections, the program infers this flag from the
  neighbouring measured reflections so that the network sees the same kind of input.
- The accuracy of the restored intensities depends on the crystal system and on the fraction of missing data
  (median R(I) of the restored reflections about 0.1–0.6 in the tests of the paper). Use the restored intensities as an aid for
  structure solution and Fourier maps; refine the final structure against the measured reflections only.
- Known model files (those in `weights/` and earlier training runs) are recognized automatically. For other models, put a
  file with the same name and the extension `.json` next to the model, e.g. `{"feature": "sparse", "laue": true}`, or choose
  the settings in the program.
