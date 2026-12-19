# Sigmoid Ball Forests

Core implementations: `sbf.py` and `R/load.R` (optional Rcpp backend via `sbf_compile()`).
The paper experiments use Python, C++17 and base R. Run from the repository root on Linux with Python 3.10+, R 4.4, GNU Make and g++.

```sh
python -m pip install -r requirements.txt
make
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
Rscript generate.R
python simulation.py selection 4
python simulation.py prediction 4
python simulation.py leaves 4
python simulation.py complete 1
python summarize.py
```

The integer is the worker count. Append `--pilot` to a simulation command for replication 1 only. Existing checkpoints in `results/` are reused. Use a fresh output directory after changing the design.

| Command | Paper experiment |
| --- | --- |
| selection | §4.1 top-five recovery and training impurity reduction, §4.4 bandwidth grid |
| prediction | §4.2 test losses and paired intervals, §4.4 bandwidth, pair budgets and root agreement, appendix reference reuse |
| leaves | §4.3 Fréchet and gradient-based predictions on fixed BF and SBF partitions |
| complete | §4.4 full-pair timing on the first three datasets per geometry |

Main SBF settings are m = n, Q = 256 and h = 0.1. Evaluation uses 512 common pairs at h = 0.1. CSV summaries use e = 1 (Gaussian), 2 (SPD), 3 (sphere). Recovery and agreement are proportions. Paired intervals require at least two replications. For timing, run prediction and complete with one worker each on the same machine. Timing depends on hardware.

## ADNI

Supply authorized, preprocessed data outside the repository. The input directory must contain `outputs/clinical_labels.csv` (subject_id, AGE, PTGENDER, PTEDUCAT, PTMARRY, DX_bl), `outputs/subjects.csv` (subject_id, phase) and `outputs/LData_raw_long.csv` (subject_id, landmark, x, y). Use the original clinical row order for the 1,516 participants and landmarks 1–50.

```sh
Rscript bags.R
python adni.py /path/to/data --workers 4
```

Use `--observed-only` to skip the 199 refits per predictor. Importance, permutation summaries and the first SBF tree are written to `results/adni/`. No participant data are distributed.
