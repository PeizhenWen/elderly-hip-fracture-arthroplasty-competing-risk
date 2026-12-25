# Cemented fixation and acetabular replacement after displaced femoral neck fracture: randomised trial meta-analyses and a risk-table-constrained WHiTE 5 restricted mean survival time analysis

Reproducible trial-level meta-analysis scripts, risk-table-constrained Kaplan-Meier reconstruction and restricted mean survival time (RMST) analyses in Python and R (`metafor`, `survRM2`), figure-generation code, and frozen summary tables accompanying the study above. All inputs derive exclusively from published randomized trial reports and public registries.

## Contents

### `code/`
- `code/01_reconstruct_and_model.py`
- `code/02_r_metafor_and_rmst.R`
- `code/03_generate_figures.py`
- `code/exact_horizon.py`

### `results/`
- `results/ipd_white5_os_12m.csv`
- `results/master_results.json`
- `results/meta_inputs_v32.json`
- `results/r_metafor_rmst_results.json`
- `results/track_a_trials_verified.csv`
- `results/track_b_published_horizons.csv`
- `results/track_b_trials_verified.csv`
- `results/white5_monthly_qa.csv`

### `environment/`
- `environment/manifest_sha256.json`
- `environment/python_environment.txt`
- `environment/r_session_info.txt`

## Reproduction

1. Install the Python and R dependencies recorded in `environment/python_environment.txt` and `environment/r_session_info.txt`.
2. Verify file integrity against `environment/manifest_sha256.json`.
3. Execute the data-acquisition, statistical analysis, cross-verification, and figure-generation scripts in order:

```bash
python3 code/01_reconstruct_and_model.py
Rscript code/02_r_metafor_and_rmst.R
python3 code/03_generate_figures.py
```

## License

Released under the MIT License. See `LICENSE` for details.
