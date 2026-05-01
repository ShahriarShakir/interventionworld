# InterventionWorld

A diagnostic benchmark for measuring whether learned world-model prediction error predicts downstream planning failure under controlled distribution shift in visual continuous control.

This anonymous repository provides the InterventionWorld code, configurations, and evaluation/diagnostic metadata used to reproduce the reported results. The full 3,000-episode offline pixel dataset is **not** stored here; it is regenerated locally from the provided scripts (see *Dataset generation* below).

## What is included

- Deterministic, metadata-tracked intervention wrappers for the DeepMind Control Suite (`interventionworld/envs/wrappers/`).
- Dataset-generation scripts and configurations that reproduce the 3,000-episode benchmark (`scripts/01_generate_dataset.py`, `configs/dataset_full.yaml`).
- Baseline implementations: DrQ-v2 agent, RSSM world model, and latent CEM planner (`interventionworld/baselines/`).
- Diagnostic analysis toolkit: drift slope, monotonicity, RAUC, and correlation analysis (`interventionworld/diagnostics/`).
- Small precomputed evaluation result files used to reproduce the headline numbers reported in the paper without re-running the full pipeline (`results/eval/`, `results/eval/diagnostics/`).

## What is not included

- The full 3,000-episode NPZ pixel dataset (~1.7 GB). Reviewers must regenerate it locally with the documented command.
- Trained baseline checkpoints. They are reproduced by running the training scripts.

## Repository layout

```
interventionworld/
  envs/          composable, deterministic, metadata-tracked DMControl wrappers
  dataset/       offline dataset construction, manifest, and validation utilities
  baselines/     DrQ-v2 agent, RSSM world model, and latent CEM planner
  diagnostics/   drift slope, monotonicity, RAUC, and correlation analysis
  utils/         logging, configuration, and small helpers
configs/         YAML configurations for dataset generation, training, evaluation
scripts/         numbered reproduction pipeline (00 ... 07)
tests/           unit tests for wrappers, configuration parsing, and metrics
results/         small precomputed evaluation CSV/JSON files used to reproduce
                 the summary statistics reported in the paper
DATASHEET.md     dataset documentation
LICENSE          MIT for code, CC-BY-4.0 for the (regenerated) dataset
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

Tested on Linux with Python 3.10/3.11. A single NVIDIA V100 (16 GB) GPU is sufficient end-to-end; the diagnostic scripts run on CPU.

Verify the import:

```bash
python -c "import interventionworld; print(interventionworld.__version__)"
```

## Reproduction pipeline

All paths in the default configurations are relative to the repository root.

1. Smoke-check the install:

   ```bash
   python scripts/00_smoke_env_check.py
   ```

2. Generate the 3,000-episode benchmark dataset (6 tasks * 2 policies * 25 (intervention, level) configurations * 10 episodes):

   ```bash
   python scripts/01_generate_dataset.py --config configs/dataset_full.yaml
   ```

   Output is written to `data/interventionworld/`. Expected size: approximately 1.7 GB across 300 NPZ files plus a CSV manifest.

3. Validate the generated dataset:

   ```bash
   python scripts/07_validate_dataset.py \
       --data_dir data/interventionworld \
       --manifest_path data/interventionworld/manifest.csv \
       --expected_episodes 3000
   ```

4. Train the DrQ-v2 baseline:

   ```bash
   python scripts/02_train_drq.py --config configs/baseline_drq.yaml
   ```

5. Train the RSSM world model:

   ```bash
   python scripts/03_train_world_model.py --config configs/baseline_world_model.yaml
   ```

6. Run the evaluation sweep over all (agent, task, intervention, severity) cells:

   ```bash
   python scripts/04_eval_sweep.py --config configs/eval_sweep.yaml
   ```

7. Run the diagnostic analysis (drift slope, monotonicity, correlation tests):

   ```bash
   python scripts/05_run_diagnostics.py
   ```

8. Generate figures and tables.

   The figure scripts can be run in two modes depending on whether you want to reproduce the paper numbers from the included precomputed results, or you have just regenerated evaluation outputs from scratch.

   **Case A — reproduce from the included precomputed results** (no full reproduction required):

   ```bash
   python scripts/06_make_figures.py  --eval_dir results/eval --output_dir results/figures
   python scripts/07_final_figures.py --eval_dir results/eval --fig_dir   results/figures
   ```

   **Case B — use freshly rerun evaluation outputs** (after running steps 4--7 above, which write to `outputs/eval/`):

   ```bash
   python scripts/06_make_figures.py  --eval_dir outputs/eval --output_dir outputs/figures
   python scripts/07_final_figures.py --eval_dir outputs/eval --fig_dir   outputs/figures
   ```

Total reproduction budget: approximately 18 GPU-hours plus 6 CPU-hours on a single V100.

## Precomputed result files

`results/eval/eval_drq_v2_all.csv` and `results/eval/eval_cem_planner_all.csv` are the exact data used to populate the main tables. `results/eval/diagnostics/` contains per-task drift summaries and correlation summaries in JSON. These small files are intentionally included so reviewers can reproduce the summary statistics without rerunning the full pipeline.

## Evaluation grid and seed policy

- 6 DMControl tasks: `cheetah_run`, `walker_walk`, `hopper_hop`, `finger_spin`, `cartpole_swingup`, `reacher_easy`.
- 8 interventions (4 dynamics, 4 observation), each at 3 severity levels (L1, L2, L3) plus a clean baseline (L0).
- Each agent (DrQ-v2, CEM Planner) is trained from a single fixed seed (`42`).
- Each (agent, task, intervention, level) cell is evaluated on 10 episodes with deterministic per-episode seeds.
- Configurations with $|R^{k,0}_t| < 1.0$ are excluded from RAUC and the correlation analysis to avoid division instability: this excludes `hopper_hop` for DrQ-v2 and both `hopper_hop` and `finger_spin` for the CEM planner.

Reported confidence intervals on RAUC and on drift--RAUC correlations are computed at the configuration level (10,000 bootstrap resamples) and capture within-configuration sampling noise. They do not capture between-seed variance, since only one training seed is used in the present release. This limitation is stated in the paper.

## Hardware and software notes

- Linux x86_64, Python 3.10 or 3.11, CUDA 11.8.
- A single NVIDIA V100 (16 GB) is sufficient end-to-end.
- All randomness is seeded; given the same configuration and seed the dataset and evaluation outputs are bit-reproducible up to nondeterministic GPU kernels.

## License

- Code: MIT, see `LICENSE`.
- Dataset (when regenerated): CC-BY-4.0, see `DATASHEET.md`.
- Third-party assets: DeepMind Control Suite (Apache-2.0), MuJoCo (Apache-2.0), DrQ-v2 reference implementation (MIT), credited in the paper.

## Maintenance

Bug reports, additional tasks, and additional baseline integrations are welcomed via the public repository. A versioned snapshot of the dataset will be archived on Zenodo after de-anonymization. The wrapper interface is intended to remain backwards-compatible across future releases.
