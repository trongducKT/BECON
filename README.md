<p align="center">
  <a href="https://soict.hust.edu.vn/en/">
    <img src="assets/hust-soict-logo.png" alt="HUST - School of Information and Communications Technology" height="52" align="middle">
  </a>
  &emsp;&emsp;
  <a href="https://neurips.cc/">
    <img src="assets/neurips-logo.png" alt="NeurIPS" width="112" align="middle">
  </a>
  &emsp;&emsp;
  <img src="assets/Logo.png" alt="OptiTech research group" width="130" align="middle">
</p>

<h1 align="center">[NeurIPS 2026] BECON</h1>

<h3 align="center">
  BECON: Belief-Conditioned Constrained Multi-Objective Reinforcement Learning<br>
  under Drifting Preferences and Budgets
</h3>

<p align="center">
  <strong>The Fortieth Annual Conference on Neural Information Processing Systems</strong>
</p>

<p align="center">
  <strong>Bui Trong Duc</strong> &nbsp;&middot;&nbsp; <strong>Huynh Thi Thanh Binh</strong><br>
  School of Information and Communications Technology<br>
  Hanoi University of Science and Technology, Vietnam
</p>

<p align="center">
  <a href="https://openreview.net/forum?id=NKKhc57p17"><strong>Paper</strong></a>
  &nbsp;&middot;&nbsp;
  <a href="assets/19659_BECON_Belief_Conditioned.pdf"><strong>PDF</strong></a>
  &nbsp;&middot;&nbsp;
  <a href="assets/becon_poster.pdf"><strong>Poster</strong></a>
  &nbsp;&middot;&nbsp;
  <a href="#citation"><strong>Citation</strong></a>
</p>

---

## Overview

Preferences and safety budgets can change during deployment, while the task signals available to an agent may be noisy or delayed. BECON addresses this setting through a history-conditioned belief over the latent task context. Uncertainty-dependent gates fuse belief-derived preferences and budgets with the exposed task signals. The fused context conditions the policy, multi-objective critics, cost model, and a context-dependent Lagrange multiplier.

<p align="center">
  <img src="assets/OverviewProposedAlgorithm.png" alt="BECON framework: history-conditioned belief inference, uncertainty-gated task fusion, and constrained actor-critic learning" width="960">
</p>

## Setup

Run commands from the repository root. The experiment scripts use Bash; use Linux or WSL for these commands. Python 3.10 is used by the supplied development environment.

Create an environment and install the BECON dependencies:

```bash
conda create -n becon python=3.10 -y
conda activate becon
python -m pip install -r requirements.txt
```

Building input data is available under `C-MORL/environments/building/data/`.

For GPU training, use a PyTorch installation compatible with your CUDA environment and set `DEVICE=cuda:0` in the commands below.

## Quick start

Train BECON on Ant-2d with one seed:

```bash
ALGORITHMS=becon ENV_IDS=MO-Ant-2d SEEDS=1 DEVICE=cpu \
  bash experiments/run_locomotion.sh
```

Run the benchmark suites:

```bash
ALGORITHMS=becon bash experiments/run_locomotion.sh
ALGORITHMS=becon bash experiments/run_building.sh
```

The default seed list is `1 2 3 4 5`. The shared training budget is `1,000,000` environment steps. Override settings through environment variables, for example:

```bash
ALGORITHMS=becon ENV_IDS=MO-HalfCheetah-2d SEEDS="1 2" \
  DEVICE=cuda:0 TOTAL_STEPS=1000000 \
  bash experiments/run_locomotion.sh
```

Additional controls include `EVAL_INTERVAL`, `SAVE_INTERVAL`, `EVAL_EPISODES`, `BUDGET`, `ACTION_COST_COEF`, `RESULTS_BASE`, and `RESULT_ROOT`. Check each study script for its specific settings. Experiment launchers disable remote W&B logging by default.

## Paper experiments

| Experiment | Script under `experiments/` |
| --- | --- |
| Main locomotion comparison | `run_locomotion.sh` |
| Main Building-9d comparison | `run_building.sh` |
| Locomotion task-drift comparison | `run_drift_comparison.sh` |
| Building-9d task-drift comparison | `run_building_drift_comparison.sh` |
| Drift evaluation of saved locomotion baseline checkpoints | `eval_locomotion_checkpoints_drift.sh` |
| Constraint-tightness sensitivity | `eval_budget_sweep.sh` |
| Component ablation | `run_becon_ablation.sh` |
| History-encoder architecture ablation | `run_arch_ablation.sh` |
| History length sensitivity | `run_selected_sensitivity_history_length.sh` |
| Fusion mixing sensitivity | `run_selected_sensitivity_intent_mix.sh` |
| Preference drift sensitivity | `run_selected_sensitivity_preference_drift.sh` |
| Context-dependent dual ablation | `run_context_dual_ablation_drift.sh` |

`common.sh` and `selected_sensitivity_lib.sh` provide shared Bash functions for these runners.

Run the BECON ablation studies directly:

```bash
bash experiments/run_becon_ablation.sh
bash experiments/run_arch_ablation.sh
bash experiments/run_context_dual_ablation_drift.sh
```

Use `VARIANTS`, `BELIEF_ENCODERS`, `ENV_IDS`, and `SEEDS` to select subsets where supported. The two `eval_*.sh` scripts evaluate existing checkpoints; set `SOURCE_ROOT` to their training output tree. Missing checkpoints are reported as skips.

The comparison runners support `ALGORITHMS="becon cola q_pensieve cmorl gpi_ls"`. To run a baseline, install its additional dependencies first: package lists are provided in `COLA/requirements.txt`, `Q-Pensieve/requirements.txt`, and `GPI_LS/requirements.txt`; C-MORL supplies its own environment YAML files and bundled PPO implementation.

## Outputs and evaluation

Default training output roots are `comparison_runs/locomotion` and `comparison_runs/building`. Runs are separated by environment, seed, and algorithm. Evaluation exports include `test_config.json` and `eval_step_<step>.json`; BECON also saves `checkpoint_<step>.pt` files.

Reported metrics include feasible hypervolume, feasible utility, mean cost, and violation rate. Task-drift evaluation additionally reports scalarized return per step and post-change utility.

Re-evaluate a BECON checkpoint:

```bash
python -m BECON.eval_checkpoint \
  --checkpoint path/to/checkpoint_1000000.pt \
  --device cpu
```

Aggregate generated evaluation files:

```bash
python experiments/summarize_comparison_runs.py --root comparison_runs/locomotion
python experiments/summarize_becon_ablation.py --root comparison_runs/ablation/becon
```

## Repository structure

```text
BECON/          Proposed model, trainer, evaluation, and environments
comparison/     Shared benchmark adapters and evaluation utilities
experiments/    Paper experiment runners and result aggregation
COLA/           COLA comparison implementation
Q-Pensieve/     Q-Pensieve comparison implementation
C-MORL/         C-MORL, Building input data, and bundled dependencies
GPI_LS/         GPI-LS comparison implementation
tests/          Regression tests
```

## Funding

This research was funded by Hanoi University of Science and Technology under project code **T2025-TN-005**.

## Citation

If you use this work, please cite:

```bibtex
@inproceedings{duc2026becon,
  title={{BECON}: Belief-Conditioned Constrained Multi-Objective Reinforcement Learning under Drifting Preferences and Budgets},
  author={Bui Trong Duc and Huynh Thi Thanh Binh},
  booktitle={The Fortieth Annual Conference on Neural Information Processing Systems},
  year={2026},
  url={https://openreview.net/forum?id=NKKhc57p17}
}
```

## Third-party code

We acknowledge the authors of COLA, Q-Pensieve, C-MORL, GPI-LS/MORL-Generalization, OpenAI Baselines, and the bundled PyTorch A2C/PPO/ACKTR/GAIL implementation. License files:

- [COLA license](COLA/LICENSE)
- [Q-Pensieve license](Q-Pensieve/LICENSE)
- [OpenAI Baselines license](C-MORL/externals/baselines/LICENSE)
- [PyTorch A2C/PPO/ACKTR/GAIL license](C-MORL/externals/pytorch-a2c-ppo-acktr-gail/LICENSE)
