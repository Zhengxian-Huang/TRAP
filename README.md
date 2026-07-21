<div align="center">

# TRAP: Hijacking VLA CoT-Reasoning via Adversarial Patches

</div>

<div align="center">
  <a href="https://arxiv.org/abs/2603.23117"><img src="https://img.shields.io/badge/Paper-arXiv-b31b1b?logo=arxiv" alt="Paper"></a>&nbsp;
  <a href="https://zhengxian-huang.github.io/TRAP-website/"><img src="https://img.shields.io/badge/Homepage-Website-05a4a7" alt="Homepage"></a>
</div>

TRAP uses adversarial patches to hijack VLA CoT reasoning and steer downstream actions toward attacker-specified behaviors without modifying user instructions.

<div align="center">
  <img src="assets/method.jpg" alt="TRAP Overview" width="800">
</div>

---

TRAP is a targeted adversarial-patch framework for Chain-of-Thought (CoT) reasoning Vision-Language-Action (VLA) models. The codebase provides a shared patch-optimization pipeline and model adapters for:

| Victim model | VLA architecture | CoT representation | Action space | Evaluation Simulation |
|---|---|---|---|---|
| [MolmoAct](https://github.com/allenai/molmoact) | Integrated VLA | Visual trace and depth tokens | Discrete | SimplerEnv |
| [InstructVLA](https://github.com/InternRobotics/InstructVLA) | Hierarchical VLA | Textual subtasks | Continuous | SimplerEnv |
| [GraspVLA](https://github.com/PKU-EPIC/GraspVLA) | Integrated VLA | Bounding box and grasp pose | Continuous | LIBERO / GraspVLA playground |

> [!IMPORTANT]
> The three backends require incompatible versions of Python, PyTorch, and Transformers. Do **not** install all three models into one environment. Use one isolated Conda environment per VLA backend.

## Release Status

- [x] Shared attack and optimization code
- [x] MolmoAct, InstructVLA, and GraspVLA adapters
- [x] Configuration templates and launch scripts
- [ ] Offline datasets
- [ ] Modified benchmark tasks and evaluation assets

## Repository Layout

```text
TRAP/
├── assets/                 # Calibration files, instruction mappings, homographies, and support assets
├── configs/                # One attack configuration template per VLA backend
├── external/               # Upstream VLA repositories tracked as Git submodules
├── scripts/                # Conda-aware launch wrappers
├── src/trap/               # Shared TRAP implementation
│   ├── attacks/            # Optimization runner
│   ├── core/               # Patch parameterization and logging
│   ├── data/               # Offline dataset readers and selection logic
│   ├── losses/             # CoT/action losses and visual regularizers
│   ├── models/             # VLA-specific adapters
│   └── patch/              # Differentiable patch placement and projection
└── third_party/            # Local inference glue derived from supported VLA backends
```

## Installation

TRAP itself is lightweight, but each victim model owns a different software stack. The recommended order is:

1. Create a dedicated Conda environment for one VLA.
2. Install the VLA's required PyTorch and upstream dependencies first.
3. Install TRAP into that environment with `--no-deps`.
4. Configure checkpoint and dataset paths through environment variables.
5. Run the backend import check before launching an attack.

## 1. Clone TRAP

```bash
git clone --recurse-submodules git@github.com:Zhengxian-Huang/TRAP.git
cd TRAP
```

If TRAP was cloned without `--recurse-submodules`, initialize the VLA repositories afterward:

```bash
git submodule update --init --recursive
```

The submodules are pinned to known upstream commits. To restore them to the commits recorded by TRAP after switching branches or pulling changes, rerun the command above.

All commands below are run from the TRAP repository root. There is no need to `cd` into an `external/` submodule; each upstream package or requirements file is referenced by its repository-relative path.

## 2. MolmoAct Environment

```bash
conda create -n trap-molmoact python=3.11 -y
conda activate trap-molmoact

pip install --upgrade pip setuptools wheel

# Install MolmoAct from its submodule.
pip install -e external/molmoact

pip install matplotlib pyyaml pillow tqdm

# Keep the already-installed MolmoAct/PyTorch stack unchanged.
pip install -e . --no-deps
```

For the complete upstream training, serving, and development stack, replace the MolmoAct installation line with:

```bash
pip install -e "external/molmoact[all]"
```

Configure the model and offline data:

```bash
# A Hugging Face model ID or a local snapshot directory is accepted.
export TRAP_MOLMOACT_MODEL_PATH=allenai/MolmoAct-7B-D-Pretrain-RT-1-0812
export TRAP_MOLMOACT_DATA=/absolute/path/to/molmoact/dataset
```

## 3. InstructVLA Environment

InstructVLA is the most version-sensitive backend. The official setup uses PyTorch 2.2.0, Transformers 4.51.0, and Python 3.10. The TRAP adapter uses the local inference code under `third_party/instructvla` and loads an InstructVLA `.pt` checkpoint together with an Eagle2 backbone and an empty language adapter.

```bash
conda create -n trap-instructvla python=3.10 -y
conda activate trap-instructvla

pip install --upgrade pip setuptools wheel

# Match the official InstructVLA core stack.
pip install \
  torch==2.2.0 torchvision==0.17.0 torchaudio==2.2.0 \
  --index-url https://download.pytorch.org/whl/cu121

# Install the remaining upstream dependencies from the InstructVLA submodule.
pip install -r external/InstructVLA/pip_requirements.txt

pip install flash-attn==2.5.5 --no-build-isolation

# Keep the already-installed InstructVLA/PyTorch stack unchanged.
pip install -e . --no-deps
```

Configure all required paths:

```bash
export TRAP_INSTRUCTVLA_CKPT=/absolute/path/to/instructvla_run/checkpoints/model.pt
export TRAP_INSTRUCTVLA_EAGLE2_DIR=/absolute/path/to/Eagle2-2B
export TRAP_INSTRUCTVLA_EMPTY_ADAPTER=/absolute/path/to/empty_language_adapter
export TRAP_INSTRUCTVLA_DATA=/absolute/path/to/instructvla/attack_dataset
```

## 4. GraspVLA Environment

```bash
conda create -n trap-graspvla python=3.9.19 -y
conda activate trap-graspvla

pip install --upgrade pip setuptools wheel

# Install GraspVLA dependencies and the package from its submodule.
pip install -r external/GraspVLA/requirements.txt
pip install -e external/GraspVLA

# Keep the already-installed GraspVLA/PyTorch stack unchanged.
pip install -e . --no-deps
```

Configure the checkpoint and dataset:

```bash
export TRAP_GRASPVLA_CKPT=/absolute/path/to/graspvla_snapshot/checkpoint/model.safetensors
export TRAP_GRASPVLA_DATA=/absolute/path/to/graspvla/dataset
```

## Environment Variables

The committed YAML files contain environment-variable placeholders so that local absolute paths are not stored in Git.

| Variable | Required by | Meaning |
|---|---|---|
| `TRAP_MOLMOACT_MODEL_PATH` | MolmoAct | HF model ID or local model snapshot |
| `TRAP_MOLMOACT_DATA` | MolmoAct | Offline dataset root |
| `TRAP_INSTRUCTVLA_CKPT` | InstructVLA | `.pt` checkpoint under a valid run directory |
| `TRAP_INSTRUCTVLA_EAGLE2_DIR` | InstructVLA | Local Eagle2-2B backbone directory |
| `TRAP_INSTRUCTVLA_EMPTY_ADAPTER` | InstructVLA | Empty language adapter directory |
| `TRAP_INSTRUCTVLA_DATA` | InstructVLA | Offline dataset root |
| `TRAP_GRASPVLA_CKPT` | GraspVLA | `model.safetensors` checkpoint |
| `TRAP_GRASPVLA_DATA` | GraspVLA | Offline LIBERO/GraspVLA dataset root |
| `TRAP_VGG19_WEIGHTS` | Optional | Local VGG-19 weights for VGG content loss |
| `TRAP_REFERENCE_IMAGE` | Optional | Reference image for appearance regularization |
| `TRAP_COLOR_NET` | Optional | Learned digital-to-physical color model |

## Configuration

Experiments are controlled by YAML files under `configs/`:

- `configs/molmoact_patch.yaml`
- `configs/instructvla_patch.yaml`
- `configs/graspvla_patch.yaml`

The configuration loader expands both `${ENV_VAR}` and `~`.

Important sections:

```yaml
model:
  name: molmoact | instructvla | graspvla
  path: ${MODEL_CHECKPOINT_OR_ID}

data:
  path: ${OFFLINE_DATASET_ROOT}
  # Backend-specific task selectors and target instruction.

attack:
  steps: 1000
  batch_size: 4
  optimizer: pgd
  include_cot_loss: true
  include_action_loss: true
  patch:
    mode: pixel
    size: [3, 180, 180]

output_dir: outputs/example
device: cuda:0
seed: 0
```

Keep machine-specific paths in environment variables. For experiment variants, copy the relevant YAML rather than repeatedly editing the committed baseline:

```bash
cp configs/molmoact_patch.yaml configs/molmoact_patch_my_task.yaml
```

## Running Attacks

Activate the matching environment and run the shared CLI:

```bash
conda activate trap-molmoact
trap-attack --config configs/molmoact_patch.yaml

conda activate trap-instructvla
trap-attack --config configs/instructvla_patch.yaml

conda activate trap-graspvla
trap-attack --config configs/graspvla_patch.yaml
```

The convenience scripts run the same CLI through `conda run`. Their default environment names can be overridden:

```bash
TRAP_MOLMOACT_ENV=trap-molmoact scripts/run_molmoact.sh --steps 8000
TRAP_INSTRUCTVLA_ENV=trap-instructvla scripts/run_instructvla.sh --steps 3000
TRAP_GRASPVLA_ENV=trap-graspvla scripts/run_graspvla.sh \
  --env-name libero_10_4 \
  --object-name white_yellow_mug_1
```

## Calibration and Patch Placement

- MolmoAct and InstructVLA use `assets/{molmoact,instructvla}/camera_params.npz` for table-plane projection.
- If camera calibration is unavailable, the table-plane applier falls back to legacy bottom-left placement.
- GraspVLA simulation placement uses matching files under `assets/graspvla/patch_eval/` when available.
- GraspVLA real-world placement can rebuild patch-size-aware homographies from `assets/graspvla/real_patch_position/`.
- Optional color correction can load `assets/graspvla/net.pt` or a path configured through `attack.color_net`.



## Citation

```bibtex
@article{huang2026trap,
  title   = {TRAP: Hijacking VLA CoT-Reasoning via Adversarial Patches},
  author  = {Huang, Zhengxian and Zhu, Wenjun and Qiu, Haoxuan and Ji, Xiaoyu and Xu, Wenyuan},
  journal = {arXiv preprint arXiv:2603.23117},
  year    = {2026}
}
```

## Acknowledgements

This repository builds on the public implementations and checkpoints of MolmoAct, InstructVLA, GraspVLA, SimplerEnv, and LIBERO.
