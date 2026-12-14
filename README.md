# Layer-Selective PEFT of Pi-Zero VLA for Trajectory Prediction and Control on Cross-Embodiment Robot Arms

Training code for the paper (Journal of the Korea Society of Computer and Information, 31(11), 2026).
A pretrained π0.5 vision-language-action model is moved to a new robot — the Dobot Magician E6,
a 6-DoF arm — by training only selected layers: the language backbone stays frozen, LoRA is
applied to vision-encoder blocks 18–26 and to every layer of the action expert, and the
robot-specific input/output layers are trained in full (about 0.44 % of the parameters).
Built on [Physical Intelligence's openpi](https://github.com/Physical-Intelligence/openpi).

Paper details, data, reproduction and citation: [`docs/paper/`](docs/paper/README.md).

## Pipeline and companion repositories

| Stage | Repository |
|---|---|
| Data collection (Dobot E6, HIK + ZED) | [`dobot-xarm-datacollect`](https://github.com/Kyle-Riss/dobot-xarm-datacollect) at tag `paper1-kci2026` |
| **Training** | this repository |
| JAX → PyTorch export (LoRA folding) | [`peft-lora-fold`](https://github.com/Kyle-Riss/peft-lora-fold) at tag `paper1-kci2026` |
| On-robot inference (Jetson AGX Orin, ROS 2) | [`layer-selective-peft-vla-inference`](https://github.com/Kyle-Riss/layer-selective-peft-vla-inference) |

## Hardware

| Component | Spec |
|---|---|
| Training GPU | NVIDIA RTX A5000 (24 GB) |
| Robot | Dobot Magician E6 (6-DoF) with vacuum gripper |
| Cameras | HIKRobot (front) → `base_0_rgb`, ZED (side) → `left_wrist_0_rgb`, 224 × 224 |
| Inference | NVIDIA Jetson AGX Orin |

## Install

Ubuntu 22.04 and [uv](https://docs.astral.sh/uv/).

```bash
git clone --recurse-submodules https://github.com/Kyle-Riss/layer-selective-peft-vla.git
cd layer-selective-peft-vla
GIT_LFS_SKIP_SMUDGE=1 uv sync
GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .
```

LoRA training needs more than 22.5 GB of GPU memory.

## Data

LeRobot dataset `Kyle-Riss/dobot_e6_pick_place_orange_v16`: 198 episodes, 42,495 frames, 16 Hz.

| Field | Shape | Meaning |
|---|---|---|
| `exterior_image_1_left` | (224, 224, 3) | HIK front camera |
| `exterior_image_2_left` | (224, 224, 3) | ZED side camera |
| `state` | (7,) | `[j1 … j6, gripper]`, joint angles in degrees (not fed to the model) |
| `action` | (7,) | joint **deltas** in degrees (6) + absolute gripper command (1) |
| `prompt` | str | per-frame phase prompt: approach / pick up / lift / move / place / release, left or right (10 distinct strings) |

```bash
uv run examples/e6/convert_e6_v16_to_lerobot.py --help
```

## Train

```bash
uv run scripts/compute_norm_stats.py --config-name pi05_magician_e6_lspeft
# The config reads its stats from assets/pi05_e6_v17_lora/ (the directory the paper run used),
# while compute_norm_stats.py writes to assets/<config name>/. Copy them across:
mkdir -p assets/pi05_e6_v17_lora && cp -r assets/pi05_magician_e6_lspeft/Kyle-Riss assets/pi05_e6_v17_lora/
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 uv run scripts/train.py pi05_magician_e6_lspeft --exp-name lspeft
```

`pi05_magician_e6_lspeft` is the paper's configuration (20,000 steps, batch 8). It was trained
under the name `pi05_e6_v23_lora` ("v23"), which still resolves through
`LEGACY_CONFIG_ALIASES`. The other `pi05_e6_v*` configs are the vision-LoRA layer-band and
action-parameterisation ablations behind it.

## Acknowledgments

A fork of [Physical-Intelligence/openpi](https://github.com/Physical-Intelligence/openpi); the π0 / π0.5
architectures, training infrastructure and base checkpoints are from the Physical Intelligence team.
Apache-2.0; Gemma weights are subject to `LICENSE_GEMMA.txt`.
