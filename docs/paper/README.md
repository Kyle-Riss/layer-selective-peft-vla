# Paper materials — Layer-Selective PEFT of Pi-Zero VLA

크로스 임바디먼트 로봇 팔에서의 궤적 예측 및 제어를 위한 파이제로 VLA의 계층 선택적 PEFT
— *Layer-Selective PEFT of Pi-Zero VLA for Trajectory Prediction and Control on Cross-Embodiment Robot Arms*.
Journal of the Korea Society of Computer and Information, 31(11), 167–180, 2026.

## Main configuration

| Item | Value | Where |
|---|---|---|
| Config | `pi05_magician_e6_lspeft` (trained as `pi05_e6_v23_lora`, "v23") | `src/openpi/training/config.py` |
| Base model | π0.5 base (`gs://openpi-assets/checkpoints/pi05_base`) — the paper calls the family "Pi-Zero" | `weight_loader` |
| Language backbone (Gemma 2B) | frozen | `freeze_filter_v4_combined_lora()` |
| Vision encoder (SigLIP) | LoRA r=16, α=16 on blocks 18–26 | `vision_lora_layer_range=(18, 26)` |
| Action expert (Gemma 300M) | LoRA r=16 on all 18 layers | `action_expert_variant="gemma_300m_lora_r16"` |
| Robot-specific layers | trained in full (`action_in_proj`, `action_out_proj`, `time_mlp`) | |
| Steps / batch | 20,000 / 8, cosine decay | |
| Checkpoint used | step 19999 | |

## Data

| Item | Value |
|---|---|
| Dataset | `Kyle-Riss/dobot_e6_pick_place_orange_v16` (LeRobot) |
| Size | 198 episodes, 42,495 frames (idle frames removed), 16 Hz |
| Cameras | HIK (front) → `base_0_rgb`, ZED (side) → `left_wrist_0_rgb`, 224 × 224 |
| Action | joint **deltas** (6) + absolute gripper (1); no inverse kinematics |
| State | not an input to the model (π0.5 with `discrete_state_input=False`) |
| Prompts | per-frame phase prompts (approach / pick up / lift / move / place / release, left or right; 10 distinct strings) |
| Converter | `examples/e6/convert_e6_v16_to_lerobot.py` |

## Reproduce

```bash
uv run scripts/compute_norm_stats.py --config-name pi05_magician_e6_lspeft
# the config reads stats from assets/pi05_e6_v17_lora/ (where the paper run kept them)
mkdir -p assets/pi05_e6_v17_lora && cp -r assets/pi05_magician_e6_lspeft/Kyle-Riss assets/pi05_e6_v17_lora/
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 uv run scripts/train.py pi05_magician_e6_lspeft --exp-name lspeft
# export for the robot (see peft-lora-fold)
JAX_PLATFORMS=cpu uv run ../peft-lora-fold/convert/convert_jax_to_pytorch_lora_merged.py \
    --checkpoint-dir checkpoints/pi05_magician_e6_lspeft/lspeft/19999 \
    --config-name pi05_magician_e6_lspeft --output-path <out_dir>
```

## Reported results (from the paper)

Deployed on an NVIDIA Jetson AGX Orin with a physical Dobot Magician E6: object recognition
92.1 % (including a new object), colour discrimination 100 %, pick-and-place 90 %, with about
0.44 % of the parameters trained. All experiments were run on one robot in one environment.

## Notes for readers of the paper

Checked against the training records: the base model is π0.5; the dataset is the 198-episode
set above; actions are joint deltas; joint state is not fed to the model.

- **Trainable parameters (≈0.44 %).** The paper counts the robot-specific input/output layers
  in the Pi-Zero (π0) layout (state projection and a 2048→1024 time MLP), giving
  14,970,912 parameters. Counted on the π0.5 config in this repository, the same layers come to
  2,165,792 and the total to 13,888,544 (≈0.41 %). The vision (663,552) and action-expert
  (11,059,200) LoRA counts are the same in both.
- **Table 2 trials.** Each configuration was run 20 times and judged by visual inspection. The
  timing log in the inference repository (`docs/metrics_arm1_band_ablation_20260529.txt`) covers
  only the timed subset of those runs (4–6 per configuration), from which the reported times and
  inference counts are computed.
- **Action space.** Sections III.1.2 and III.5.2 of the paper describe an interface in which the
  policy outputs absolute end-effector poses `[X, Y, Z, Rx, Ry, Rz, suction]` in the robot base
  frame, and each pose is converted to joint angles by MoveIt 2 IK on the Jetson. The v23
  checkpoint and the v16 dataset released here use joint deltas (`dj1`–`dj6`, up to about 2.4°
  per step) and an absolute gripper command, so no IK is needed to run them.

## Citation

```bibtex
@article{lspeft_vla_2026,
  title   = {Layer-Selective {PEFT} of {Pi-Zero} {VLA} for Trajectory Prediction and Control on Cross-Embodiment Robot Arms},
  author  = {Ha, Yubeen and Choi, In-Yeop},
  journal = {Journal of the Korea Society of Computer and Information},
  volume  = {31},
  number  = {11},
  pages   = {167--180},
  year    = {2026}
}
```
