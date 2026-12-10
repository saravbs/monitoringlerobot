#!/usr/bin/env bash
set -eo pipefail   # stop if phase 1 fails, so phase 2 never runs on a bad checkpoint

OUT=outputs/train/smolvla_libero_100k

# ---- Phase 1: steps 0 -> 50k ----
lerobot-train \
  --policy.path=lerobot/smolvla_base \
  --dataset.repo_id=lerobot/libero \
  --batch_size=32 \
  --steps=50000 \
  --save_freq=10000 \
  --policy.scheduler_decay_steps=100000 \
  --policy.scheduler_decay_lr=1e-5 \
  --policy.empty_cameras=1 \
  --rename_map='{"observation.images.image": "observation.images.camera1", "observation.images.image2": "observation.images.camera2"}' \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --output_dir=$OUT \
  --job_name=smolvla_libero_100k \
  2>&1 | tee smolvla_libero_phase1.log

# ---- Phase 2: resume from 50k -> 100k ----
lerobot-train \
  --config_path=$OUT/checkpoints/last/pretrained_model/train_config.json \
  --resume=true \
  --steps=100000 \
  2>&1 | tee smolvla_libero_phase2.log
