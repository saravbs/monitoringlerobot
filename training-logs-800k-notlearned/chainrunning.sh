#!/bin/bash

set -euo pipefail

CURRENT=50000
FINAL=800000
INCREMENT=75000

OUTPUT_DIR="outputs/train/smolvla_libero"

while [ $CURRENT -lt $FINAL ]; do

    NEXT=$((CURRENT + INCREMENT))

    # Checkpoint directory uses 6 digits: 050000, 125000, 200000, ...
    CHECKPOINT=$(printf "%06d" "$CURRENT")

    CONFIG_PATH="${OUTPUT_DIR}/checkpoints/${CHECKPOINT}/pretrained_model/train_config.json"

    LOG_FILE="smolvla_training$((NEXT / 1000))k.log"

    echo "=========================================="
    echo "Previous checkpoint: ${CURRENT}"
    echo "Checkpoint folder:   ${CHECKPOINT}"
    echo "Next target:         ${NEXT}"
    echo "Config path:         ${CONFIG_PATH}"
    echo "Log file:            ${LOG_FILE}"
    echo "=========================================="

    if [ ! -f "$CONFIG_PATH" ]; then
        echo "ERROR: Checkpoint not found:"
        echo "$CONFIG_PATH"
        exit 1
    fi

    lerobot-train \
      --config_path="${CONFIG_PATH}" \
      --dataset.repo_id=lerobot/libero \
      --batch_size=32 \
      --steps="${NEXT}" \
      --resume=true \
      --output_dir="${OUTPUT_DIR}" \
      --job_name="smolvla_libero_training_${NEXT}k" \
      --policy.device=cuda \
      --policy.push_to_hub=false \
      --rename_map='{"observation.images.image": "observation.images.camera1", "observation.images.image2": "observation.images.camera2"}' \
      --policy.empty_cameras=1 \
      2>&1 | tee "${LOG_FILE}"

    CURRENT=$NEXT

done

echo "=========================================="
echo "Training completed: ${FINAL} steps"
echo "=========================================="
