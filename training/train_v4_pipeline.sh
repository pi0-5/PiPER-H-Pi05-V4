#!/usr/bin/env bash

set -euo pipefail

WORK="$HOME/piper_pi05_work"
PROJECT="$WORK/piper-pi05-lora-main"
TOOLS="$WORK/v4_tools"
SOURCE="$WORK/datasets/pi05_demos_v4"
REPORT="$WORK/v4_tools/conversion_report_v4.json"
SITE="$SOURCE/site_validation.json"

CONFIG="pi05_piper_real_v4"
PYTHON="$PROJECT/.venv/bin/python"

MODE="${1:-check}"

export PYTHONPATH="$PROJECT/src"
export WANDB_MODE=disabled

cd "$PROJECT"

case "$MODE" in

check)
    echo "========== V4 ENVIRONMENT CHECK =========="

    df -h "$WORK"

    CUDA_VISIBLE_DEVICES="" "$PYTHON" -c '
from openpi.training import config
from openpi.training.data_loader import PiperV4CompleteWindows
c = config.get_config("pi05_piper_real_v4")
print("Config:", c.name)
print("Dataset:", c.data.repo_id)
print("Horizon:", c.model.action_horizon)
print("Window filter: OK")
'

    cd "$TOOLS"
    CUDA_VISIBLE_DEVICES="" "$PYTHON" -m unittest -v test_converter

    echo "ENVIRONMENT CHECK PASSED"
    ;;

audit)
    CUDA_VISIBLE_DEVICES="" "$PYTHON" \
        "$TOOLS/convert_piper_real_v4.py" \
        --source "$SOURCE" \
        --report "$REPORT"
    ;;

convert)
    CUDA_VISIBLE_DEVICES="" "$PYTHON" \
        "$TOOLS/convert_piper_real_v4.py" \
        --source "$SOURCE" \
        --report "$REPORT" \
        --site-validation "$SITE" \
        --convert
    ;;

norm)
    CUDA_VISIBLE_DEVICES="" "$PYTHON" \
        scripts/compute_norm_stats.py \
        --config-name "$CONFIG"
    ;;

train)
    : "${EXP_NAME:?Set EXP_NAME first}"
    : "${STEPS:?Set STEPS first}"
    : "${BATCH_SIZE:?Set BATCH_SIZE first}"

    if [ "${TRAIN_AUTHORIZED:-NO}" != "YES" ]; then
        echo "Training authorization required."
        exit 1
    fi

    STATS="$PROJECT/assets/$CONFIG/zhiku/piper_real_red_blue_v4/norm_stats.json"

    if [ ! -f "$STATS" ]; then
        echo "V4 normalization statistics missing."
        exit 1
    fi

    nvidia-smi

    mkdir -p logs

    "$PYTHON" scripts/train.py "$CONFIG" \
        --exp-name="$EXP_NAME" \
        --batch-size="$BATCH_SIZE" \
        --num-train-steps="$STEPS" \
        --no-wandb-enabled \
        2>&1 | tee "logs/${EXP_NAME}.log"
    ;;

*)
    echo "Usage: $0 {check|audit|convert|norm|train}"
    exit 1
    ;;
esac

echo "========== STAGE FINISHED =========="
