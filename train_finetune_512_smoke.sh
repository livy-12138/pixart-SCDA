#!/usr/bin/env bash
# 20-step smoke test of the PixArt-XL/2 512 fine-tuning pipeline.
set -euo pipefail

source /root/private_data/pixart-dcu/activate.sh
cd "$(dirname "${BASH_SOURCE[0]}")"

accelerate launch --num_processes 1 train_scripts/train.py \
    configs/PixArt_xl2_coco2014_finetune_512_smoke.py "$@"
