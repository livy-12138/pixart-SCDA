#!/usr/bin/env bash
# Launch PixArt-XL/2 512 full fine-tuning on the prepared COCO 2014 subset.
set -euo pipefail

source /root/private_data/pixart-dcu/activate.sh
cd "$(dirname "${BASH_SOURCE[0]}")"

accelerate launch --num_processes 1 train_scripts/train.py \
    configs/PixArt_xl2_coco2014_finetune_512.py "$@"
