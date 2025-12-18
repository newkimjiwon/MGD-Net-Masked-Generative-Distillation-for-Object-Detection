#!/bin/bash
# DINOv2 → YOLO11-s 지식 증류 학습 스크립트

source ~/miniconda3/etc/profile.d/conda.sh
conda activate dolov12

python 2_src/train_distillation.py \
  --data 1_data/Fruits-detection/data.yaml \
  --model yolo11s.pt \
  --imgsz 640 \
  --epochs 50 \
  --batch 16 \
  --name yolo11s_dinov2_kd_50e
