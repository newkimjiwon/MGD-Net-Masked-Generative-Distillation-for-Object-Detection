#!/bin/bash
# DINOv2 → YOLO11-s 지식 증류 학습 (lambda=50)
# Python 캐시 초기화 후 실행

source ~/miniconda3/etc/profile.d/conda.sh
conda activate dolov12

echo "=========================================="
echo "Python 캐시 초기화 중..."
echo "=========================================="
find 2_src -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
find 2_src -type f -name "*.pyc" -delete 2>/dev/null || true

echo ""
echo "=========================================="
echo "DINOv2 Knowledge Distillation (λ=50)"
echo "=========================================="

# Python이 모듈을 다시 로드하도록 PYTHONDONTWRITEBYTECODE 설정
export PYTHONDONTWRITEBYTECODE=1

python 2_src/train_distillation.py
