#!/bin/bash
# 새로운 Knowledge Distillation 학습 스크립트

source ~/miniconda3/etc/profile.d/conda.sh
conda activate dolov12

echo ""
echo "=========================================="
echo "🧹 Python 캐시 완전 삭제"
echo "=========================================="
find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
find . -type f -name "*.pyc" -delete 2>/dev/null || true

echo ""
echo "=========================================="
echo "🚀 DINOv2 Knowledge Distillation (λ=50)"
echo "=========================================="

# Python 캐시 생성 방지
export PYTHONDONTWRITEBYTECODE=1

python 2_src/train_kd.py
