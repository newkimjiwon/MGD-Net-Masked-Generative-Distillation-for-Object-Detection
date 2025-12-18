#!/bin/bash
# 새 환경에서 KD 학습 실행

source ~/miniconda3/etc/profile.d/conda.sh
conda activate dolov12_fresh

echo ""
echo "=========================================="
echo "🧹 Python 캐시 완전 삭제"
echo "=========================================="
find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
find . -type f -name "*.pyc" -delete 2>/dev/null || true

echo ""
echo "=========================================="
echo "🚀 DINOv2 KD Training (λ=50, Fresh Env)"
echo "=========================================="

export PYTHONDONTWRITEBYTECODE=1

python 2_src/train_kd.py
