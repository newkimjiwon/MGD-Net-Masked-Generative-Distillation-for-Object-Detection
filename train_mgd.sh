#!/bin/bash

# MGD 학습 스크립트 (경로 업데이트)

echo "=========================================="
echo "🧹 Python 캐시 삭제"
echo "=========================================="

# Python 캐시 삭제
export PYTHONDONTWRITEBYTECODE=1
find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true

echo ""
echo "=========================================="
echo "🎯 MGD Training (λ=5.0, mask=40%)"
echo "=========================================="

# Conda 환경 활성화
source ~/miniconda3/etc/profile.d/conda.sh
conda activate dolov12

# MGD 학습 실행
python 2_src/mgd/train_mgd.py

echo ""
echo "=========================================="
echo "✅ MGD 학습 완료!"
echo "📁 결과 위치: 4_runs/detect/yolo11s_mgd_lambda5_mask40_optimized"
echo "=========================================="
