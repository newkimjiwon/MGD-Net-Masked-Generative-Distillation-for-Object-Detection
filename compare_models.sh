#!/bin/bash

# 모델 비교 스크립트 (경로 업데이트)

echo "=========================================="
echo "🔍 Baseline vs MGD 모델 비교"
echo "=========================================="

# Conda 환경 활성화
source ~/miniconda3/etc/profile.d/conda.sh
conda activate dolov12

# Python 캐시 삭제
export PYTHONDONTWRITEBYTECODE=1
find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true

# 비교 실행
python 2_src/analysis/compare_models.py

echo ""
echo "=========================================="
echo "✅ 비교 완료!"
echo "📁 결과 위치: 5_comparison/"
echo "=========================================="
