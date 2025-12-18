#!/bin/bash

# Threshold Tuning 스크립트 (경로 업데이트)

echo "=========================================="
echo "🎯 MGD Precision 개선 - Threshold Tuning"
echo "=========================================="

# Conda 환경 활성화
source ~/miniconda3/etc/profile.d/conda.sh
conda activate dolov12

# Python 캐시 삭제
export PYTHONDONTWRITEBYTECODE=1

# Tuning 실행
python 2_src/optimization/tune_thresholds.py

echo ""
echo "=========================================="
echo "✅ Tuning 완료!"
echo "📁 결과: mgd_threshold_tuning.csv"
echo "📁 결과: baseline_threshold_tuning.csv"
echo "=========================================="
