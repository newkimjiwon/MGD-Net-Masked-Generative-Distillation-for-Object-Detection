#!/bin/bash
# MGD Ablation Study: 다양한 하이퍼파라미터 조합 실험

source ~/miniconda3/etc/profile.d/conda.sh
conda activate dolov12

echo ""
echo "=========================================="
echo "🔬 MGD Ablation Study"
echo "=========================================="
echo ""

# Python 캐시 삭제
echo "🧹 캐시 삭제..."
find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
find . -type f -name "*.pyc" -delete 2>/dev/null || true

export PYTHONDONTWRITEBYTECODE=1

# 실험 1: Lambda 값 변화 (mask_ratio=0.6 고정)
echo ""
echo "=========================================="
echo "실험 1: Lambda 값 변화"
echo "=========================================="

# Lambda = 1.0 (보수적)
echo ""
echo "[1/7] Lambda=1.0, Mask=60%"
python 2_src/train_mgd.py \
    --lambda_mgd 1.0 \
    --mask_ratio 0.6 \
    --name yolo11s_mgd_lambda1_mask60

# Lambda = 5.0 (중간)
echo ""
echo "[2/7] Lambda=5.0, Mask=60%"
python 2_src/train_mgd.py \
    --lambda_mgd 5.0 \
    --mask_ratio 0.6 \
    --name yolo11s_mgd_lambda5_mask60

# Lambda = 10.0 (강함)
echo ""
echo "[3/7] Lambda=10.0, Mask=60%"
python 2_src/train_mgd.py \
    --lambda_mgd 10.0 \
    --mask_ratio 0.6 \
    --name yolo11s_mgd_lambda10_mask60

# 실험 2: Mask Ratio 변화 (lambda=5.0 고정)
echo ""
echo "=========================================="
echo "실험 2: Mask Ratio 변화"
echo "=========================================="

# Mask = 50%
echo ""
echo "[4/7] Lambda=5.0, Mask=50%"
python 2_src/train_mgd.py \
    --lambda_mgd 5.0 \
    --mask_ratio 0.5 \
    --name yolo11s_mgd_lambda5_mask50

# Mask = 75%
echo ""
echo "[5/7] Lambda=5.0, Mask=75%"
python 2_src/train_mgd.py \
    --lambda_mgd 5.0 \
    --mask_ratio 0.75 \
    --name yolo11s_mgd_lambda5_mask75

# 실험 3: Patch Size 변화 (lambda=5.0, mask=0.6 고정)
echo ""
echo "=========================================="
echo "실험 3: Patch Size 변화"
echo "=========================================="

# Patch = 16
echo ""
echo "[6/7] Lambda=5.0, Mask=60%, Patch=16"
python 2_src/train_mgd.py \
    --lambda_mgd 5.0 \
    --mask_ratio 0.6 \
    --patch_size 16 \
    --name yolo11s_mgd_lambda5_mask60_patch16

# Patch = 64
echo ""
echo "[7/7] Lambda=5.0, Mask=60%, Patch=64"
python 2_src/train_mgd.py \
    --lambda_mgd 5.0 \
    --mask_ratio 0.6 \
    --patch_size 64 \
    --name yolo11s_mgd_lambda5_mask60_patch64

echo ""
echo "=========================================="
echo "✅ Ablation Study 완료!"
echo "=========================================="
echo ""
echo "결과 위치: 4_runs/detect/"
echo ""
