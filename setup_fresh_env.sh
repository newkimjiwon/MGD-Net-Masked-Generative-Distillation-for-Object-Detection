#!/bin/bash
# 새로운 Conda 환경 생성 및 설정

echo "=========================================="
echo "🔧 새 Conda 환경 생성: dolov12_fresh"
echo "=========================================="

# 1. 기존 환경 제거 (있다면)
conda env remove -n dolov12_fresh -y 2>/dev/null

# 2. 새 환경 생성 (Python 3.10)
conda create -n dolov12_fresh python=3.10 -y

# 3. 환경 활성화
source ~/miniconda3/etc/profile.d/conda.sh
conda activate dolov12_fresh

# 4. PyTorch 설치 (CUDA 11.8)
echo ""
echo "📦 PyTorch 설치 중..."
pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu118

# 5. Ultralytics 설치
echo ""
echo "📦 Ultralytics 설치 중..."
pip install ultralytics==8.3.0

# 6. 기타 필요한 패키지
echo ""
echo "📦 기타 패키지 설치 중..."
pip install opencv-python pillow pyyaml

echo ""
echo "=========================================="
echo "✅ 환경 설정 완료!"
echo "=========================================="
echo ""
echo "사용 방법:"
echo "  conda activate dolov12_fresh"
echo "  bash train_kd_fresh.sh"
echo ""
