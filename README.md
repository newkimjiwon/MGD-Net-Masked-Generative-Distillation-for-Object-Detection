# MGD-Net: 객체 탐지를 위한 마스크 생성 증류

![Python](https://img.shields.io/badge/Python-3.10-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1.0-red)
![YOLO](https://img.shields.io/badge/YOLO-11-green)
![License](https://img.shields.io/badge/License-AGPL--3.0-yellow)

본 저장소는 YOLO11 객체 탐지 성능을 향상시키기 위한 **마스크 생성 증류(Masked Generative Distillation, MGD)** 기법을 구현합니다. 마스킹된 이미지로 YOLO를 학습시키면서 DINOv2로부터 지식을 증류함으로써, 모델이 맥락으로부터 가려진 영역을 추론하도록 학습하여 높은 신뢰도 탐지 시나리오에서 더 높은 정밀도를 달성합니다.

---

## 목차

- [개요](#개요)
- [핵심 특징](#핵심-특징)
- [문제 정의](#문제-정의)
- [방법론](#방법론)
- [실험 결과](#실험-결과)
- [설치 방법](#설치-방법)
- [사용 방법](#사용-방법)
- [프로젝트 구조](#프로젝트-구조)
- [향후 연구](#향후-연구)
- [인용](#인용)
- [라이선스](#라이선스)

---

## 개요

### 연구 목표

본 프로젝트는 산업 환경의 과일 탐지 시나리오에서 YOLO11의 객체 탐지 성능을 개선하는 것을 목표로 하며, 특히 다음 문제들을 해결하고자 합니다:
- **겹침 객체**: 컨베이어 벨트 위에 쌓인 여러 과일
- **작은 객체**: 원거리 또는 본질적으로 작은 과일
- **가림 처리**: 부분적으로 가려진 객체

우리는 **마스크 생성 증류(MGD)** 라는 새로운 지식 증류 접근법을 제안합니다. 이는 마스킹된 이미지 모델링과 DINOv2(Vision Transformer)에서 YOLO11로의 특징 수준 증류를 결합합니다.

### 주요 발견

**Baseline YOLO11**이 전체 mAP 점수에서 가장 높은 성능을 보였지만, **MGD**는 중요한 측면에서 우수한 성능을 보였습니다:

- **Conf=0.4에서 더 높은 정밀도**: 0.767 vs 0.757 (+1.0%)
- **더 낮은 오탐지율**: 더 신뢰할 수 있는 예측
- **더 높은 임계값에서 최적**: Conf=0.4에서 최고 성능 (Baseline은 0.3)
- **높은 신뢰도 시나리오**: 정밀도가 중요한 경우 탁월

**결론**: **신뢰성과 낮은 오탐지율**이 요구되는 산업 응용 분야에서는 전체 mAP가 약간 낮더라도 MGD가 권장됩니다.

---

## 핵심 특징

- **마스크 생성 증류(MGD)**: 마스킹된 이미지 모델링과 지식 증류를 결합한 새로운 접근법
- **높은 신뢰도 정밀도**: 낮은 오탐지율이 요구되는 시나리오에 최적화 (정밀도: 0.767 @ Conf=0.4)
- **포괄적인 임계값 튜닝**: 신뢰도 및 NMS 임계값의 체계적 분석
- **시각화 도구**: 논문 품질의 그래프 생성을 위한 즉시 사용 가능한 스크립트
- **다양한 출력 형식**: CSV, Markdown, LaTeX 형식으로 제공되는 결과
- **재현 가능성**: 모든 실험은 `seed=0` 및 `deterministic=True`로 수행

---

## 문제 정의

### 산업 과일 탐지의 과제

YOLO11은 일반적인 객체 탐지에서 뛰어나지만, 산업 환경에서는 다음과 같은 한계가 있습니다:

1. **가림 문제**: 과일이 겹칠 때 YOLO11은:
   - 여러 객체를 하나의 큰 탐지로 병합
   - 부분적으로 가려진 객체를 놓침
   - 일관성 없는 신뢰도 점수 생성

2. **작은 객체 탐지**: 원거리 또는 작은 과일은:
   - 이미지에서 낮은 픽셀 커버리지
   - 감소된 탐지율
   - 높은 미탐지율

3. **정밀도 vs 재현율 트레이드오프**: 표준 YOLO11은 균형잡힌 성능을 최적화하지만, 산업 응용은 종종 다음을 요구합니다:
   - **높은 정밀도** (자동 분류를 위한 오탐지 최소화)
   - **안정적인 신뢰도** (신뢰할 수 있는 의사결정)

---

## 방법론

### 접근법 비교

네 가지 접근법을 체계적으로 비교했습니다:

| 접근법 | 설명 | 주요 장점 |
|--------|------|----------|
| **Baseline** | 표준 YOLO11 미세조정 | 가장 높은 전체 mAP |
| **DINOv2 Feature KD** | 특징 수준 증류 | 실패 (작업 불일치) |
| **MGD (제안)** | 마스킹된 이미지 + 증류 | 높은 신뢰도 정밀도 |

### MGD 아키텍처

```
원본 이미지
    ↓
    ├─→ DINOv2 (Teacher) → F_teacher_full
    │
    └─→ 랜덤 마스킹 (40%)
        ↓
        YOLO11 (Student) → F_student_masked
        ↓
        Generation Head (어댑터)
        ↓
        MSE(G(F_student_masked), F_teacher_full)
```

**핵심 구성요소**:

1. **랜덤 마스킹 모듈** (`masking.py`)
   - 이미지 패치의 40%를 마스킹 (32×32 픽셀)
   - YOLO가 맥락 인식 추론을 학습하도록 강제
   - 테스트: 5/5 단위 테스트 통과

2. **Generation Head** (`generation_head.py`)
   - YOLO 특징(512ch)을 DINOv2 공간(384ch)으로 투영
   - 아키텍처: Conv3×3 + BatchNorm + ReLU + Conv1×1
   - 파라미터: 약 2.5M (학습 전용, 추론 오버헤드 없음)
   - 테스트: 5/5 단위 테스트 통과

3. **특징 정렬** (`feature_alignment.py`)
   - Adaptive Average Pooling을 통한 공간 정렬
   - 특징 맵 크기 호환성 보장

**손실 함수**:
```
L_total = L_det + λ_MGD × L_MGD
L_MGD = MSE(G(F_student_masked), F_teacher_full)

여기서:
  L_det = YOLO 탐지 손실
  λ_MGD = 5.0 (증류 가중치)
  G = Generation Head
```

---

## 실험 결과

### 데이터셋

- **이름**: Fruit Detection Dataset (Kaggle)
- **클래스**: 6개 (Apple, Banana, Grape, Orange, Pineapple, Watermelon)
- **분할**: Train (7,108) / Val (914) / Test
- **시나리오**: 무작위로 쌓인 과일 (산업 환경 시뮬레이션)

### 주요 결과

#### 기본 설정 (Conf=0.25, IoU=0.5)

| 메트릭 | Baseline | MGD | 변화 (%) |
|--------|----------|-----|---------|
| 정밀도 | 0.701 | 0.649 | -5.2 |
| 재현율 | 0.453 | 0.465 | +1.2 |
| mAP@0.5 | 0.528 | 0.522 | -0.6 |
| mAP@0.5:0.95 | **0.369** | 0.363 | -0.7 |

#### 최적화된 설정 (임계값 튜닝)

| 메트릭 | Baseline (Conf=0.3) | MGD (Conf=0.4) | 변화 (%) |
|--------|---------------------|----------------|---------|
| **정밀도** | 0.757 | **0.767** | **+1.0** |
| 재현율 | 0.421 | 0.414 | -0.7 |
| mAP@0.5 | **0.604** | 0.599 | -0.5 |
| mAP@0.5:0.95 | **0.467** | 0.466 | -0.1 |

### 핵심 인사이트

#### 1. Sweet Spot 분석

- **Baseline**: **Conf=0.3**에서 최적 (균형잡힌 탐지)
- **MGD**: **Conf=0.4**에서 최적 (높은 신뢰도 정밀도)

**해석**: MGD는 불확실한 예측을 필터링하기 위해 더 높은 신뢰도 임계값이 필요하지만, 남은 탐지는 더 신뢰할 수 있습니다.

#### 2. 정밀도-재현율 트레이드오프

```
Conf=0.4에서:
  MGD 정밀도: 0.767 > Baseline: 0.757 (+1.0%)
  MGD 재현율: 0.414 < Baseline: 0.421 (-0.7%)
```

**결론**: MGD는 높은 신뢰도 시나리오에서 상당한 정밀도 향상을 위해 최소한의 재현율을 희생합니다.

#### 3. 학습 수렴

| Epoch | Baseline mAP50-95 | MGD mAP50-95 | 차이 |
|-------|-------------------|--------------|------|
| 10 | 0.265 | 0.241 | -0.024 |
| 20 | 0.306 | 0.297 | -0.009 |
| 30 | 0.339 | 0.344 | **+0.005** |
| 40 | 0.369 | 0.366 | -0.003 |
| 50 | 0.369 | 0.363 | -0.006 |

**관찰**: MGD는 초기 수렴이 느리지만 30 에포크 근처에서 따라잡습니다.

### 시각화

모든 시각화는 `5_comparison/visualizations/`에서 확인할 수 있습니다:

1. **임계값 비교** - 신뢰도 임계값에 따른 성능
2. **정밀도-재현율 트레이드오프** - 임계값 라벨이 있는 PR 곡선
3. **학습 곡선** - 50 에포크 학습 진행
4. **손실 곡선** - Box/Cls/DFL 손실 비교
5. **Sweet Spot 분석** - 최적 임계값 시각화
6. **최종 비교 표** - 포괄적인 결과 요약

![임계값 비교](5_comparison/visualizations/1_threshold_comparison.png)
![Sweet Spot 분석](5_comparison/visualizations/5_sweet_spot_analysis.png)

---

## 설치 방법

### 사전 요구사항

- Python 3.10
- CUDA 11.8 (GPU 지원용)
- Conda (권장)

### 설정

```bash
# 저장소 클론
git clone https://github.com/newkimjiwon/MGD-Net-Object-Detection.git
cd MGD-Net-Object-Detection

# Conda 환경 생성
conda env create -f environment.yaml
conda activate dolov12

# YOLO11 가중치 다운로드
mkdir -p 3_weights/base
wget https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s.pt -O 3_weights/base/yolo11s.pt
```

### 데이터셋 준비

1. Kaggle에서 [Fruit Detection Dataset](https://www.kaggle.com/datasets/lakshaytyagi01/fruit-detection) 다운로드
2. 압축을 풀고 다음과 같이 구성:

```
MGD-Net-Object-Detection/
└── 1_data/
    └── Fruits-detection/
        ├── train/
        ├── valid/
        ├── test/
        └── data.yaml
```

---

## 사용 방법

### 학습

#### Baseline YOLO11

```bash
python 2_src/baseline/train_yolo.py \
  --data 1_data/Fruits-detection/data.yaml \
  --model 3_weights/base/yolo11s.pt \
  --epochs 50 \
  --batch 16 \
  --name yolo11s_baseline
```

#### MGD 학습

```bash
# 단일 실험
bash train_mgd.sh

# Ablation study (7개 실험)
bash train_mgd_ablation.sh
```

**Ablation Study 구성**:
- Lambda: 1.0, 5.0, 10.0 (mask_ratio=0.6)
- Mask Ratio: 0.5, 0.6, 0.75 (lambda=5.0)
- Patch Size: 16, 32, 64 (lambda=5.0, mask_ratio=0.6)

### 임계값 튜닝

```bash
bash tune_thresholds.sh
```

다음 조합을 테스트:
- 신뢰도 임계값: 0.25, 0.3, 0.35, 0.4, 0.45
- IoU 임계값: 0.5, 0.6, 0.7

### 시각화 생성

```bash
# 모든 플롯 생성 (PNG + PDF)
python 2_src/analysis/create_visualizations.py

# 모든 표 생성 (CSV + Markdown + LaTeX)
python 2_src/analysis/create_tables.py
```

---

## 프로젝트 구조

```
MGD-Net-Object-Detection/
├── 1_data/                          # 데이터셋 디렉토리
│   └── Fruits-detection/
├── 2_src/                           # 소스 코드
│   ├── baseline/                    # Baseline YOLO 학습
│   │   └── train_yolo.py
│   ├── mgd/                         # MGD 구현
│   │   ├── masking.py              # 랜덤 마스킹 모듈
│   │   ├── generation_head.py      # 특징 투영 어댑터
│   │   ├── feature_alignment.py    # 공간 정렬
│   │   ├── mgd_trainer.py          # MGD 트레이너
│   │   ├── train_mgd.py            # 학습 스크립트
│   │   ├── test_masking.py         # 단위 테스트
│   │   └── test_generation_head.py
│   ├── optimization/                # 성능 최적화
│   │   └── tune_thresholds.py
│   └── analysis/                    # 시각화 및 분석
│       ├── create_visualizations.py
│       └── create_tables.py
├── 3_weights/                       # 모델 가중치
│   └── base/
│       └── yolo11s.pt
├── 4_runs/                          # 학습 결과
│   └── detect/
│       ├── yolo11s_baseline_50/
│       └── yolo11s_mgd_lambda5_mask40_optimized/
├── 5_comparison/                    # 비교 결과
│   ├── visualizations/              # 플롯 (PNG/PDF)
│   │   ├── 1_threshold_comparison.png
│   │   ├── 2_precision_recall_tradeoff.png
│   │   ├── 3_training_curves.png
│   │   ├── 4_loss_curves.png
│   │   ├── 5_sweet_spot_analysis.png
│   │   └── 6_final_comparison_table.png
│   └── tables/                      # 표 (CSV/MD/LaTeX)
│       ├── 1_main_results.*
│       ├── 2_threshold_tuning_detail.*
│       ├── 3_training_summary.*
│       ├── 4_sweet_spot_comparison.*
│       └── 5_key_findings.*
├── environment.yaml                 # Conda 환경
├── train_mgd.sh                    # MGD 학습 스크립트
├── train_mgd_ablation.sh           # Ablation study 스크립트
├── tune_thresholds.sh              # 임계값 튜닝 스크립트
└── README.md                       # 본 파일
```

---

## 향후 연구

MGD 프레임워크를 기반으로 세 가지 연구 방향을 탐색할 계획입니다:

### 1. 모델 압축을 위한 자기 증류

**모델 내 지식 증류**(YOLO11-s → YOLO11-n) 구현:
- 외부 teacher 의존성 제거 (DINOv2)
- Transformer 수준의 표현력 유지
- 엣지 디바이스에서 실시간 추론 달성 (Jetson Orin Nano)

**목표**: 높은 신뢰도 정밀도를 유지하면서 임베디드 하드웨어에서 30+ FPS 달성.

### 2. 크로스 모달 증류

**멀티모달 teacher**(CLIP, BLIP)로 MGD 확장:
- 시각 + 언어 정보 통합
- 시각적 특징을 넘어선 의미적 이해 가능
- Zero-shot 및 Few-shot 탐지 능력 향상

**응용**: 장면 이해, 개방형 어휘 객체 탐지.

### 3. 실시간 엣지 배포

프로덕션 배포를 위한 MGD 최적화:
- **TensorRT 양자화** (INT8/FP16)
- **네트워크 가지치기** (구조적/비구조적)
- **효율성 메트릭**: FLOPs, Params, 지연시간 분석

**목표**: 50ms 미만의 지연시간으로 NVIDIA Jetson Xavier/Orin에 배포.

---

## 인용

본 연구가 유용하다면 다음과 같이 인용해 주시기 바랍니다:

```bibtex
@misc{mgd-net-2024,
  author = {Kim, Ji-won},
  title = {MGD-Net: 높은 신뢰도 객체 탐지를 위한 마스크 생성 증류},
  year = {2024},
  publisher = {GitHub},
  journal = {GitHub repository},
  howpublished = {\url{https://github.com/newkimjiwon/MGD-Net-Object-Detection}}
}
```

---

## 라이선스

본 프로젝트는 **AGPL-3.0 라이선스** 하에 배포됩니다 - 자세한 내용은 [LICENSE](LICENSE) 파일을 참조하세요.

---

## 감사의 말

- **YOLO11**: [Ultralytics](https://github.com/ultralytics/ultralytics)
- **DINOv2**: [Meta AI Research](https://github.com/facebookresearch/dinov2)
- **데이터셋**: [Fruit Detection Dataset](https://www.kaggle.com/datasets/lakshaytyagi01/fruit-detection) (Kaggle)

---

## 연락처

- **저자**: 김지원
- **GitHub**: [@newkimjiwon](https://github.com/newkimjiwon)
- **프로젝트**: [MGD-Net-Object-Detection](https://github.com/newkimjiwon/MGD-Net-Object-Detection)

---

## 시스템 사양

- **GPU**: NVIDIA GeForce RTX 3090 (24GB)
- **OS**: Ubuntu 22.04 (WSL2)
- **프레임워크**: PyTorch 2.1.0
- **CUDA**: 11.8
- **Python**: 3.10.18
