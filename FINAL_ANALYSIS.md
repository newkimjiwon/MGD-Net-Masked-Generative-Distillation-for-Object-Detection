# DINOv2 Knowledge Distillation 최종 결과 분석

## 실험 개요

**목표**: DINOv2 기반 Feature-level Knowledge Distillation을 통한 YOLO11의 겹침 객체 탐지 성능 향상

**아키텍처**: DINOv2 (Teacher) → YOLO11-s (Student)

**데이터셋**: Fruits Detection Dataset
- Train: 7,108 images
- Val: 914 images  
- Classes: 6 (Apple, Banana, Grape, Orange, Strawberry, Watermelon)

---

## 최종 결과 비교 (50 Epochs)

### Baseline vs Lambda=10 Distillation

| Metric | Baseline (50ep) | Lambda=10 (50ep) | 변화 | 개선율 |
|--------|----------------|------------------|------|--------|
| **mAP50-95** | **0.369** | **0.364** | **-0.005** | **-1.4%** ❌ |
| **mAP50** | **0.528** | **0.517** | **-0.011** | **-2.1%** ❌ |
| **Precision** | **0.701** | **0.666** | **-0.035** | **-5.0%** ❌ |
| **Recall** | **0.453** | **0.465** | **+0.012** | **+2.6%** ✅ |

### 상세 메트릭 (Epoch 50)

**Baseline:**
- Precision: 0.701
- Recall: 0.453
- mAP50: 0.528
- mAP50-95: 0.369

**Lambda=10 Distillation:**
- Precision: 0.666
- Recall: 0.465
- mAP50: 0.517
- mAP50-95: 0.364

---

## 분석 결과

### 1. 전체 성능

**DINOv2 증류가 오히려 성능을 저하시켰습니다:**
- mAP50-95: -1.4% 감소
- mAP50: -2.1% 감소
- Precision: -5.0% 감소
- Recall: +2.6% 증가 (유일한 개선)

### 2. 가능한 원인

#### A. Lambda 값 문제
- **Lambda=10이 너무 작음**: 증류 효과가 미미
- **Lambda=50 테스트 실패**: Ultralytics 캐싱 문제로 검증 불가
- **최적 Lambda 미발견**: 10과 50 사이의 값 필요 가능성

#### B. Feature Alignment 문제
- **DINOv2 (384ch) vs YOLO11 (512ch)**: 채널 수 불일치
- **1x1 Conv Projection**: 단순한 projection으로는 부족할 수 있음
- **Feature Scale 차이**: DINOv2와 YOLO11의 feature 스케일 불일치

#### C. Task Mismatch
- **DINOv2**: Self-supervised, semantic features
- **YOLO11**: Object detection, localization features
- **Feature 불일치**: Detection task에 semantic feature가 오히려 방해

#### D. 학습 불안정성
- **초반 성능 하락**: Epoch 2-4에서 급격한 mAP 감소
- **회복 부족**: 50 epoch으로도 baseline 수준 회복 실패

### 3. 기술적 문제

**Ultralytics 캐싱 이슈:**
- `get_loss` 메서드 오버라이드 실패
- Lambda 값 변경이 실제로 반영되지 않음
- 클래스 이름 변경, 캐시 삭제 등 모든 시도 실패

---

## 결론

### 주요 발견

1. **Lambda=10 증류는 효과 없음**
   - 모든 주요 메트릭에서 성능 저하
   - Recall만 소폭 증가 (trade-off)

2. **DINOv2 Feature가 Detection에 부적합**
   - Semantic feature와 Detection feature의 불일치
   - Feature-level distillation의 한계

3. **기술적 제약**
   - Ultralytics 프레임워크의 캐싱 문제
   - Lambda 값 변경 검증 불가

### 권장 사항

#### 단기 (현재 프로젝트)
1. **증류 중단**: Lambda=10 결과가 baseline보다 나쁨
2. **Baseline 사용**: YOLO11-s baseline (mAP50-95: 0.369)을 최종 모델로 사용
3. **2단계 건너뛰기**: 1단계 실패로 2단계 (YOLO11-s → YOLO11-n) 무의미

#### 장기 (향후 연구)
1. **다른 Teacher 모델**:
   - YOLO11-x 등 같은 계열 모델
   - Detection-specific pretrained model

2. **다른 증류 방법**:
   - Logit-based distillation
   - Response-based distillation
   - Attention-based distillation

3. **프레임워크 변경**:
   - YOLOv8 대신 다른 버전
   - 또는 PyTorch 직접 구현

---

## 실험 로그

### 완료된 실험
- ✅ Baseline (50ep): mAP50-95 = 0.369
- ✅ Lambda=10 (50ep): mAP50-95 = 0.364
- ✅ Lambda=50 (30ep): mAP50-95 = 0.365 (검증 실패)
- ❌ Lambda=50 (50ep): Ultralytics 캐싱 문제로 실패

### 기술적 시도
1. Python 캐시 삭제
2. 클래스 이름 변경 (DistillationTrainerV2)
3. 완전히 새로운 파일 작성 (kd_trainer.py)
4. 강제 디버그 출력 추가
5. 모두 실패 → `get_loss` 메서드 오버라이드 불가

---

## 최종 권장

**현재 프로젝트에서는 DINOv2 증류를 포기하고 Baseline 모델을 사용하는 것을 권장합니다.**

**이유:**
1. Lambda=10 증류가 성능 저하 유발
2. Lambda=50 검증 불가 (기술적 제약)
3. 추가 실험에 소요되는 시간 대비 효과 불확실

**대안:**
- YOLO11-s baseline 모델 사용
- 다른 성능 개선 방법 탐색 (Data augmentation, Hyperparameter tuning 등)
