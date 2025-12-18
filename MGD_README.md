# MGD (Masked Generative Distillation) 구현 완료

## 📁 생성된 파일 목록

### 핵심 모듈
- `2_src/masking.py` - 랜덤 블록 마스킹 모듈
- `2_src/generation_head.py` - YOLO → DINOv2 특징 투영 어댑터
- `2_src/feature_alignment.py` - 특징 맵 공간 정렬 모듈
- `2_src/mgd_trainer.py` - MGD 학습 트레이너

### 학습 스크립트
- `2_src/train_mgd.py` - MGD 학습 메인 스크립트
- `train_mgd.sh` - 단일 실험 실행 스크립트
- `train_mgd_ablation.sh` - Ablation study 실행 스크립트 (7개 실험)

### 테스트 코드
- `2_src/test_masking.py` - 마스킹 모듈 단위 테스트 (5/5 통과 ✅)
- `2_src/test_generation_head.py` - Generation Head 단위 테스트 (5/5 통과 ✅)

### 정리된 파일
- `2_src/old_distillation/` - 기존 증류 코드 (충돌 방지)

## 🚀 사용 방법

### 1. 단일 실험 실행
```bash
bash train_mgd.sh
```
기본 설정: Lambda=5.0, Mask Ratio=60%, Patch Size=32px

### 2. Ablation Study 실행
```bash
bash train_mgd_ablation.sh
```
7개 실험 자동 실행:
- Lambda 변화: 1.0, 5.0, 10.0 (mask=60%)
- Mask Ratio 변화: 50%, 60%, 75% (lambda=5.0)
- Patch Size 변화: 16, 32, 64 (lambda=5.0, mask=60%)

### 3. 커스텀 설정
```python
python 2_src/train_mgd.py \
    --lambda_mgd 5.0 \
    --mask_ratio 0.6 \
    --patch_size 32 \
    --epochs 50 \
    --batch 16
```

## 📊 MGD 핵심 개념

**기존 방식의 문제점:**
- DINOv2 특징을 YOLO가 그대로 모방 → YOLO 특징 공간 붕괴
- 결과: mAP -1.4%, Precision -5.0% 하락

**MGD 해결책:**
1. Teacher (DINOv2): **원본 이미지 전체**를 봄
2. Student (YOLO): **60% 가려진 이미지**를 봄
3. YOLO가 가려진 영역을 **주변 맥락으로 추론**하도록 학습
4. → DINOv2의 전역적 이해 능력 학습 + YOLO 탐지 능력 유지

**수식:**
```
L_total = L_det + λ_MGD × L_MGD

L_MGD = MSE(G(F_student_masked), F_teacher_full)
```

## ✅ 검증 완료

### 단위 테스트 결과
**Masking Module (5/5):**
- ✅ 마스킹 비율 정확도 (오차 0%)
- ✅ Shape 유지
- ✅ 마스킹 방식 (zero, noise, mean)
- ✅ 패치 크기 (16, 32, 64)
- ✅ Zero 마스킹 값 확인

**Generation Head (5/5):**
- ✅ 출력 Shape (512 → 384 채널)
- ✅ Gradient 흐름
- ✅ 파라미터 수 (~2.5M)
- ✅ BatchNorm 옵션
- ✅ 다양한 채널 설정

## 📈 다음 단계

1. **Baseline 재현** (비교 기준)
   ```bash
   python 2_src/train_yolo.py --name yolo11s_baseline_50ep
   ```

2. **MGD 학습 시작**
   ```bash
   bash train_mgd.sh
   ```

3. **결과 분석**
   - mAP@0.5:0.95 (목표: ≥ 0.369)
   - Recall (목표: > 0.453)
   - 가려진 객체 탐지 성능

## 🎯 성공 기준

- ✅ 성능 저하 없음: mAP50-95 ≥ 0.369 (baseline)
- ✅ Recall 향상: > 0.453 (baseline)
- ✅ 가려진 객체 탐지: >5% 향상
