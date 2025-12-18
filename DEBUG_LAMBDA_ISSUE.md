# DINOv2 지식 증류 문제 진단

## 문제: Lambda 변경해도 결과가 동일

### 원인 분석

1. **Deterministic Seed 문제** ⭐ (가장 가능성 높음)
   ```python
   'seed': 0,
   'deterministic': True
   ```
   - 모든 랜덤 요소가 고정됨
   - 초기 가중치, 데이터 셔플, augmentation 모두 동일
   - Lambda가 바뀌어도 초기 조건이 같아서 비슷한 결과

2. **코드 캐싱 문제**
   - Python의 모듈 캐싱
   - `__pycache__` 디렉토리
   - 해결: `find 2_src -type d -name __pycache__ -exec rm -rf {} +`

3. **증류 손실이 너무 작음**
   - Lambda=50이어도 실제 증류 손실이 0.01 정도라면
   - Weighted loss = 50 * 0.01 = 0.5
   - YOLO loss = 3.0
   - 영향: 0.5 / 3.5 = 14% (여전히 작음)

### 해결 방법

#### 방법 1: Seed 제거 (즉시 적용)
```python
args = {
    'model': 'yolo11s.pt',
    'data': '1_data/Fruits-detection/data.yaml',
    'epochs': 50,
    'batch': 16,
    'imgsz': 640,
    'project': '4_runs/detect',
    'name': 'yolo11s_dinov2_kd_lambda50_no_seed',
    # seed 제거!
}
```

#### 방법 2: Lambda 대폭 증가
```python
self.lambda_distill = 100.0  # 또는 200.0
```

#### 방법 3: 디버그 출력 확인
학습 시작 시 다음 메시지 확인:
```
[DEBUG] Lambda_distill = 50.0
[DEBUG] Distillation Loss = 0.xxxxxx
[DEBUG] Weighted Distill Loss = x.xxxxxx
```

이 메시지가 안 나오면 → 코드 수정이 반영 안 됨

### 추천 순서

1. **현재 학습 중단**
2. **Python 캐시 삭제**: `find 2_src -type d -name __pycache__ -exec rm -rf {} +`
3. **train_distillation.py 수정**: seed와 deterministic 제거
4. **이전 결과 삭제**: `rm -rf 4_runs/detect/yolo11s_dinov2_kd_lambda50`
5. **재실행 및 디버그 출력 확인**

### 최종 확인 사항

디버그 출력에서:
- Lambda 값이 50.0인지 확인
- Weighted Distill Loss가 YOLO Loss의 30% 이상인지 확인
- 안 되면 Lambda=100 또는 200으로 증가
