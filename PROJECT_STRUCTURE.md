# 프로젝트 구조 정리

## 📁 디렉토리 구조

```
2_src/
├── baseline/              # Baseline 학습
│   └── train_yolo.py     # YOLO11 baseline 학습 스크립트
│
├── mgd/                   # MGD 핵심 모듈
│   ├── masking.py        # 랜덤 블록 마스킹
│   ├── generation_head.py # Generation Head (Adapter)
│   ├── feature_alignment.py # 특징 정렬
│   ├── mgd_trainer.py    # MGD Trainer
│   ├── train_mgd.py      # MGD 학습 스크립트
│   ├── test_masking.py   # 마스킹 단위 테스트
│   └── test_generation_head.py # Generation Head 테스트
│
├── optimization/          # 성능 최적화
│   └── tune_thresholds.py # Confidence/NMS threshold 튜닝
│
├── analysis/              # 결과 분석
│   └── compare_models.py  # 모델 시각적 비교
│
└── old_distillation/      # 기존 증류 코드 (아카이브)
    ├── distillation_trainer.py
    ├── kd_trainer.py
    └── ...
```

## 🚀 실행 스크립트

### Baseline 학습
```bash
python 2_src/baseline/train_yolo.py
```

### MGD 학습
```bash
bash train_mgd.sh
# 또는
python 2_src/mgd/train_mgd.py
```

### Threshold Tuning
```bash
bash tune_thresholds.sh
# 또는
python 2_src/optimization/tune_thresholds.py
```

### 모델 비교
```bash
bash compare_models.sh
# 또는
python 2_src/analysis/compare_models.py
```

## 📊 결과 위치

- **학습 결과**: `4_runs/detect/`
- **비교 이미지**: `5_comparison/`
- **Tuning 결과**: `mgd_threshold_tuning.csv`, `baseline_threshold_tuning.csv`
