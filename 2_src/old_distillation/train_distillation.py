# ../2_src/train_distillation.py

"""
1단계 지식 증류: DINOv2 → YOLO11-s

실행 방법:
python 2_src/train_distillation.py

"""

import sys
from pathlib import Path
# 이 파일이 있는 폴더(2_src)의 경로를 파이썬의 모듈 검색 경로에 추가합니다.
sys.path.append(str(Path(__file__).parent))

from distillation_trainer import DistillationTrainerV2

def main():
    # 1. 학습에 필요한 모든 설정을 딕셔너리로 정의합니다.
    args = {
        'model': 'yolo11s.pt',  # YOLO11-s 모델 (루트 디렉토리)
        'data': '1_data/Fruits-detection/data.yaml',  # 상대 경로로 변경
        'epochs': 50,  # 50 → 30으로 단축
        'batch': 16,
        'imgsz': 640,
        'project': '4_runs/detect',
        'name': 'yolo11s_dinov2_kd_lambda50_50ep',  # lambda=50 실험
        'seed': 0,  # 재현성을 위한 시드
        'deterministic': True  # 재현성 보장
    }

    print("="*60)
    print("1단계 지식 증류: DINOv2 → YOLO11-s")
    print("="*60)
    print(f"모델: {args['model']}")
    print(f"데이터: {args['data']}")
    print(f"에포크: {args['epochs']}")
    print(f"배치 크기: {args['batch']}")
    print("="*60)

    # 2. 커스텀 트레이너를 직접 생성합니다.
    trainer = DistillationTrainerV2(overrides=args)
    
    # 3. 트레이너의 학습 함수를 직접 호출합니다.
    trainer.train()
    
    print("="*60)
    print("1단계 지식 증류 완료!")
    print(f"학습된 모델 위치: 4_runs/detect/{args['name']}/weights/best.pt")
    print("="*60)

if __name__ == "__main__":
    main()