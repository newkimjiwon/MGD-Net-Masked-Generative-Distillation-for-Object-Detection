# ../2_src/train_self_distillation.py

"""
2단계 자기 증류: YOLO11-s → YOLO11-n

실행 방법:
python 2_src/train_self_distillation.py

주의: 1단계 증류가 완료되어 teacher 모델이 준비되어야 합니다.
"""

import sys
import argparse
from pathlib import Path

# 이 파일이 있는 폴더(2_src)의 경로를 파이썬의 모듈 검색 경로에 추가합니다.
sys.path.append(str(Path(__file__).parent))

from self_distillation_trainer import SelfDistillationTrainer

def parse_args():
    parser = argparse.ArgumentParser(description="YOLO11 Self-Distillation Training (Stage 2)")
    parser.add_argument("--teacher_weights", type=str, 
                        default="4_runs/detect/yolo11s_dinov2_distilled/weights/best.pt",
                        help="1단계에서 학습된 YOLO11-s 가중치 경로")
    parser.add_argument("--student_model", type=str, 
                        default="3_weights/base/yolo11n.pt",
                        help="Student 모델 (YOLO11-n) 가중치 경로")
    parser.add_argument("--data", type=str, 
                        default="1_data/Fruits-detection/data.yaml",
                        help="data.yaml 파일 경로")
    parser.add_argument("--epochs", type=int, default=50, help="학습 에포크 수")
    parser.add_argument("--batch", type=int, default=16, help="배치 사이즈")
    parser.add_argument("--imgsz", type=int, default=640, help="학습 이미지 크기")
    parser.add_argument("--project", type=str, default="4_runs/detect", help="학습 결과 저장 프로젝트 폴더")
    parser.add_argument("--name", type=str, default="yolo11n_self_distilled", help="학습 결과 저장 폴더 이름")
    
    return parser.parse_args()

def main():
    args = parse_args()
    
    # Teacher 모델 존재 확인
    teacher_path = Path(args.teacher_weights)
    if not teacher_path.exists():
        print("="*60)
        print("오류: Teacher 모델을 찾을 수 없습니다!")
        print(f"경로: {args.teacher_weights}")
        print("\n먼저 1단계 증류를 완료하세요:")
        print("  python 2_src/train_distillation.py")
        print("="*60)
        return
    
    # 학습 설정
    train_args = {
        'model': args.student_model,
        'data': args.data,
        'epochs': args.epochs,
        'batch': args.batch,
        'imgsz': args.imgsz,
        'project': args.project,
        'name': args.name,
        'seed': 0,
        'deterministic': True
    }

    print("="*60)
    print("2단계 자기 증류: YOLO11-s → YOLO11-n")
    print("="*60)
    print(f"Teacher 모델: {args.teacher_weights}")
    print(f"Student 모델: {args.student_model}")
    print(f"데이터: {args.data}")
    print(f"에포크: {args.epochs}")
    print(f"배치 크기: {args.batch}")
    print("="*60)

    # 커스텀 트레이너 생성 및 학습
    trainer = SelfDistillationTrainer(
        teacher_weights=args.teacher_weights,
        overrides=train_args
    )
    
    trainer.train()
    
    print("="*60)
    print("2단계 자기 증류 완료!")
    print(f"학습된 모델 위치: {args.project}/{args.name}/weights/best.pt")
    print("\n이제 경량 YOLO11-n 모델이 DINOv2의 지식을 보유하고 있습니다!")
    print("="*60)

if __name__ == "__main__":
    main()
