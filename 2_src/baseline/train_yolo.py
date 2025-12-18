# 파일 경로: 2_src/train_yolo.py
import argparse
from pathlib import Path
from ultralytics import YOLO

def parse_args():
    parser = argparse.ArgumentParser(description="YOLO11 Baseline Training Script")
    # --- 기본 학습 인자 ---
    parser.add_argument("--data", type=str, required=True, help="data.yaml 파일 경로")
    parser.add_argument("--model", type=str, required=True, help="사전 학습된 모델 가중치 경로 (e.g., yolo11s.pt)")
    parser.add_argument("--imgsz", type=int, default=640, help="학습 이미지 크기")
    parser.add_argument("--epochs", type=int, default=100, help="학습 에포크 수")
    parser.add_argument("--batch", type=int, default=16, help="배치 사이즈")
    parser.add_argument("--project", type=str, default="4_runs/detect", help="학습 결과 저장 프로젝트 폴더")
    parser.add_argument("--name", type=str, required=True, help="학습 결과 저장 폴더 이름")
    
    return parser.parse_args()

def main():
    args = parse_args()
    
    print("1. YOLO11 모델 로드 중...")
    yolo = YOLO(args.model)

    print("\n2. Baseline 학습을 시작합니다.")

    print("\n3. 모델 학습...")
    yolo.train(
        data=args.data,
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        project=args.project,
        name=args.name
    )

    print("\n4. 학습 완료.")

if __name__ == "__main__":
    main()


"""

Train_Code

실험 1: Baseline YOLO11-s 모델 학습

python 2_src/train_yolo.py \
  --data 1_data/Fruits-detection/data.yaml \
  --model 3_weights/base/yolo11s.pt \
  --imgsz 640 \
  --epochs 50 \
  --batch 16 \
  --name yolo11s_baseline


실험 2: Baseline YOLO11-n 모델 학습

python 2_src/train_yolo.py \
  --data 1_data/Fruits-detection/data.yaml \
  --model 3_weights/base/yolo11n.pt \
  --imgsz 640 \
  --epochs 50 \
  --batch 16 \
  --name yolo11n_baseline

"""