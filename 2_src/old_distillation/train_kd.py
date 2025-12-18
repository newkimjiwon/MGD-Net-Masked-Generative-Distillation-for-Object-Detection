"""
Knowledge Distillation Training Script
새로운 KD Trainer 사용
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from kd_trainer import KnowledgeDistillationTrainer

def main():
    print("\n" + "=" * 80)
    print("🎯 DINOv2 → YOLO11-s Knowledge Distillation")
    print("=" * 80)
    
    args = {
        'model': 'yolo11s.pt',
        'data': '1_data/Fruits-detection/data.yaml',
        'epochs': 50,
        'batch': 16,
        'imgsz': 640,
        'project': '4_runs/detect',
        'name': 'yolo11s_kd_lambda50_v2',  # 새 이름
        'seed': 0,
        'deterministic': True
    }
    
    print(f"\n📋 설정:")
    print(f"  Model: {args['model']}")
    print(f"  Data: {args['data']}")
    print(f"  Epochs: {args['epochs']}")
    print(f"  Batch: {args['batch']}")
    print(f"  Name: {args['name']}")
    print("\n" + "=" * 80 + "\n")
    
    # Trainer 생성 및 학습
    trainer = KnowledgeDistillationTrainer(overrides=args)
    trainer.train()
    
    print("\n" + "=" * 80)
    print("✅ 학습 완료!")
    print(f"📁 결과 위치: 4_runs/detect/{args['name']}")
    print("=" * 80 + "\n")

if __name__ == '__main__':
    main()
