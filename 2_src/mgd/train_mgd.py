"""
Masked Generative Distillation (MGD) Training Script

DINOv2 → YOLO11-s 지식 증류 with Masked Image Reconstruction
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from mgd_trainer import MGDTrainer


def main():
    print("\n" + "=" * 80)
    print("🎯 Masked Generative Distillation (MGD)")
    print("   DINOv2 → YOLO11-s Knowledge Distillation")
    print("=" * 80)
    
    # MGD 학습 설정
    args = {
        # 기본 YOLO 설정
        'model': 'yolo11s.pt',
        'data': '1_data/Fruits-detection/data.yaml',
        'epochs': 50,
        'batch': 16,
        'imgsz': 640,
        'project': '4_runs/detect',
        'name': 'yolo11s_mgd_lambda5_mask40_optimized',
        'seed': 0,
        'deterministic': True,
        
        # MGD 전용 설정
        'lambda_mgd': 5.0,      # MGD 손실 가중치
        'mask_ratio': 0.4,      # 마스킹 비율 (40%) - 경량화
        'patch_size': 32,       # 마스킹 패치 크기 (32×32)
        'mask_type': 'zero',    # 마스킹 방식
    }
    
    print(f"\n📋 학습 설정:")
    print(f"  Model:        {args['model']}")
    print(f"  Data:         {args['data']}")
    print(f"  Epochs:       {args['epochs']}")
    print(f"  Batch:        {args['batch']}")
    print(f"  Image Size:   {args['imgsz']}")
    print(f"\n📋 MGD 설정:")
    print(f"  Lambda MGD:   {args['lambda_mgd']}")
    print(f"  Mask Ratio:   {args['mask_ratio']:.1%}")
    print(f"  Patch Size:   {args['patch_size']}px")
    print(f"  Mask Type:    {args['mask_type']}")
    print(f"\n📁 저장 위치:  {args['project']}/{args['name']}")
    print("\n" + "=" * 80 + "\n")
    
    # Trainer 생성 및 학습
    trainer = MGDTrainer(overrides=args)
    trainer.train()
    
    print("\n" + "=" * 80)
    print("✅ MGD 학습 완료!")
    print(f"📁 결과 위치: {args['project']}/{args['name']}")
    print("=" * 80 + "\n")


if __name__ == '__main__':
    main()
