#!/usr/bin/env python3
"""
DINOv2 모델 로드 및 Feature Extraction 테스트 스크립트
"""

import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms as transforms

def test_dinov2():
    print("=" * 60)
    print("DINOv2 모델 로드 및 Feature Extraction 테스트")
    print("=" * 60)
    
    # 1. 디바이스 설정
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n1. 디바이스: {device}")
    
    # 2. DINOv2 모델 로드
    print("\n2. DINOv2 ViT-S/14 모델 로드 중...")
    try:
        model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14', verbose=True)
        model = model.to(device).eval()
        print(f"   ✓ 모델 로드 성공")
        print(f"   - Embedding dimension: {model.embed_dim}")
        print(f"   - Patch size: {model.patch_size}")
    except Exception as e:
        print(f"   ✗ 모델 로드 실패: {e}")
        return
    
    # 3. 테스트 이미지 준비 (랜덤 이미지)
    print("\n3. 테스트 이미지 생성 (640x640 → 224x224 리사이즈)")
    batch_size = 2
    original_img = torch.randn(batch_size, 3, 640, 640).to(device)
    resized_img = F.interpolate(original_img, size=(224, 224), mode='bilinear', align_corners=False)
    print(f"   - Original shape: {original_img.shape}")
    print(f"   - Resized shape: {resized_img.shape}")
    
    # 4. Feature Extraction
    print("\n4. Feature Extraction 수행 중...")
    with torch.no_grad():
        try:
            # DINOv2의 forward_features 메서드 사용
            features = model.forward_features(resized_img)
            
            # Patch tokens 추출
            patch_tokens = features['x_norm_patchtokens']
            print(f"   ✓ Patch tokens shape: {patch_tokens.shape}")
            
            # [B, N, C] → [B, C, H, W] 변환
            B, N, C = patch_tokens.shape
            H = W = int(N ** 0.5)
            feature_map = patch_tokens.permute(0, 2, 1).reshape(B, C, H, W)
            print(f"   ✓ Feature map shape: {feature_map.shape}")
            print(f"   - Spatial size: {H}x{W}")
            print(f"   - Channels: {C}")
            
        except Exception as e:
            print(f"   ✗ Feature extraction 실패: {e}")
            return
    
    # 5. 메모리 사용량 확인
    if torch.cuda.is_available():
        print(f"\n5. GPU 메모리 사용량:")
        print(f"   - Allocated: {torch.cuda.memory_allocated(device) / 1024**2:.2f} MB")
        print(f"   - Reserved: {torch.cuda.memory_reserved(device) / 1024**2:.2f} MB")
    
    print("\n" + "=" * 60)
    print("테스트 완료! DINOv2 모델이 정상적으로 작동합니다.")
    print("=" * 60)

if __name__ == "__main__":
    test_dinov2()
