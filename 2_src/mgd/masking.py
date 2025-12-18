"""
Random Masking Module for Masked Generative Distillation (MGD)

이 모듈은 이미지의 일부를 가려서 YOLO가 DINOv2의 전역적 맥락 이해 능력을 학습하도록 합니다.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Tuple, Optional


class RandomMasking:
    """
    랜덤 블록 마스킹 전략
    
    DINOv2의 Masked Image Modeling(MIM)과 유사하게,
    이미지의 일부 영역을 가려서 Student가 주변 맥락으로 추론하도록 학습시킵니다.
    
    Args:
        mask_ratio (float): 마스킹할 영역의 비율 (0.0 ~ 1.0). 기본값: 0.6 (60%)
        patch_size (int): 마스킹 패치의 크기 (픽셀 단위). 기본값: 32
        mask_type (str): 마스킹 방식 ('zero', 'noise', 'mean'). 기본값: 'zero'
    """
    
    def __init__(
        self, 
        mask_ratio: float = 0.6,
        patch_size: int = 32,
        mask_type: str = 'zero'
    ):
        assert 0.0 <= mask_ratio <= 1.0, "mask_ratio는 0.0과 1.0 사이여야 합니다"
        assert patch_size > 0, "patch_size는 양수여야 합니다"
        assert mask_type in ['zero', 'noise', 'mean'], "mask_type은 'zero', 'noise', 'mean' 중 하나여야 합니다"
        
        self.mask_ratio = mask_ratio
        self.patch_size = patch_size
        self.mask_type = mask_type
        
    def apply_mask(
        self, 
        images: torch.Tensor,
        return_mask: bool = True
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        이미지에 랜덤 블록 마스킹 적용
        
        Args:
            images (torch.Tensor): 입력 이미지 배치 (B, C, H, W)
            return_mask (bool): 마스크 텐서를 반환할지 여부
            
        Returns:
            masked_images (torch.Tensor): 마스킹된 이미지 (B, C, H, W)
            mask (torch.Tensor or None): 마스크 텐서 (B, 1, H, W), 1=마스킹됨, 0=보임
        """
        B, C, H, W = images.shape
        device = images.device
        
        # 패치 그리드 크기 계산
        num_patches_h = H // self.patch_size
        num_patches_w = W // self.patch_size
        total_patches = num_patches_h * num_patches_w
        
        # 마스킹할 패치 개수
        num_masked_patches = int(total_patches * self.mask_ratio)
        
        # 마스크 생성 (배치별로 독립적) - 벡터화 버전
        masked_images = images.clone()
        mask = torch.zeros(B, 1, H, W, device=device)
        
        # 배치 전체에 대해 한 번에 처리 (벡터화)
        for b in range(B):
            # 랜덤하게 패치 선택
            patch_indices = torch.randperm(total_patches, device=device)[:num_masked_patches]
            
            # 패치 좌표를 한 번에 계산
            patch_h_coords = (patch_indices // num_patches_w) * self.patch_size
            patch_w_coords = (patch_indices % num_patches_w) * self.patch_size
            
            # 마스킹 적용 (벡터화)
            for idx, (ph, pw) in enumerate(zip(patch_h_coords, patch_w_coords)):
                ph, pw = ph.item(), pw.item()
                
                if self.mask_type == 'zero':
                    masked_images[b, :, ph:ph+self.patch_size, pw:pw+self.patch_size] = 0.0
                elif self.mask_type == 'noise':
                    noise = torch.randn(C, self.patch_size, self.patch_size, device=device) * 0.1
                    masked_images[b, :, ph:ph+self.patch_size, pw:pw+self.patch_size] = noise
                elif self.mask_type == 'mean':
                    mean_val = images[b].mean()
                    masked_images[b, :, ph:ph+self.patch_size, pw:pw+self.patch_size] = mean_val
                
                mask[b, 0, ph:ph+self.patch_size, pw:pw+self.patch_size] = 1.0
        
        if return_mask:
            return masked_images, mask
        else:
            return masked_images, None
    
    def get_actual_mask_ratio(self, mask: torch.Tensor) -> float:
        """
        실제 마스킹 비율 계산 (검증용)
        
        Args:
            mask (torch.Tensor): 마스크 텐서 (B, 1, H, W)
            
        Returns:
            float: 실제 마스킹된 픽셀 비율
        """
        return mask.mean().item()
    
    def __repr__(self):
        return (f"RandomMasking(mask_ratio={self.mask_ratio}, "
                f"patch_size={self.patch_size}, mask_type='{self.mask_type}')")


class AdaptiveMasking(RandomMasking):
    """
    적응형 마스킹 전략 (향후 확장용)
    
    객체가 있는 영역을 우선적으로 마스킹하여 
    더 어려운 학습 과제를 제공합니다.
    """
    
    def __init__(self, mask_ratio: float = 0.6, patch_size: int = 32):
        super().__init__(mask_ratio, patch_size, mask_type='zero')
        
    def apply_mask_with_boxes(
        self, 
        images: torch.Tensor,
        boxes: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Bounding box 정보를 활용한 적응형 마스킹
        
        Args:
            images (torch.Tensor): 입력 이미지 (B, C, H, W)
            boxes (torch.Tensor): Bounding boxes (B, N, 4) [x1, y1, x2, y2]
            
        Returns:
            masked_images, mask
        """
        # TODO: 객체 영역 우선 마스킹 구현
        # 현재는 기본 랜덤 마스킹 사용
        return self.apply_mask(images)


if __name__ == "__main__":
    # 테스트 코드
    print("=" * 80)
    print("RandomMasking 모듈 테스트")
    print("=" * 80)
    
    # 테스트 이미지 생성 (배치=2, 채널=3, 크기=640x640)
    test_images = torch.randn(2, 3, 640, 640)
    
    # 마스킹 모듈 생성
    masking = RandomMasking(mask_ratio=0.6, patch_size=32, mask_type='zero')
    print(f"\n{masking}")
    
    # 마스킹 적용
    masked_images, mask = masking.apply_mask(test_images)
    
    # 결과 확인
    print(f"\n원본 이미지 shape: {test_images.shape}")
    print(f"마스킹된 이미지 shape: {masked_images.shape}")
    print(f"마스크 shape: {mask.shape}")
    
    # 실제 마스킹 비율 확인
    actual_ratio = masking.get_actual_mask_ratio(mask)
    print(f"\n설정 마스킹 비율: {masking.mask_ratio:.2%}")
    print(f"실제 마스킹 비율: {actual_ratio:.2%}")
    print(f"오차: {abs(actual_ratio - masking.mask_ratio):.2%}")
    
    # 다양한 설정 테스트
    print("\n" + "=" * 80)
    print("다양한 마스킹 설정 테스트")
    print("=" * 80)
    
    configs = [
        {'mask_ratio': 0.5, 'patch_size': 32, 'mask_type': 'zero'},
        {'mask_ratio': 0.6, 'patch_size': 32, 'mask_type': 'zero'},
        {'mask_ratio': 0.75, 'patch_size': 32, 'mask_type': 'zero'},
        {'mask_ratio': 0.6, 'patch_size': 16, 'mask_type': 'zero'},
    ]
    
    for config in configs:
        masking = RandomMasking(**config)
        _, mask = masking.apply_mask(test_images)
        actual_ratio = masking.get_actual_mask_ratio(mask)
        print(f"{config} → 실제 비율: {actual_ratio:.2%}")
    
    print("\n✅ 테스트 완료!")
