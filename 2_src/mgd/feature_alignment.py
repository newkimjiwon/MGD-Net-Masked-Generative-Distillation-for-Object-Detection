"""
Feature Alignment Module for Masked Generative Distillation

DINOv2와 YOLO의 특징 맵 간 공간적/채널적 차원 불일치를 해결합니다.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class FeatureAlignmentModule:
    """
    Teacher(DINOv2)와 Student(YOLO) 특징 맵 정렬 모듈
    
    DINOv2 출력: Patch tokens (B, N, C) where N = (H/14) × (W/14)
    YOLO 출력: Feature map (B, C', H', W')
    
    이 모듈은 두 특징을 동일한 공간 해상도로 정렬합니다.
    """
    
    @staticmethod
    def align_dinov2_patches(
        patch_tokens: torch.Tensor,
        target_size: Tuple[int, int]
    ) -> torch.Tensor:
        """
        DINOv2의 patch tokens을 2D feature map으로 변환하고 크기 조정
        
        Args:
            patch_tokens (torch.Tensor): DINOv2 출력 (B, N, C)
            target_size (tuple): 목표 크기 (H, W)
            
        Returns:
            torch.Tensor: 정렬된 feature map (B, C, H, W)
        """
        B, N, C = patch_tokens.shape
        
        # Patch tokens을 2D grid로 reshape
        # N = num_patches_h × num_patches_w
        # DINOv2 ViT-S/14: 224×224 이미지 → 16×16 patches
        H = W = int(N ** 0.5)
        
        # (B, N, C) → (B, C, H, W)
        feature_map = patch_tokens.permute(0, 2, 1).reshape(B, C, H, W)
        
        # Bilinear interpolation으로 target_size에 맞춤
        if (H, W) != target_size:
            feature_map = F.interpolate(
                feature_map,
                size=target_size,
                mode='bilinear',
                align_corners=False
            )
        
        return feature_map
    
    @staticmethod
    def align_spatial(
        student_feat: torch.Tensor,
        teacher_feat: torch.Tensor
    ) -> torch.Tensor:
        """
        Student 특징을 Teacher 특징의 공간 해상도에 맞춤
        
        Args:
            student_feat (torch.Tensor): Student 특징 (B, C_s, H_s, W_s)
            teacher_feat (torch.Tensor): Teacher 특징 (B, C_t, H_t, W_t)
            
        Returns:
            torch.Tensor: 정렬된 Student 특징 (B, C_s, H_t, W_t)
        """
        target_h, target_w = teacher_feat.shape[2], teacher_feat.shape[3]
        
        if student_feat.shape[2:] != (target_h, target_w):
            student_feat = F.interpolate(
                student_feat,
                size=(target_h, target_w),
                mode='bilinear',
                align_corners=False
            )
        
        return student_feat
    
    @staticmethod
    def normalize_features(
        features: torch.Tensor,
        method: str = 'l2'
    ) -> torch.Tensor:
        """
        특징 정규화 (선택적)
        
        Feature scale 차이로 인한 학습 불안정성을 방지합니다.
        
        Args:
            features (torch.Tensor): 입력 특징 (B, C, H, W)
            method (str): 정규화 방법 ('l2', 'standardize', 'none')
            
        Returns:
            torch.Tensor: 정규화된 특징
        """
        if method == 'l2':
            # L2 정규화 (채널 차원)
            norm = torch.norm(features, p=2, dim=1, keepdim=True)
            features = features / (norm + 1e-6)
            
        elif method == 'standardize':
            # 표준화 (평균=0, 분산=1)
            mean = features.mean(dim=(2, 3), keepdim=True)
            std = features.std(dim=(2, 3), keepdim=True)
            features = (features - mean) / (std + 1e-6)
            
        elif method == 'none':
            pass
        
        else:
            raise ValueError(f"Unknown normalization method: {method}")
        
        return features


class MultiScaleAlignment:
    """
    다중 스케일 특징 정렬 (향후 확장용)
    
    여러 해상도에서 특징을 정렬하여 더 풍부한 지식 전이를 가능하게 합니다.
    """
    
    def __init__(self, scales: list = [1.0, 0.5, 0.25]):
        """
        Args:
            scales (list): 정렬할 스케일 리스트 (1.0 = 원본 크기)
        """
        self.scales = scales
    
    def align_multi_scale(
        self,
        student_feat: torch.Tensor,
        teacher_feat: torch.Tensor
    ) -> list:
        """
        다중 스케일에서 특징 정렬
        
        Args:
            student_feat (torch.Tensor): Student 특징 (B, C_s, H, W)
            teacher_feat (torch.Tensor): Teacher 특징 (B, C_t, H, W)
            
        Returns:
            list: 각 스케일별 정렬된 (student, teacher) 특징 쌍
        """
        aligned_pairs = []
        
        for scale in self.scales:
            # 스케일에 맞게 크기 조정
            h, w = int(teacher_feat.shape[2] * scale), int(teacher_feat.shape[3] * scale)
            
            student_scaled = F.interpolate(student_feat, size=(h, w), mode='bilinear', align_corners=False)
            teacher_scaled = F.interpolate(teacher_feat, size=(h, w), mode='bilinear', align_corners=False)
            
            aligned_pairs.append((student_scaled, teacher_scaled))
        
        return aligned_pairs


if __name__ == "__main__":
    # 테스트 코드
    print("=" * 80)
    print("FeatureAlignmentModule 테스트")
    print("=" * 80)
    
    alignment = FeatureAlignmentModule()
    
    # 1. DINOv2 patch tokens 정렬 테스트
    print("\n[1] DINOv2 Patch Tokens 정렬")
    # DINOv2 ViT-S/14: 224×224 이미지 → 16×16 patches = 256 tokens
    dinov2_output = torch.randn(4, 256, 384)  # (B=4, N=256, C=384)
    target_size = (20, 20)  # YOLO feature map 크기
    
    aligned_teacher = alignment.align_dinov2_patches(dinov2_output, target_size)
    print(f"DINOv2 출력: {dinov2_output.shape}")
    print(f"정렬 후: {aligned_teacher.shape}")
    print(f"목표 크기: {target_size}")
    
    # 2. Student-Teacher 공간 정렬 테스트
    print("\n[2] Student-Teacher 공간 정렬")
    student_feat = torch.randn(4, 512, 20, 20)  # YOLO 특징
    teacher_feat = torch.randn(4, 384, 16, 16)  # DINOv2 특징
    
    aligned_student = alignment.align_spatial(student_feat, teacher_feat)
    print(f"Student 원본: {student_feat.shape}")
    print(f"Teacher: {teacher_feat.shape}")
    print(f"Student 정렬 후: {aligned_student.shape}")
    
    # 3. 특징 정규화 테스트
    print("\n[3] 특징 정규화 테스트")
    test_feat = torch.randn(2, 384, 16, 16)
    
    for method in ['l2', 'standardize', 'none']:
        normalized = alignment.normalize_features(test_feat, method=method)
        print(f"{method:12s}: mean={normalized.mean():.4f}, std={normalized.std():.4f}")
    
    # 4. 다중 스케일 정렬 테스트
    print("\n[4] 다중 스케일 정렬 테스트")
    multi_scale = MultiScaleAlignment(scales=[1.0, 0.5, 0.25])
    
    student_feat = torch.randn(2, 512, 20, 20)
    teacher_feat = torch.randn(2, 384, 20, 20)
    
    aligned_pairs = multi_scale.align_multi_scale(student_feat, teacher_feat)
    
    for i, (s, t) in enumerate(aligned_pairs):
        print(f"Scale {multi_scale.scales[i]}: Student={s.shape}, Teacher={t.shape}")
    
    print("\n✅ 테스트 완료!")
