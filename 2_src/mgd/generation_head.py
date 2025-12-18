"""
Generation Head (Adapter) for Masked Generative Distillation

YOLO의 특징을 DINOv2 특징 공간으로 투영하는 경량 어댑터입니다.
추론 시에는 사용되지 않으므로 실시간 성능에 영향을 주지 않습니다.
"""

import torch
import torch.nn as nn


class GenerationHead(nn.Module):
    """
    Student(YOLO) 특징을 Teacher(DINOv2) 공간으로 투영하는 Generation Head
    
    Architecture:
        Conv3×3 (in_channels → in_channels) + BatchNorm + ReLU
        ↓
        Conv1×1 (in_channels → out_channels)
    
    Args:
        in_channels (int): Student 특징 채널 수 (YOLO11-s: 512)
        out_channels (int): Teacher 특징 채널 수 (DINOv2 ViT-S: 384)
        use_batchnorm (bool): BatchNorm 사용 여부 (기본값: True)
    """
    
    def __init__(
        self,
        in_channels: int = 512,
        out_channels: int = 384,
        use_batchnorm: bool = True
    ):
        super(GenerationHead, self).__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        
        # Conv3×3: 공간적 맥락 집계 (MGD의 핵심)
        self.conv3x3 = nn.Conv2d(
            in_channels, 
            in_channels, 
            kernel_size=3, 
            padding=1,
            bias=not use_batchnorm  # BatchNorm 사용 시 bias 불필요
        )
        
        # BatchNorm: 학습 안정화
        self.bn = nn.BatchNorm2d(in_channels) if use_batchnorm else nn.Identity()
        
        # ReLU: 비선형성
        self.relu = nn.ReLU(inplace=True)
        
        # Conv1×1: 채널 차원 투영
        self.conv1x1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=1,
            bias=True  # 마지막 레이어는 bias 사용
        )
        
        # 가중치 초기화
        self._init_weights()
        
    def _init_weights(self):
        """Xavier 초기화로 안정적인 학습 시작"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x (torch.Tensor): Student 특징 (B, in_channels, H, W)
            
        Returns:
            torch.Tensor: 투영된 특징 (B, out_channels, H, W)
        """
        # Conv3×3 → BatchNorm → ReLU
        x = self.conv3x3(x)
        x = self.bn(x)
        x = self.relu(x)
        
        # Conv1×1 (채널 투영)
        x = self.conv1x1(x)
        
        return x
    
    def get_num_params(self) -> int:
        """모델 파라미터 수 계산"""
        return sum(p.numel() for p in self.parameters())
    
    def __repr__(self):
        num_params = self.get_num_params()
        return (f"GenerationHead({self.in_channels} → {self.out_channels}, "
                f"params={num_params:,})")


class LightweightGenerationHead(nn.Module):
    """
    더 경량화된 Generation Head (실험용)
    
    Conv3×3를 제거하고 Conv1×1만 사용하여 파라미터 수를 최소화합니다.
    단, 공간적 맥락 집계 능력이 떨어질 수 있습니다.
    """
    
    def __init__(
        self,
        in_channels: int = 512,
        out_channels: int = 384
    ):
        super(LightweightGenerationHead, self).__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        
        # Conv1×1만 사용
        self.projection = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=1,
            bias=True
        )
        
        # Xavier 초기화
        nn.init.xavier_uniform_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.projection(x)
    
    def get_num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
    
    def __repr__(self):
        num_params = self.get_num_params()
        return (f"LightweightGenerationHead({self.in_channels} → {self.out_channels}, "
                f"params={num_params:,})")


if __name__ == "__main__":
    # 테스트 코드
    print("=" * 80)
    print("GenerationHead 모듈 테스트")
    print("=" * 80)
    
    # 테스트 입력 생성 (YOLO Layer 15 출력 시뮬레이션)
    # Batch=4, Channels=512, Height=20, Width=20
    test_input = torch.randn(4, 512, 20, 20)
    
    # 1. 표준 Generation Head
    print("\n[1] 표준 GenerationHead")
    gen_head = GenerationHead(in_channels=512, out_channels=384)
    print(gen_head)
    
    output = gen_head(test_input)
    print(f"입력 shape: {test_input.shape}")
    print(f"출력 shape: {output.shape}")
    print(f"파라미터 수: {gen_head.get_num_params():,}")
    
    # 2. 경량 Generation Head
    print("\n[2] LightweightGenerationHead")
    lightweight_gen_head = LightweightGenerationHead(in_channels=512, out_channels=384)
    print(lightweight_gen_head)
    
    output_lightweight = lightweight_gen_head(test_input)
    print(f"입력 shape: {test_input.shape}")
    print(f"출력 shape: {output_lightweight.shape}")
    print(f"파라미터 수: {lightweight_gen_head.get_num_params():,}")
    
    # 3. Gradient 흐름 확인
    print("\n[3] Gradient 흐름 확인")
    test_input.requires_grad = True
    output = gen_head(test_input)
    loss = output.mean()
    loss.backward()
    
    print(f"Gradient 계산 성공: {test_input.grad is not None}")
    print(f"Gradient shape: {test_input.grad.shape if test_input.grad is not None else 'None'}")
    
    # 4. 다양한 입력 크기 테스트
    print("\n[4] 다양한 입력 크기 테스트")
    test_sizes = [
        (2, 512, 10, 10),
        (4, 512, 20, 20),
        (8, 512, 40, 40),
    ]
    
    for size in test_sizes:
        test_input = torch.randn(*size)
        output = gen_head(test_input)
        print(f"{size} → {output.shape}")
    
    print("\n✅ 테스트 완료!")
