"""
Masked Generative Distillation (MGD) Trainer

DINOv2의 전역적 맥락 이해 능력을 YOLO11에 전이하는 MGD 학습 트레이너입니다.

핵심 아이디어:
- Teacher (DINOv2): 원본 이미지 전체를 봄
- Student (YOLO): 가려진 이미지를 봄
- Student가 가려진 영역을 주변 맥락으로 추론하도록 학습
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics.models.yolo.detect import DetectionTrainer
from pathlib import Path
import sys

# 현재 디렉토리를 path에 추가
sys.path.append(str(Path(__file__).parent))

from masking import RandomMasking
from generation_head import LightweightGenerationHead  # 경량 버전 사용
from feature_alignment import FeatureAlignmentModule


print("\n" + "=" * 80)
print("🎯 MGD Trainer 모듈 로드됨!")
print("=" * 80 + "\n")


class MGDTrainer(DetectionTrainer):
    """
    Masked Generative Distillation Trainer for YOLO11
    
    Args:
        cfg (dict): 학습 설정
            - lambda_mgd (float): MGD 손실 가중치
            - mask_ratio (float): 마스킹 비율 (0.0 ~ 1.0)
            - patch_size (int): 마스킹 패치 크기
            - mask_type (str): 마스킹 방식 ('zero', 'noise', 'mean')
    """
    
    def __init__(self, *args, **kwargs):
        # MGD 전용 파라미터 추출 (Ultralytics 검증 전에)
        overrides = kwargs.get('overrides', {})
        self.lambda_mgd = float(overrides.pop('lambda_mgd', 5.0))
        self.mask_ratio = float(overrides.pop('mask_ratio', 0.4))  # 60% → 40% 경량화
        self.patch_size = int(overrides.pop('patch_size', 32))
        self.mask_type = str(overrides.pop('mask_type', 'zero'))
        
        # 부모 클래스 초기화 (MGD 파라미터 제거된 상태로)
        super().__init__(*args, **kwargs)
        
        print(f"⚙️  MGD 설정:")
        print(f"   - Lambda MGD: {self.lambda_mgd}")
        print(f"   - Mask Ratio: {self.mask_ratio:.1%}")
        print(f"   - Patch Size: {self.patch_size}px")
        print(f"   - Mask Type: {self.mask_type}")
        print()
        
        # 1. DINOv2 Teacher 로드
        print("📚 DINOv2 Teacher 모델 로드 중...")
        self.teacher = torch.hub.load(
            'facebookresearch/dinov2', 
            'dinov2_vits14', 
            verbose=False
        ).cpu().eval()
        
        # Teacher 동결
        for param in self.teacher.parameters():
            param.requires_grad = False
        print("✅ DINOv2 Teacher 로드 및 동결 완료!\n")
        
        # 2. 마스킹 모듈 초기화
        print("🎭 마스킹 모듈 초기화...")
        self.masking = RandomMasking(
            mask_ratio=self.mask_ratio,
            patch_size=self.patch_size,
            mask_type=self.mask_type
        )
        print(f"✅ {self.masking}\n")
        
        # 3. 특징 정렬 모듈
        self.alignment = FeatureAlignmentModule()
        
        # 4. 손실 함수
        self.mgd_loss_fn = nn.MSELoss()
        
        # 5. 나중에 초기화될 변수들
        self.generation_head = None
        self.student_features = None
        
        # 디버그 플래그
        self.debug_printed = False
        
        print("=" * 80 + "\n")
    
    def _setup_train(self, world_size):
        """학습 설정 (모델 로드 후 호출됨)"""
        # 부모 클래스의 설정 먼저 실행
        super()._setup_train(world_size)
        
        print("\n🔧 MGD 학습 설정 중...")
        
        # Teacher를 GPU로 이동
        self.teacher = self.teacher.to(self.device)
        print(f"✅ Teacher → {self.device}")
        
        # YOLO Layer 15에서 특징 추출
        # YOLO11-s Layer 15: (B, 512, H, W)
        target_layer = self.model.model[15]
        
        # 채널 수 자동 감지
        try:
            if hasattr(target_layer, 'cv2') and hasattr(target_layer.cv2, 'conv'):
                student_channels = target_layer.cv2.conv.in_channels
            elif hasattr(target_layer, 'cv3') and hasattr(target_layer.cv3, 'conv'):
                student_channels = target_layer.cv3.conv.in_channels
            else:
                student_channels = 512  # 기본값
        except:
            student_channels = 512
        
        teacher_channels = self.teacher.embed_dim  # DINOv2 ViT-S: 384
        
        print(f"📊 특징 채널:")
        print(f"   - Student (YOLO Layer 15): {student_channels}")
        print(f"   - Teacher (DINOv2): {teacher_channels}")
        
        # Generation Head 생성 (경량 버전)
        self.generation_head = LightweightGenerationHead(
            in_channels=student_channels,
            out_channels=teacher_channels
        ).to(self.device)
        
        print(f"✅ {self.generation_head}")
        
        # Hook 등록
        def hook_fn(module, input, output):
            self.student_features = output
        
        target_layer.register_forward_hook(hook_fn)
        print("✅ Hook 등록 완료 (Layer 15)\n")
    
    def preprocess_batch(self, batch):
        """
        배치 전처리 - Forward pass 전에 마스킹 적용
        
        이 메서드는 model(batch) 호출 전에 실행되므로,
        여기서 마스킹을 적용해야 Student가 마스킹된 이미지를 보게 됩니다.
        """
        # 부모 클래스의 전처리 먼저 실행
        batch = super().preprocess_batch(batch)
        
        # 원본 이미지 저장 (Teacher용)
        self.original_images = batch["img"].clone()
        
        # 마스킹 적용 (Student용)
        masked_images, self.current_mask = self.masking.apply_mask(batch["img"])
        batch["img"] = masked_images
        
        return batch
    
    def get_loss(self, batch, preds, i):
        """
        손실 계산 (MGD 포함)
        
        L_total = L_det + λ_MGD × L_MGD
        
        where:
            L_det = YOLO detection loss
            L_MGD = MSE(G(F_student_masked), F_teacher_full)
        """
        
        # 디버그 출력 (첫 배치만)
        if i == 0 and not self.debug_printed:
            print("\n" + "🔥" * 40)
            print(f"MGD get_loss 호출! (Epoch {self.epoch}, Batch {i})")
            print(f"Lambda MGD = {self.lambda_mgd}")
            print("🔥" * 40 + "\n")
            self.debug_printed = True
        
        # 1. YOLO Detection Loss 계산 (이미 마스킹된 이미지로 forward pass 완료)
        yolo_loss, loss_items = super().get_loss(batch, preds, i)
        
        # 2. Teacher Features 추출 (원본 이미지로)
        with torch.no_grad():
            # DINOv2는 224×224 입력 필요
            resized_imgs = F.interpolate(
                self.original_images,  # preprocess_batch에서 저장한 원본 이미지 
                size=(224, 224), 
                mode='bilinear', 
                align_corners=False
            )
            
            # DINOv2 forward
            teacher_out = self.teacher.forward_features(resized_imgs)
            teacher_patch_tokens = teacher_out['x_norm_patchtokens']  # (B, 256, 384)
            
            # Patch tokens → 2D feature map
            teacher_features = self.alignment.align_dinov2_patches(
                teacher_patch_tokens,
                target_size=(16, 16)  # DINOv2 기본 출력 크기
            )
        
        # 4. Student Features 투영 (Generation Head)
        projected_student = self.generation_head(self.student_features)
        
        # 5. 공간 정렬 (Student → Teacher 크기)
        aligned_student = self.alignment.align_spatial(
            projected_student,
            teacher_features
        )
        
        # 6. MGD Loss 계산
        mgd_loss = self.mgd_loss_fn(aligned_student, teacher_features)
        
        # 7. Total Loss
        total_loss = yolo_loss + self.lambda_mgd * mgd_loss
        
        # 첫 배치 상세 정보
        if i == 0 and self.epoch == 0:
            actual_mask_ratio = self.masking.get_actual_mask_ratio(self.current_mask)
            
            print("\n" + "=" * 60)
            print("📊 손실 상세 정보:")
            print(f"   YOLO Loss:        {yolo_loss.item():.6f}")
            print(f"   MGD Loss:         {mgd_loss.item():.6f}")
            print(f"   Weighted MGD:     {(self.lambda_mgd * mgd_loss).item():.6f}")
            print(f"   Total Loss:       {total_loss.item():.6f}")
            print(f"\n📊 마스킹 정보:")
            print(f"   설정 비율:        {self.mask_ratio:.1%}")
            print(f"   실제 비율:        {actual_mask_ratio:.1%}")
            print(f"\n📊 특징 Shape:")
            print(f"   Student (원본):   {self.student_features.shape}")
            print(f"   Student (투영):   {projected_student.shape}")
            print(f"   Student (정렬):   {aligned_student.shape}")
            print(f"   Teacher:          {teacher_features.shape}")
            print("=" * 60 + "\n")
        
        # MGD Loss를 loss_items에 추가 (로깅용)
        mgd_loss_item = mgd_loss.unsqueeze(0).detach().to(loss_items.device)
        loss_items = torch.cat((loss_items, mgd_loss_item))
        
        return total_loss, loss_items


if __name__ == "__main__":
    print("MGD Trainer 모듈 테스트")
    print("실제 학습은 train_mgd.py를 사용하세요.")
