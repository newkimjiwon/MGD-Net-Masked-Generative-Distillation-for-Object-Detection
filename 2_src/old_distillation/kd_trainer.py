"""
Knowledge Distillation Trainer for YOLO11
완전히 새로운 파일로 Ultralytics 캐싱 문제 우회
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics.models.yolo.detect import DetectionTrainer

print("\n" + "=" * 80)
print("🚀 kd_trainer.py 모듈이 로드되었습니다! (NEW)")
print("=" * 80 + "\n")

class KnowledgeDistillationTrainer(DetectionTrainer):
    """
    DINOv2 기반 지식 증류 트레이너 (완전히 새로운 구현)
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        print("\n" + "🔥" * 40)
        print("KnowledgeDistillationTrainer 초기화 시작!")
        print("🔥" * 40 + "\n")
        
        # 1. DINOv2 Teacher 로드
        print("📚 DINOv2 Teacher 모델 로드 중...")
        self.teacher = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14', verbose=False).cpu().eval()
        for param in self.teacher.parameters():
            param.requires_grad = False
        print("✅ DINOv2 Teacher 로드 완료!\n")
        
        # 2. 증류 설정
        self.distillation_loss_fn = nn.MSELoss()
        self.lambda_distill = 50.0  # Lambda 값
        
        print(f"⚙️  Lambda 설정: {self.lambda_distill}")
        print(f"⚙️  Loss Function: MSE")
        print("\n" + "=" * 80 + "\n")
        
        # 디버그 플래그
        self.debug_printed = False
        
    def _setup_train(self, world_size):
        """학습 설정 (Hook 등록)"""
        super()._setup_train(world_size)
        
        print("\n🔧 Hook 등록 시작...")
        
        # Teacher를 GPU로 이동
        self.teacher = self.teacher.to(self.device)
        
        # Projection layer 생성
        self.projection = nn.Conv2d(512, 384, kernel_size=1).to(self.device)
        
        # Student feature 저장용
        self.student_features = None
        
        # Hook 등록
        def hook_fn(module, input, output):
            self.student_features = output
            return output
        
        # Layer 15에 Hook 등록
        if hasattr(self.model, 'model'):
            target_layer = self.model.model[15]
        else:
            target_layer = self.model[15]
        
        target_layer.register_forward_hook(hook_fn)
        print("✅ Hook 등록 완료! (Layer 15)\n")
        
    def get_loss(self, batch, preds, i):
        """손실 계산 (증류 포함)"""
        
        # 🔥 강제 디버그 출력
        if i == 0 and not self.debug_printed:
            print("\n" + "🔥" * 40)
            print(f"GET_LOSS 호출됨! (Batch {i})")
            print(f"Lambda = {self.lambda_distill}")
            print("🔥" * 40 + "\n")
            self.debug_printed = True
        
        # 1. YOLO 손실
        yolo_loss, loss_items = super().get_loss(batch, preds, i)
        
        # 2. Teacher features
        with torch.no_grad():
            resized_imgs = F.interpolate(batch["img"], size=(224, 224), mode='bilinear', align_corners=False)
            teacher_out = self.teacher.forward_features(resized_imgs)['x_norm_patchtokens']
            B, N, C = teacher_out.shape
            H = W = int(N ** 0.5)
            teacher_features = teacher_out.permute(0, 2, 1).reshape(B, C, H, W)
        
        # 3. Student features projection
        projected_student = self.projection(self.student_features)
        resized_student = F.interpolate(projected_student, size=teacher_features.shape[2:], mode='bilinear')
        
        # 4. 증류 손실
        distill_loss = self.distillation_loss_fn(resized_student, teacher_features)
        
        # 5. 총 손실
        total_loss = yolo_loss + self.lambda_distill * distill_loss
        
        # 🔥 첫 배치 상세 정보
        if i == 0 and self.epoch == 0:
            print("\n" + "=" * 60)
            print("📊 손실 상세 정보:")
            print(f"  YOLO Loss: {yolo_loss.item():.6f}")
            print(f"  Distill Loss: {distill_loss.item():.6f}")
            print(f"  Weighted Distill: {(self.lambda_distill * distill_loss).item():.6f}")
            print(f"  Total Loss: {total_loss.item():.6f}")
            print("=" * 60 + "\n")
        
        # 증류 손실 로그에 추가
        distill_item = distill_loss.unsqueeze(0).detach().to(loss_items.device)
        loss_items = torch.cat((loss_items, distill_item))
        
        return total_loss, loss_items
