# ../2_src/distillation_trainer.py

import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics.engine.trainer import BaseTrainer
from ultralytics.models.yolo.detect import DetectionTrainer

# 모듈 로드 확인용 출력
print("=" * 80)
print("🔥 distillation_trainer.py 모듈이 로드되었습니다!")
print("=" * 80)

class DistillationTrainerV2(DetectionTrainer):
    """
    YOLO11에 지식 증류를 적용하기 위한 커스텀 트레이너.
    선생님 모델(DINOv2)의 특징을 학생 모델(YOLO11)이 모방하도록 학습합니다.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        # 1. 선생님 모델(DINOv2) 로드 및 동결
        print("지식 증류: 선생님 모델(DINOv2) 로드 중...")
        # device를 명시적으로 cpu로 설정하고, 나중에 _setup_train에서 올바른 장치로 보냅니다.
        self.teacher = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14', verbose=False).cpu().eval()
        for param in self.teacher.parameters():
            param.requires_grad = False
        print("지식 증류: 선생님 모델 로드 및 동결 완료.")

        # 2. 손실 함수 및 가중치 정의
        self.distillation_loss_fn = nn.MSELoss()
        self.lambda_distill = 50.0  # 10.0 → 50.0으로 증가하여 DINOv2 영향력 강화
        
        print(f"🔥 Lambda_distill 초기화: {self.lambda_distill}")
        
        # 3. 특징 추출을 위한 변수 초기화
        self.student_features = None
        self.teacher_features = None
        self.projection = None # 프로젝션 레이어는 모델이 생성된 후 초기화합니다.

    def _setup_train(self, world_size=1):
        """
        모델이 완전히 로드된 후, 학습 시작 직전에 호출되는 메서드.
        Hook을 등록하기에 가장 안전한 시점입니다.
        """
        # 1. 부모 클래스의 _setup_train을 먼저 실행하여 모델을 포함한 모든 것을 준비합니다.
        super()._setup_train(world_size)
        
        # 이제 self.device가 설정되었으므로 선생님 모델을 올바른 장치로 보냅니다.
        self.teacher.to(self.device)
        
        # 2. YOLO11 모델 구조 확인 및 Hook 등록
        print("지식 증류: 학생 모델(YOLO11)에 Hook 등록 중...")
        print(f"모델 구조 확인: {len(self.model.model)} 레이어")
        
        # YOLO11의 경우 레이어 구조가 다를 수 있으므로 유연하게 처리
        # 일반적으로 마지막 detection head 직전의 neck 부분에서 feature 추출
        try:
            # YOLO11의 neck 부분 (레이어 15번 또는 유사한 위치)
            target_layer = self.model.model[15]
            
            # 채널 수 확인
            if hasattr(target_layer, 'cv2') and hasattr(target_layer.cv2, 'conv'):
                student_out_channels = target_layer.cv2.conv.in_channels
            elif hasattr(target_layer, 'cv3') and hasattr(target_layer.cv3, 'conv'):
                student_out_channels = target_layer.cv3.conv.in_channels
            else:
                # 기본값 설정 (YOLO11s의 경우 일반적으로 512)
                student_out_channels = 512
                print(f"경고: 자동 채널 감지 실패, 기본값 {student_out_channels} 사용")
            
            teacher_out_channels = self.teacher.embed_dim  # DINOv2 ViT-S/14: 384
            
            print(f"Student 채널: {student_out_channels}, Teacher 채널: {teacher_out_channels}")
            
            # 프로젝션 레이어 생성
            self.projection = nn.Conv2d(student_out_channels, teacher_out_channels, kernel_size=1).to(self.device)
            
            # Hook 등록
            target_layer.register_forward_hook(self.get_student_features_hook())
            print("지식 증류: Hook 등록 완료.")
            
        except Exception as e:
            print(f"경고: Hook 등록 중 오류 발생: {e}")
            print("모델 구조를 확인하세요.")
            raise

    def get_student_features_hook(self):
        def hook(model, input, output):
            self.student_features = output
        return hook

    def get_loss(self, batch, preds, i):
        # 강제 디버그 출력 (항상 실행)
        if i == 0:
            print(f"\n{'='*60}")
            print(f"🔥🔥🔥 GET_LOSS 호출! Batch {i}")
            print(f"🔥🔥🔥 Lambda = {self.lambda_distill}")
            print(f"{'='*60}\n")
        
        # 1. 기존 YOLO11 손실 계산
        yolo_loss, loss_items = super().get_loss(batch, preds, i)
        
        # 2. 선생님 모델로부터 특징 추출
        with torch.no_grad():
            resized_imgs = F.interpolate(batch["img"], size=(224, 224), mode='bilinear', align_corners=False)
            self.teacher_features = self.teacher.forward_features(resized_imgs)['x_norm_patchtokens']
            B, N, C = self.teacher_features.shape
            H = W = int(N ** 0.5)
            self.teacher_features = self.teacher_features.permute(0, 2, 1).reshape(B, C, H, W)

        # 3. 학생 특징에 프로젝션 적용 및 크기 조절
        projected_student_features = self.projection(self.student_features)
        resized_student_features = F.interpolate(projected_student_features, size=self.teacher_features.shape[2:], mode='bilinear')

        # 4. 지식 증류 손실 계산
        distillation_loss = self.distillation_loss_fn(resized_student_features, self.teacher_features)

        # 5. 최종 손실
        total_loss = yolo_loss + self.lambda_distill * distillation_loss
        
        # 디버깅: 첫 배치에서만 lambda와 증류 손실 출력
        if not hasattr(self, '_debug_printed'):
            print(f"\n{'='*60}")
            print(f"🔥 [DEBUG] get_loss 메서드가 호출되었습니다!")
            print(f"🔥 [DEBUG] Lambda_distill = {self.lambda_distill}")
            print(f"🔥 [DEBUG] Distillation Loss = {distillation_loss.item():.6f}")
            print(f"🔥 [DEBUG] Weighted Distill Loss = {(self.lambda_distill * distillation_loss).item():.6f}")
            print(f"🔥 [DEBUG] YOLO Loss = {yolo_loss.item():.6f}")
            print(f"🔥 [DEBUG] Total Loss = {total_loss.item():.6f}")
            print(f"{'='*60}\n")
            self._debug_printed = True
        
        # 로그에 증류 손실 추가
        # loss_items의 device와 distillation_loss의 device를 일치시켜야 합니다.
        distill_loss_item = distillation_loss.unsqueeze(0).detach().to(loss_items.device)
        loss_items = torch.cat((loss_items, distill_loss_item))
        
        return total_loss, loss_items