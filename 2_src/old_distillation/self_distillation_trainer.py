# ../2_src/self_distillation_trainer.py

import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics.engine.trainer import BaseTrainer
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics import YOLO

class SelfDistillationTrainer(DetectionTrainer):
    """
    YOLO11 자기 증류 트레이너 (2단계)
    학습된 YOLO11-s를 Teacher로, YOLO11-n을 Student로 사용하여
    동일 아키텍처 간 지식 전이를 수행합니다.
    """
    def __init__(self, teacher_weights, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        self.teacher_weights = teacher_weights
        
        # 손실 함수 및 가중치 정의
        self.distillation_loss_fn = nn.MSELoss()
        self.lambda_distill = 5.0  # 동일 아키텍처이므로 가중치를 낮춤
        
        # 특징 추출을 위한 변수 초기화
        self.student_features = None
        self.teacher_features = None
        self.teacher_model = None

    def _setup_train(self, world_size=1):
        """
        모델이 완전히 로드된 후, 학습 시작 직전에 호출되는 메서드.
        """
        # 1. 부모 클래스의 _setup_train을 먼저 실행
        super()._setup_train(world_size)
        
        # 2. Teacher 모델(YOLO11-s) 로드 및 동결
        print("자기 증류: Teacher 모델(YOLO11-s) 로드 중...")
        teacher_yolo = YOLO(self.teacher_weights)
        self.teacher_model = teacher_yolo.model.to(self.device).eval()
        
        # Teacher 모델 동결
        for param in self.teacher_model.parameters():
            param.requires_grad = False
        print("자기 증류: Teacher 모델 로드 및 동결 완료.")
        
        # 3. Hook 등록
        print("자기 증류: Student와 Teacher에 Hook 등록 중...")
        
        try:
            # Student와 Teacher의 동일한 레이어에 Hook 등록
            target_layer_idx = 15  # YOLO11의 neck 부분
            
            # Student hook
            self.model.model[target_layer_idx].register_forward_hook(
                self.get_student_features_hook()
            )
            
            # Teacher hook
            self.teacher_model.model[target_layer_idx].register_forward_hook(
                self.get_teacher_features_hook()
            )
            
            print(f"자기 증류: 레이어 {target_layer_idx}에 Hook 등록 완료.")
            
        except Exception as e:
            print(f"경고: Hook 등록 중 오류 발생: {e}")
            raise

    def get_student_features_hook(self):
        def hook(model, input, output):
            self.student_features = output
        return hook
    
    def get_teacher_features_hook(self):
        def hook(model, input, output):
            self.teacher_features = output
        return hook

    def get_loss(self, batch, preds, i):
        # 1. 기존 YOLO11 손실 계산
        yolo_loss, loss_items = super().get_loss(batch, preds, i)
        
        # 2. Teacher 모델로부터 특징 추출
        with torch.no_grad():
            _ = self.teacher_model(batch["img"])  # Teacher forward pass (hook이 자동으로 feature 저장)
        
        # 3. Student와 Teacher feature가 동일한 크기인지 확인
        if self.student_features.shape != self.teacher_features.shape:
            # 크기가 다르면 interpolation
            self.teacher_features = F.interpolate(
                self.teacher_features, 
                size=self.student_features.shape[2:], 
                mode='bilinear',
                align_corners=False
            )
        
        # 4. 지식 증류 손실 계산
        distillation_loss = self.distillation_loss_fn(self.student_features, self.teacher_features)

        # 5. 최종 손실
        total_loss = yolo_loss + self.lambda_distill * distillation_loss
        
        # 로그에 증류 손실 추가
        distill_loss_item = distillation_loss.unsqueeze(0).detach().to(loss_items.device)
        loss_items = torch.cat((loss_items, distill_loss_item))
        
        return total_loss, loss_items
